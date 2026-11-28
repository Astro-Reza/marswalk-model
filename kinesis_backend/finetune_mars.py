#!/usr/bin/env python
"""Fine-tune the KINESIS target-reach policy for Mars gravity and a suit pack.

Same task and PPO loop that KINESIS trained target-reach with (pointgoal: walk to
a random goal within 2 m), started from a checkpoint. The reward keeps KINESIS's
tracking, upright and goal terms and replaces its saturating energy term with
  - effort_weight * mean(activation^2) over the control step's physics steps
  - impact_weight * sum over feet of max(0, peak ground force / body weight - 2)
Per episode the env draws
  gravity   : Mars (3.711) with probability --mars-share, else uniform --gravity-floor ... 9.81
  suit pack : suit_mass_kg up to --suit-cap, pack_up_m, pack_back_m from marswalk_sim.config.RANGES
Flat ground only. Curriculum (one run per line, check_walker at each gate):
  --gravity-floor 9.81 --suit-cap 0             relax on Earth
  --gravity-floor 8.81 / 7.81 / ... / 3.711     lower gravity, no suit
  --gravity-floor 3.711 --suit-cap 20 / 40 / 60 add the suit

Runs in the KINESIS Python 3.8 env (see README.md). Checkpoints go to
<KINESIS_DIR>/data/trained_models/legs/target-reach-mars/model.pth (every 50 epochs);
use them with KINESIS_CHECKPOINT_DIR=<that folder> scripts/check_walker.py --walker kinesis.

    KINESIS_DIR=~/kinesis python kinesis_backend/finetune_mars.py --epochs 500 --threads 8
    # extra KINESIS/hydra overrides after --, e.g.  -- learning.min_batch_size=25600
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from kinesis_backend.effort_reward import (effort, floor_geom, foot_body_ids, foot_force_bw,  # noqa: E402
                                           impact_excess, shaped_reward)
from kinesis_backend import muscle_control  # noqa: E402
from kinesis_backend.kinesis_env import KINESIS_DIR, _StubMotionLib, _kinesis_imports  # noqa: E402
from marswalk_sim import config as C  # noqa: E402
from marswalk_sim.env import apply_pack  # noqa: E402
from marswalk_sim.placement import Frame, set_const_keep_state  # noqa: E402
from marswalk_sim.terrain import PatchParams  # noqa: E402

OUT_NAME = "target-reach-mars"


def sample_gravity(rng, mars_share: float, floor: float) -> float:
    floor = min(max(floor, C.G_MARS), C.G_EARTH)
    if floor <= C.G_MARS and rng.uniform() < mars_share:
        return C.G_MARS
    return float(rng.uniform(floor, C.G_EARTH))


def make_agent_class(gravity_floor: float = C.G_MARS, mars_share: float = 0.5, suit_cap: float = 60.0,
                     effort_weight: float = 1.0, impact_weight: float = 0.05):
    _kinesis_imports()  # sys.path + chdir into the KINESIS repo
    from src.agents.agent_pointgoal import AgentPointGoal
    from src.env.myolegs_pointgoal import MyoLegsPointGoal

    class MarsPointGoal(MyoLegsPointGoal):
        def setup_motionlib(self):
            self.motion_lib = _StubMotionLib()
            self._sampled_motion_ids = np.array([0])
            self._motion_start_times = np.zeros(1)
            self._motion_start_times_offset = np.zeros(1)

        def sample_motions(self):
            return None

        def compute_energy_reward(self, muscle_activity):
            m, d = self.mj_model, self.mj_data
            if not hasattr(self, "_feet"):
                self._feet, self._ground = foot_body_ids(m), floor_geom(m)
            self._step_effort.append(effort(muscle_activity))
            for side, v in foot_force_bw(m, d, self._ground, self._feet).items():
                self._step_peak[side] = max(self._step_peak.get(side, 0.0), v)
            return 0.0

        def physics_step(self, action=None):
            self._step_effort, self._step_peak = [], {}
            return super().physics_step(action)

        def compute_reward(self, action):
            root = self.get_body_xpos()[0]
            dist = float(np.linalg.norm(root[:2] - self.goal_pos[:2]))
            tracking = (self.previous_tracking_distance - dist) * 20
            self.previous_tracking_distance = dist
            self.curr_power_usage = []
            upright = self.compute_upright_reward()
            success = 100 if dist < 0.1 else 0
            eff = float(np.mean(self._step_effort)) if self._step_effort else 0.0
            imp = impact_excess(self._step_peak)
            spec = self.reward_specs
            self.reward_info = {"tracking_reward": tracking, "upright_reward": upright, "success_reward": success,
                                "effort": eff, "impact_excess_bw": imp,
                                "peak_grf_bw": max(self._step_peak.values(), default=0.0)}
            return shaped_reward(tracking, upright, success, eff, imp, spec["w_upright"], spec["w_energy"],
                                 effort_weight, impact_weight)

        def reset(self, seed=None, options=None):
            out = super().reset(seed=seed, options=options)
            m, d = self.mj_model, self.mj_data
            if not hasattr(self, "_pack_orig"):
                names = {m.body(i).name for i in range(m.nbody)}
                self._pack_body = m.body("torso" if "torso" in names else "pelvis").id
                self._pack_orig = {k: getattr(m, "body_" + k)[self._pack_body].copy() for k in ("mass", "ipos", "inertia")}
            g = sample_gravity(np.random, mars_share, gravity_floor)
            m.opt.gravity[:] = [0.0, 0.0, -g]
            R = C.RANGES
            p = PatchParams(suit_mass_kg=np.random.uniform(0.0, min(suit_cap, R["suit_mass_kg"][1])),
                            pack_up_m=np.random.uniform(*R["pack_up_m"]),
                            pack_back_m=np.random.uniform(*R["pack_back_m"]))
            apply_pack(m, d, self._pack_body, self._pack_orig, p, Frame((0.0, 0.0), axis=0, sign=-1))
            set_const_keep_state(m, d)
            return out

    class MarsAgent(AgentPointGoal):
        def setup_env(self):
            self.env = MarsPointGoal(self.cfg)

    return MarsAgent


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=500, help="PPO epochs to run on top of the loaded checkpoint")
    ap.add_argument("--threads", type=int, default=8, help="sampling worker processes (WSL RAM limits this)")
    ap.add_argument("--from-dir", default=os.path.join(KINESIS_DIR, "data", "trained_models", "legs", "target-reach"))
    ap.add_argument("--gravity-floor", type=float, default=C.G_MARS, help="lowest gravity drawn (m/s^2)")
    ap.add_argument("--mars-share", type=float, default=0.5, help="share of episodes at Mars gravity once the floor reaches it")
    ap.add_argument("--suit-cap", type=float, default=60.0, help="heaviest suit drawn (kg)")
    ap.add_argument("--effort-weight", type=float, default=1.0, help="reward cost per unit of mean squared activation")
    ap.add_argument("--impact-weight", type=float, default=0.05, help="reward cost per body weight of foot force above 2")
    args = ap.parse_args(argv)
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")  # KINESIS logs the per-epoch line at INFO

    out_dir = os.path.join(KINESIS_DIR, "data", "trained_models", "legs", OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(os.path.join(out_dir, "model.pth")):  # first run starts from the pretrained policy
        shutil.copy(os.path.join(args.from_dir, "model.pth"), os.path.join(out_dir, "model.pth"))

    import torch
    from hydra import compose, initialize_config_dir

    MarsAgent = make_agent_class(args.gravity_floor, args.mars_share, args.suit_cap,
                                 args.effort_weight, args.impact_weight)
    with initialize_config_dir(config_dir=os.path.join(KINESIS_DIR, "cfg"), version_base=None):
        cfg = compose(config_name="config_legs", overrides=[
            f"exp_name={OUT_NAME}", "run=train_run_legs", "learning=pointgoal", "epoch=-1",
            "run.num_motions=0", f"run.num_threads={args.threads}", "no_log=True", "headless=True",
        ] + extra)
    cfg.output_dir = out_dir
    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    agent = MarsAgent(cfg, torch.float32, device, training=True, checkpoint_epoch=-1)

    # self-check: one reset in the main process really changes gravity and torso mass
    agent.env.reset()
    g = -float(agent.env.mj_model.opt.gravity[2])
    assert max(C.G_MARS, min(args.gravity_floor, C.G_EARTH)) - 1e-6 <= g <= C.G_EARTH + 1e-6, g
    assert agent.env.mj_model.body_mass[agent.env._pack_body] >= agent.env._pack_orig["mass"]
    from src.env import myolegs_env as kinesis_muscles
    probe = muscle_control.action_to_target_length(np.random.uniform(-1, 1, agent.env.mj_model.nu), agent.env.mj_model)
    assert np.allclose(muscle_control.target_length_to_activation(probe, agent.env.mj_data, agent.env.mj_model),
                       kinesis_muscles.target_length_to_activation(probe, agent.env.mj_data, agent.env.mj_model), atol=1e-9)

    agent.cfg.learning.max_epoch = agent.epoch + args.epochs
    print(f"fine-tuning from epoch {agent.epoch} to {agent.cfg.learning.max_epoch} on {device}, "
          f"{args.threads} threads, batch {cfg.learning.min_batch_size}; checkpoints in {out_dir}", flush=True)
    agent.optimize_policy()
    agent.save_curr()


if __name__ == "__main__":
    main()
