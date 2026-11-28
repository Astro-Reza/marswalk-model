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
--mirror-weight adds a left/right symmetry loss on the policy mean; --max-explore-std caps and freezes
the exploration noise. Flat ground only. Curriculum (one run per line, check_walker at each gate):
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
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from kinesis_backend.effort_reward import (effort, floor_geom, foot_body_ids, foot_force_bw,  # noqa: E402
                                           impact_excess, shaped_reward)
from kinesis_backend import muscle_control  # noqa: E402
from kinesis_backend.kinesis_env import KINESIS_DIR, _StubMotionLib, _kinesis_imports  # noqa: E402
from marswalk_sim import config as C  # noqa: E402
from marswalk_sim.env import apply_pack  # noqa: E402
from marswalk_sim.placement import set_const_keep_state  # noqa: E402
from kinesis_backend.mirror import StateMirror, observation_map, side_permutation  # noqa: E402
from marswalk_sim.terrain import PatchParams  # noqa: E402

OUT_NAME = "target-reach-mars"


def sample_gravity(rng, mars_share: float, floor: float) -> float:
    floor = min(max(floor, C.G_MARS), C.G_EARTH)
    if floor <= C.G_MARS and rng.uniform() < mars_share:
        return C.G_MARS
    return float(rng.uniform(floor, C.G_EARTH))


def body_frame(m, d, body: int) -> SimpleNamespace:
    mujoco.mj_kinematics(m, d)
    fwd = d.xmat[body].reshape(3, 3)[:, 0].copy()
    fwd[2] = 0.0
    return SimpleNamespace(fwd=fwd / np.linalg.norm(fwd))


def mirror_maps(env, rng=None):
    m, d = env.mj_model, env.mj_data
    saved = (d.qpos.copy(), d.qvel.copy(), env.goal_pos.copy())
    state = StateMirror(m)

    def observe(q, v, goal):
        d.qpos[:] = q
        d.qvel[:] = v
        mujoco.mj_forward(m, d)
        env.goal_pos[:] = goal
        return np.asarray(env.compute_observations(), dtype=np.float64)

    touch = [i for i in range(m.nsensor) if m.sensor_type[i] == mujoco.mjtSensor.mjSENS_TOUCH]
    swap = side_permutation([m.sensor(i).name for i in touch])
    first = env.get_self_obs_size() - len(touch)
    fixed = {first + k: (first + int(swap[k]), 1.0) for k in range(len(touch))}
    obs_perm, obs_sign, residual = observation_map(observe, state, rng or np.random.default_rng(0), fixed=fixed)
    act_perm = side_permutation([m.actuator(i).name for i in range(m.nu)])
    d.qpos[:], d.qvel[:], env.goal_pos[:] = saved
    mujoco.mj_forward(m, d)
    return obs_perm, obs_sign, act_perm, max(residual, state.max_error)


def make_agent_class(gravity_floor: float = C.G_MARS, mars_share: float = 0.5, suit_cap: float = 60.0,
                     effort_weight: float = 1.0, impact_weight: float = 0.05, mirror_weight: float = 0.0):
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
            apply_pack(m, d, self._pack_body, self._pack_orig, p, body_frame(m, d, self._pack_body))
            set_const_keep_state(m, d)
            return out

    class MarsAgent(AgentPointGoal):
        def setup_env(self):
            self.env = MarsPointGoal(self.cfg)

        def set_mirror(self, obs_perm, obs_sign, act_perm):
            import torch
            self._mirror = (torch.as_tensor(obs_perm, device=self.device), torch.as_tensor(obs_sign, dtype=self.dtype, device=self.device),
                            torch.as_tensor(act_perm, device=self.device))
            self._mirror_losses = []

        def policy_mean(self, x):
            import torch
            p, n = self.policy_net, self.policy_net.norm
            if n.n > 0:
                x = torch.clamp((x - n.mean) / (n.std + 1e-8), -n.clip, n.clip)
            return p.action_mean(p.net(x))

        def mirror_loss(self, states):
            obs_perm, obs_sign, act_perm = self._mirror
            mu = self.policy_mean(states).clamp(-1.0, 1.0)
            mu_mirror = self.policy_mean(states[:, obs_perm] * obs_sign).clamp(-1.0, 1.0)
            return ((mu - mu_mirror[:, act_perm]) ** 2).mean()

        def ppo_loss(self, states, actions, advantages, fixed_log_probs, ind, expert_indices=None):
            loss, clip = super().ppo_loss(states, actions, advantages, fixed_log_probs, ind, expert_indices)
            if mirror_weight > 0:
                sym = self.mirror_loss(states[ind])
                self._mirror_losses.append(sym.item())
                loss = loss + mirror_weight * sym
            return loss, clip

        def update_policy(self, *args, **kwargs):
            out = super().update_policy(*args, **kwargs)
            if mirror_weight > 0 and self._mirror_losses:
                print(f"mirror_loss {np.mean(self._mirror_losses):.5f}", flush=True)
                self._mirror_losses = []
            return out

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
    ap.add_argument("--mirror-weight", type=float, default=0.0, help="policy loss weight for left/right symmetric actions")
    ap.add_argument("--max-explore-std", type=float, default=None, help="cap the policy's exploration std at this value and stop learning it")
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
                                 args.effort_weight, args.impact_weight, args.mirror_weight)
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

    if args.mirror_weight > 0:
        obs_perm, obs_sign, act_perm, residual = mirror_maps(agent.env)
        assert residual < 5e-3, residual
        agent.set_mirror(obs_perm, obs_sign, act_perm)
        agent.env.reset()
        print(f"mirror maps: {int((obs_perm != np.arange(len(obs_perm))).sum())} observations swapped, residual {residual:.1e}", flush=True)
    log_std = agent.policy_net.log_std
    print(f"exploration std: mean {float(log_std.exp().mean()):.3f}, max {float(log_std.exp().max()):.3f}", flush=True)
    if args.max_explore_std is not None:
        log_std.data.clamp_(max=float(np.log(args.max_explore_std)))
        log_std.requires_grad_(False)
        print(f"exploration std capped at {args.max_explore_std}: mean {float(log_std.exp().mean()):.3f}", flush=True)

    agent.cfg.learning.max_epoch = agent.epoch + args.epochs
    print(f"fine-tuning from epoch {agent.epoch} to {agent.cfg.learning.max_epoch} on {device}, "
          f"{args.threads} threads, batch {cfg.learning.min_batch_size}; checkpoints in {out_dir}", flush=True)
    agent.optimize_policy()
    agent.save_curr()


if __name__ == "__main__":
    main()
