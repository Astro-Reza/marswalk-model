#!/usr/bin/env python
"""Play one episode with the Mars fine-tune checkpoint and report how saturated the muscle commands are.

    KINESIS_DIR=~/kinesis python kinesis_backend/action_saturation.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from kinesis_backend import muscle_control as mc  # noqa: E402
from kinesis_backend.finetune_mars import KINESIS_DIR, OUT_NAME, make_agent_class  # noqa: E402


def main() -> None:
    import torch
    from hydra import compose, initialize_config_dir

    Agent = make_agent_class(gravity_floor=9.81, suit_cap=0.0)
    with initialize_config_dir(config_dir=os.path.join(KINESIS_DIR, "cfg"), version_base=None):
        cfg = compose(config_name="config_legs", overrides=[
            f"exp_name={OUT_NAME}", "run=train_run_legs", "learning=pointgoal", "epoch=-1",
            "run.num_motions=0", "run.num_threads=1", "no_log=True", "headless=True"])
    cfg.output_dir = os.path.join(KINESIS_DIR, "data", "trained_models", "legs", OUT_NAME)
    agent = Agent(cfg, torch.float32, torch.device("cpu"), training=False, checkpoint_epoch=-1)
    env, policy = agent.env, agent.policy_net
    policy.eval()
    means, acts = [], []
    obs, _ = env.reset()
    for _ in range(150):
        with torch.no_grad():
            mu = policy.forward(torch.as_tensor(obs, dtype=torch.float32)[None]).loc[0].numpy()
        means.append(mu)
        acts.append(mc.target_length_to_activation(mc.action_to_target_length(mu, env.mj_model), env.mj_data, env.mj_model))
        obs, _, term, trunc, _ = env.step(mu)
        if term or trunc:
            break
    mu, a = np.abs(np.array(means)), np.array(acts)
    print(f"epoch {agent.epoch}  steps {len(means)}")
    print(f"|mean action|: median {np.median(mu):.2f}  p90 {np.percentile(mu, 90):.2f}  share > 1: {(mu > 1).mean():.2f}")
    print(f"activation: share at 0: {(a < 0.01).mean():.2f}  share at 1: {(a > 0.99).mean():.2f}  "
          f"mean act^2: {(a ** 2).mean():.3f}")
    print(f"exploration std: mean {float(policy.log_std.exp().mean()):.3f}")


if __name__ == "__main__":
    main()
