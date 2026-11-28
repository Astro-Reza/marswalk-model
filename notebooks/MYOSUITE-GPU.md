# MyoSuite on GPU: option for faster walker training

## What it is

MyoSuite 3.1 (`pip install "myosuite[mjlab]"`) runs its MyoLeg tasks on the GPU through mjlab (MuJoCo Warp). Thousands of simulations step in parallel on one GPU and train with rsl_rl PPO. `myoLegRoughTerrainWalk-v0` already walks on rough ground.

## How it differs from our KINESIS fine-tune

| | KINESIS (now) | MyoSuite mjlab |
| --- | --- | --- |
| Simulation | CPU, one process per core | GPU, all environments in one batch |
| Speed limit | Kaggle CPU count | GPU memory |
| Starting policy | pretrained walker (human-like EMG) | trained from scratch |
| Reward | ours: tracking, upright, effort, impact | MyoSuite walking reward |
| Mars gravity | `--gravity-floor` | `--env.sim.mujoco.gravity 0 0 -3.711` |
| Suit pack, effort, impact terms | built | not built |
| Labels for the planner | `scripts/generate.py` | not wired |

On the GPU, many more steps per second are likely. The cost is starting from scratch and rebuilding our reward and suit pack on mjlab.

## 10-minute test on Kaggle (T4)

```python
!pip install -q "myosuite[mjlab]"
!nvidia-smi
!train myoLegRoughTerrainWalk-v0 --env.scene.num-envs 1024 --env.sim.mujoco.gravity 0 0 -3.711 --agent.max-iterations 50 --log-root /kaggle/working/mjlab
```

Write down:

1. Steps per second from the training log. Compare with KINESIS: `num_s / (T_s + T_u)` from an epoch line.
2. GPU memory used. If it runs out, halve `--env.scene.num-envs`.
3. Whether the episode reward rises over the 50 iterations.

## When to switch

Switch only if the test is at least 10x faster than KINESIS and the reward rises. Then the work would be, one PR each:

1. Port the effort and impact terms (`kinesis_backend/effort_reward.py`) to an mjlab reward.
2. Add the suit pack and the gravity/suit curriculum to the mjlab env config.
3. Add an `mjlab` walker in `marswalk_sim/walkers` so `check_walker.py` and `generate.py` can use it.

Otherwise keep KINESIS: it already walks like a human and only needs the Mars fine-tune.
