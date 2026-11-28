# marswalk-model on Google Colab: brief for the notebook agent

Repo: https://github.com/Astro-Reza/marswalk-model (branch `main`). Rules for code changes: `AGENTS.md`.

## Goal

One notebook, `notebooks/train_colab.ipynb`, that runs the full loop on a Colab GPU:
fine-tune KINESIS → check walker → generate data → validate → train → export `planner_lookup_mars.json`.

## Hard constraints

- KINESIS needs **Python 3.8** + torch 1.13.1. Colab's own Python is newer. Use a `uv` venv at `~/kinesis/.venv`. Do not use Colab's Python for KINESIS.
- `deprl 0.5.0` caps Python at **3.11.5**. Only needed for the `myoleg-deprl` walker. Use `--walker kinesis`.
- Headless MuJoCo: set `MUJOCO_GL=egl`.
- Colab disk resets. Save checkpoints and data to Google Drive.
- Do not change label, quality or calibration code to make a run pass. Fix the walker instead.

## Cells

1. **GPU check**: `!nvidia-smi`.
2. **Mount Drive**: `drive.mount('/content/drive')`. Set `OUT=/content/drive/MyDrive/marswalk`.
3. **Setup**: `!git clone https://github.com/Astro-Reza/marswalk-model ~/marswalk-model && bash ~/marswalk-model/kinesis_backend/setup_ec2.sh main`. This installs uv, clones KINESIS at the pinned commit, builds the 3.8 venv and downloads the weights from Hugging Face.
4. **Restore checkpoint**: copy `$OUT/ckpt/model.pth` (if present) to `~/kinesis/data/trained_models/legs/target-reach-mars/model.pth`.
5. **Fine-tune one stage** (env vars `KINESIS_DIR=~/kinesis`, `PY=~/kinesis/.venv/bin/python`):
   `cd ~/marswalk-model && $PY kinesis_backend/finetune_mars.py --epochs 100 --threads <nproc-2> --gravity-floor <G> --suit-cap <S> -- learning.save_curr_frequency=10`
   Stage order: `9.81/0` → `8.81/0` → … → `3.711/0` → `3.711/20` → `3.711/40` → `3.711/60`.
   Copy `model.pth` to `$OUT/ckpt/` after the run.
6. **Gate**: `KINESIS_CHECKPOINT_DIR=~/kinesis/data/trained_models/legs/target-reach-mars $PY scripts/check_walker.py --walker kinesis --repeats 5 --out $OUT/check_<stage>.json`. Show the stage table. Go to the next stage only if the current stage walks at least 4 of 5.
7. **Generate** (only when `ready_to_generate` is true): loop `--shard-index 0..N` of `$PY scripts/generate.py --walker kinesis --out $OUT/runs/<run_id> --num-maps 4`.
8. **Validate**: `python scripts/validate.py --data $OUT/runs/<run_id> --out $OUT/runs/<run_id>/quality.json`.
9. **Train**: `python scripts/train.py --data $OUT/runs/<run_id> --out $OUT/models/<run_id> --require-quality`.
10. **Report**: plot `effort`, `peak_grf_bw`, `cot_cal_J_per_kg_m` vs slope, fall rate vs slope, and the lookup `cot` / `fall` grids.

Cells 8 to 10 run in Colab's own Python after `pip install -r requirements.txt` (skip `deprl` and `myosuite` if they fail to install: validate and train do not need them).

## Exit criteria

| Check | Target |
| --- | --- |
| Mars + 40 kg suit, flat, walked | ≥ 4 of 5 |
| `effort` on level Earth | ≤ 0.1 |
| `cot_calibration_kinesis` check | pass |
| Median `peak_grf_bw` | ≤ 3 |
| Walked rows per run | ≥ 200 |
| `validate.py` verdict | not fail |

## What the agent can improve

1. **Resume-safe training**: auto-save to Drive every N epochs and auto-resume after a Colab disconnect.
2. **Live metrics**: log `effort`, `peak_grf_bw` and `impact_excess_bw` (already in step `info`) per epoch, and plot them in the notebook.
3. **Reward weight sweep**: short runs over `--effort-weight` {0.5, 1, 2} and `--impact-weight` {0.02, 0.05, 0.1}, then pick by the gate result.
4. **Parallel generate**: run shards in parallel processes, one per CPU.
5. **Slope stage**: add terrain patches to the fine-tune env (plan stage 4, not built yet).
6. **Notebook test**: a smoke cell that runs every stage for 1 epoch and 1 shard, so breakage shows in minutes.

Anything that changes repo code goes in a PR to `main`, one concern per PR, with tests.
