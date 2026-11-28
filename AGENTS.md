# AGENTS.md

marswalk-model: walking-model data generator and step-cost surrogate for the Marswalk (TAPAK) route planner. Python 3.11.5 (deprl 0.5.0 caps it), MuJoCo, MyoSuite. `kinesis_backend/` runs on Python 3.8 in `Dockerfile.kinesis`.

## Commands

- `pip install -r requirements.txt -r requirements-gui.txt`, then `python -m pytest`
- All tests run in CI and must pass before a PR is ready.

## Layout

- `marswalk_sim/` simulation, labels and the quality gate (`quality.py` decides which rows train each target).
- `scripts/` generate, validate, train, check_walker. `train.py` writes `planner_lookup_mars.json`, which the webapp loads through `src/engine/models/lookup.js` (`adaptLookup`); `tests/test_lookup_contract.py` holds that contract.
- `notebooks/` `train_kaggle.ipynb` runs one fine-tune stage on Kaggle, `train_kaggle_curriculum.ipynb` runs the whole curriculum; `COLAB-AGENT-BRIEF.md` is the brief for the Colab notebook; `MYOSUITE-GPU.md` weighs the GPU option.
- `marswalk_gui/` desktop analysis app. `kinesis_backend/` KINESIS walker and Mars fine-tune.

## Rules that tests cannot enforce

- Fix the root cause. Do not hide a failure with retries, sleeps, clipping or a skipped test.
- Write no comments in new code.
- Create no markdown files unless the task asks for one.
- Commit messages are one terse line with no narration.
- Every PR description fills in Goal, Root cause, Change and Verification.
- Do not mix data from different `sim_version`s or walkers in one model.
