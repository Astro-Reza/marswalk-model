import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from test_train import fake_shard

ROOT = Path(__file__).resolve().parents[1]


def increasing(axis):
    return isinstance(axis, list) and len(axis) >= 2 and all(np.isfinite(axis)) and all(np.diff(axis) > 0)


def table_ok(t, rows, cols, lo, hi):
    a = np.asarray(t, dtype=float)
    return a.shape == (rows, cols) and np.isfinite(a).all() and (a >= lo).all() and (a <= hi).all()


def assert_webapp_can_load(lookup):
    assert increasing(lookup["slope_deg"]) and increasing(lookup["roughness_m"])
    assert lookup["roughness_m"][0] >= 0
    assert np.isfinite(lookup["gravity"]) and np.isfinite(lookup["suit_mass_kg"])
    rows, cols = len(lookup["roughness_m"]), len(lookup["slope_deg"])
    assert table_ok(lookup["cot"], rows, cols, 1e-6, 1e3)
    assert table_ok(lookup["fall"], rows, cols, 0.0, 1.0)


def test_planner_lookup_meets_webapp_adapt_lookup(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for s in range(3):
        fake_shard(rng, s).to_parquet(data / f"part-{s:05d}-0000.parquet", index=False)
    out = tmp_path / "model"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--data", str(data), "--out", str(out)],
                   check=True, capture_output=True)
    lookup = json.loads((out / "planner_lookup_mars.json").read_text())
    assert_webapp_can_load(lookup)
    assert abs(lookup["gravity"] - 3.711) <= 0.05
