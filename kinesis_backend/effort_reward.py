from __future__ import annotations

import mujoco
import numpy as np

from marswalk_sim.env import FOOT_BODIES, foot_contacts

GRF_FREE_BW = 2.0


def effort(activation) -> float:
    a = np.asarray(activation, dtype=float)
    return float(np.mean(a ** 2)) if a.size else 0.0


def floor_geom(m) -> int:
    planes = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE]
    if not planes:
        raise ValueError("model has no floor plane")
    return planes[0]


def foot_body_ids(m) -> dict:
    return {side: {m.body(n).id for n in names} for side, names in FOOT_BODIES.items()}


def foot_force_bw(m, d, ground: int, feet: dict) -> dict:
    bw = float(m.body_mass.sum()) * float(np.linalg.norm(m.opt.gravity))
    return {side: f / bw for side, f in foot_contacts(m, d, ground, feet).items()}


def impact_excess(peak_bw: dict, free_bw: float = GRF_FREE_BW) -> float:
    return float(sum(max(0.0, v - free_bw) for v in peak_bw.values()))


def shaped_reward(tracking: float, upright: float, success: float, effort_mean: float, impact: float,
                  w_upright: float, w_energy: float, w_effort: float, w_impact: float) -> float:
    return (tracking * (1.0 - w_energy - w_upright) + upright * w_upright + success
            - w_effort * effort_mean - w_impact * impact)
