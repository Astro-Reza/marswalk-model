import mujoco
import numpy as np
import pytest

from kinesis_backend.effort_reward import (effort, floor_geom, foot_body_ids, foot_force_bw, impact_excess,
                                           shaped_reward)
from kinesis_backend.finetune_mars import sample_gravity
from marswalk_sim import config as C

FEET = """<mujoco><option timestep="0.001"/><worldbody>
  <geom name="floor" type="plane" size="5 5 .1"/>
  <body name="pelvis" pos="0 0 {z}"><freejoint/><geom type="box" size="0.15 0.15 0.05" mass="70"/>
    <body name="calcn_r" pos="0 -0.1 -0.06"><geom type="box" size="0.05 0.04 0.01" mass="1"/>
      <body name="toes_r" pos="0.08 0 0"><geom type="box" size="0.02 0.04 0.01" mass="0.2"/></body></body>
    <body name="calcn_l" pos="0 0.1 -0.06"><geom type="box" size="0.05 0.04 0.01" mass="1"/>
      <body name="toes_l" pos="0.08 0 0"><geom type="box" size="0.02 0.04 0.01" mass="0.2"/></body></body>
  </body></worldbody></mujoco>"""


def run(z, steps):
    m = mujoco.MjModel.from_xml_string(FEET.format(z=z))
    d = mujoco.MjData(m)
    ground, feet = floor_geom(m), foot_body_ids(m)
    peak = {}
    for _ in range(steps):
        mujoco.mj_step(m, d)
        for side, v in foot_force_bw(m, d, ground, feet).items():
            peak[side] = max(peak.get(side, 0.0), v)
    return m, d, ground, feet, peak


def test_standing_feet_carry_body_weight():
    m, d, ground, feet, _ = run(0.075, 1500)
    total = sum(foot_force_bw(m, d, ground, feet).values())
    assert total == pytest.approx(1.0, rel=0.05)


def test_drop_is_an_impact_and_standing_is_not():
    *_, standing = run(0.075, 1500)
    *_, dropped = run(1.0, 1500)
    assert impact_excess({k: v for k, v in standing.items()}) < impact_excess(dropped)
    assert impact_excess(dropped) > 0


def test_effort_and_reward_penalise_co_contraction():
    relaxed, braced = np.full(80, 0.1), np.full(80, 0.55)
    assert effort(relaxed) == pytest.approx(0.01) and effort(braced) == pytest.approx(0.3025)
    base = dict(tracking=0.75, upright=1.0, success=0.0, w_upright=0.1, w_energy=0.1, w_effort=1.0, w_impact=0.05)
    assert shaped_reward(effort_mean=effort(relaxed), impact=0.0, **base) - \
        shaped_reward(effort_mean=effort(braced), impact=0.0, **base) == pytest.approx(0.2925)
    assert shaped_reward(effort_mean=0.0, impact=3.6, **base) == pytest.approx(0.6 + 0.1 - 0.18)


@pytest.mark.parametrize("floor,lo,hi,mars", [(C.G_EARTH, C.G_EARTH, C.G_EARTH, False),
                                             (7.81, 7.81, C.G_EARTH, False),
                                             (C.G_MARS, C.G_MARS, C.G_EARTH, True)])
def test_gravity_floor(floor, lo, hi, mars):
    rng = np.random.default_rng(0)
    g = np.array([sample_gravity(rng, 0.5, floor) for _ in range(400)])
    assert g.min() >= lo - 1e-9 and g.max() <= hi + 1e-9
    assert (np.isclose(g, C.G_MARS).mean() > 0.4) == mars
