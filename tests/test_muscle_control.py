import time

import mujoco
import numpy as np
import pytest

from kinesis_backend import muscle_control as mc


def kinesis_reference(lengths, data, model):
    out = []
    for i in range(model.nu):
        length = data.actuator_length[i]
        velocity = data.actuator_velocity[i]
        peak = model.actuator_biasprm[i, 2]
        kp = 5 * peak
        kd = 0.1 * kp
        force = np.clip(kp * (lengths[i] - length) - kd * velocity, -peak, 0)
        bias = mujoco.mju_muscleBias(length, model.actuator_lengthrange[i], model.actuator_acc0[i],
                                     model.actuator_biasprm[i, :9])
        gain = min(-1, mujoco.mju_muscleGain(length, velocity, model.actuator_lengthrange[i],
                                             model.actuator_acc0[i], model.actuator_gainprm[i, :9]))
        out.append(np.clip((force - bias) / gain, 0, 1))
    return np.array(out)


@pytest.fixture(scope="module")
def leg():
    from myosuite.utils import gym
    env = gym.make("myoLegWalk-v0").unwrapped
    env.reset(seed=0)
    return env.model, env.data


def test_matches_kinesis_loop_on_myoleg(leg):
    m, d = leg
    rng = np.random.default_rng(0)
    for _ in range(50):
        d.qpos[7:] += rng.normal(0, 0.05, m.nq - 7)
        d.qvel[:] = rng.normal(0, 1.0, m.nv)
        mujoco.mj_forward(m, d)
        action = rng.uniform(-1, 1, m.nu)
        lengths = mc.action_to_target_length(action, m)
        np.testing.assert_allclose(mc.target_length_to_activation(lengths, d, m),
                                   kinesis_reference(lengths, d, m), atol=1e-9)


def test_muscle_curves_match_mujoco_everywhere(leg):
    m, _ = leg
    gain, bias, lr, acc0 = mc._params(m)
    rng = np.random.default_rng(1)
    for _ in range(200):
        span = lr[:, 1] - lr[:, 0]
        length = lr[:, 0] + rng.uniform(-0.5, 1.5, m.nu) * span
        velocity = rng.uniform(-3, 3, m.nu)
        g = mc.muscle_gain(length, velocity, lr, acc0, gain)
        b = mc.muscle_bias(length, lr, acc0, bias)
        for i in range(m.nu):
            assert g[i] == pytest.approx(mujoco.mju_muscleGain(length[i], velocity[i], lr[i], acc0[i], gain[i]), abs=1e-9)
            assert b[i] == pytest.approx(mujoco.mju_muscleBias(length[i], lr[i], acc0[i], bias[i]), abs=1e-9)


def test_faster_than_kinesis_loop(leg):
    m, d = leg
    lengths = mc.action_to_target_length(np.zeros(m.nu), m)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        kinesis_reference(lengths, d, m)
    slow = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        mc.target_length_to_activation(lengths, d, m)
    fast = time.perf_counter() - t0
    print(f"KINESIS loop {slow / n * 1e6:.0f} us, vectorised {fast / n * 1e6:.0f} us, {slow / fast:.1f}x")
    assert fast * 3 < slow
