import mujoco
import numpy as np
import pytest

from kinesis_backend.mirror import StateMirror, observation_map, side_permutation, swap_side


def test_swap_side_names():
    assert swap_side("femur_r") == "femur_l"
    assert swap_side("knee_angle_l_translation2") == "knee_angle_r_translation2"
    assert swap_side("r_foot") == "l_foot"
    assert swap_side("pelvis") == "pelvis"


def test_unpaired_name_raises():
    with pytest.raises(ValueError):
        side_permutation(["femur_r", "tibia_l"])


@pytest.fixture(scope="module")
def mirror():
    from myosuite.utils import gym
    env = gym.make("myoLegWalk-v0").unwrapped
    env.reset(seed=0)
    return StateMirror(env.model)


def test_mirrored_pose_is_reflected(mirror):
    assert mirror.max_error < 1e-5
    q = mirror.random_qpos(np.random.default_rng(3))
    d = mirror.d
    d.qpos[:] = mirror.qpos(mirror.qpos(q))
    mujoco.mj_kinematics(mirror.m, d)
    twice = d.xpos.copy()
    d.qpos[:] = q
    mujoco.mj_kinematics(mirror.m, d)
    assert np.allclose(twice, d.xpos, atol=1e-9)


def test_observation_map_finds_reflection(mirror):
    m, d = mirror.m, mirror.d
    vel = np.zeros(6)

    def observe(q, v, goal):
        d.qpos[:] = q
        d.qvel[:] = v
        mujoco.mj_forward(m, d)
        rows = []
        for b in range(1, m.nbody):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
            rows.append(np.concatenate([d.xipos[b], vel[3:]]))
        return np.concatenate([np.ravel(rows), goal])

    perm, sign, residual = observation_map(observe, mirror, np.random.default_rng(0))
    assert residual < 1e-4
    femur_r, femur_l = m.body("femur_r").id - 1, m.body("femur_l").id - 1
    assert perm[6 * femur_r + 1] == 6 * femur_l + 1 and sign[6 * femur_r + 1] == -1
    assert perm[6 * femur_r] == 6 * femur_l and sign[6 * femur_r] == 1
