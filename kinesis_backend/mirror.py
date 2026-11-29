from __future__ import annotations

import mujoco
import numpy as np

S = np.diag([1.0, -1.0, 1.0])


def swap_side(name: str) -> str:
    for a, b in (("_r_", "_l_"), ("_l_", "_r_")):
        if a in name:
            return name.replace(a, b)
    if name.endswith("_r"):
        return name[:-2] + "_l"
    if name.endswith("_l"):
        return name[:-2] + "_r"
    if name.startswith("r_"):
        return "l_" + name[2:]
    if name.startswith("l_"):
        return "r_" + name[2:]
    return name


def side_permutation(names: list[str]) -> np.ndarray:
    index = {n: i for i, n in enumerate(names)}
    missing = [n for n in names if swap_side(n) not in index]
    if missing:
        raise ValueError(f"no mirror partner for {missing}")
    return np.array([index[swap_side(n)] for n in names])


def _names(m: mujoco.MjModel, obj: mujoco.mjtObj, count: int) -> list[str]:
    return [mujoco.mj_id2name(m, obj, i) or "" for i in range(count)]


def _rot(q: np.ndarray) -> np.ndarray:
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def _quat(r: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.ravel())
    return q


def euler_xyz_quat(angles) -> np.ndarray:
    r = np.array([1.0, 0.0, 0.0, 0.0])
    for axis, a in zip(np.eye(3), angles):
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, a)
        mujoco.mju_mulQuat(r, r.copy(), q)
    return r


class StateMirror:
    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.d = mujoco.MjData(m)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError("expected one free joint")
        self.root_q = int(m.jnt_qposadr[free[0]])
        self.joints = [j for j in range(m.njnt) if j != free[0]]
        names = _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt)
        perm = side_permutation([names[j] for j in self.joints])
        self.src = np.array([m.jnt_qposadr[self.joints[p]] for p in perm])
        self.dst = np.array([m.jnt_qposadr[j] for j in self.joints])
        self.sign = np.ones(len(self.joints))
        self.body_perm = side_permutation(_names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody)[1:]) + 1
        self.body_flip = S
        q = self._neutral(np.random.default_rng(0))
        self.body_flip = min((np.diag(f) for f in ((-1.0, 1, 1), (1, -1.0, 1), (1, 1, -1.0))),
                             key=lambda f: self._set_flip_error(f, q))
        for k, j in enumerate(self.joints):
            q = self._neutral(np.random.default_rng(k))
            q[self.dst[k]] += 0.02 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else 0.3
            errs = []
            for s in (1.0, -1.0):
                self.sign[k] = s
                self.sign[self.src == self.dst[k]] = s
                errs.append(self.position_error(q))
            s = 1.0 if errs[0] <= errs[1] else -1.0
            self.sign[k] = s
            self.sign[self.src == self.dst[k]] = s
        self.max_error = max(self.position_error(self.random_qpos(np.random.default_rng(100 + i))) for i in range(5))

    def _set_flip_error(self, flip: np.ndarray, q: np.ndarray) -> float:
        self.body_flip = flip
        return self.position_error(q)

    def _neutral(self, rng: np.random.Generator) -> np.ndarray:
        q = np.zeros(self.m.nq)
        q[self.root_q:self.root_q + 3] = [*rng.uniform(-1, 1, 2), 0.9]
        yaw, tilt = rng.uniform(-np.pi, np.pi), rng.normal(0, 0.1, 2)
        q[self.root_q + 3:self.root_q + 7] = euler_xyz_quat((tilt[0], tilt[1], yaw))
        return q

    def random_qpos(self, rng: np.random.Generator) -> np.ndarray:
        q = self._neutral(rng)
        for k, j in enumerate(self.joints):
            slide = self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
            q[self.dst[k]] = rng.uniform(-0.01, 0.01) if slide else rng.uniform(-0.4, 0.4)
        return q

    def qpos(self, q: np.ndarray) -> np.ndarray:
        out = q.copy()
        a = self.root_q
        out[a:a + 3] = S @ q[a:a + 3]
        out[a + 3:a + 7] = _quat(S @ _rot(q[a + 3:a + 7]) @ self.body_flip)
        out[self.dst] = self.sign * q[self.src]
        return out

    def _xpos(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[1:].copy()

    def position_error(self, q: np.ndarray) -> float:
        a = self._xpos(q)
        b = self._xpos(self.qpos(q))
        return float(np.abs(b[self.body_perm - 1] - a @ S).max())

    def velocity(self, q0: np.ndarray, q1: np.ndarray, dt: float) -> np.ndarray:
        v = np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m, v, dt, self.qpos(q0), self.qpos(q1))
        return v


def observation_map(observe, mirror: StateMirror, rng: np.random.Generator, samples: int = 8,
                    fixed: dict[int, tuple[int, float]] | None = None, dt: float = 0.01, tol: float = 5e-3):
    m = mirror.m
    rows, rows_m = [], []
    for _ in range(samples):
        q0 = mirror.random_qpos(rng)
        v = rng.normal(0, 1.0, m.nv)
        q1 = q0.copy()
        mujoco.mj_integratePos(m, q1, v, dt)
        goal = np.array([*rng.uniform(-2, 2, 2), 0.94])
        rows.append(observe(q1, v, goal))
        rows_m.append(observe(mirror.qpos(q1), mirror.velocity(q0, q1, dt), S @ goal))
    o, om = np.array(rows), np.array(rows_m)
    n = o.shape[1]
    perm, sign = np.arange(n), np.ones(n)
    fixed = fixed or {}
    scale = 1.0 + np.abs(o).max(axis=0)
    for i in range(n):
        if i in fixed:
            perm[i], sign[i] = fixed[i]
            continue
        if np.ptp(o[:, i]) < tol and np.ptp(om[:, i]) < tol and abs(om[0, i] - o[0, i]) < tol:
            continue
        dist = np.abs(np.arange(n) - i)
        best = None
        for s in (1.0, -1.0):
            err = np.abs(om[:, [i]] - s * o).max(axis=0) / scale
            ok = np.flatnonzero(err < tol)
            if ok.size:
                j = int(ok[dist[ok].argmin()])
                if best is None or dist[j] < dist[best[0]]:
                    best = (j, s)
        if best is None:
            raise ValueError(f"observation {i} has no mirror partner")
        perm[i], sign[i] = best
    free = np.setdiff1d(np.arange(n), list(fixed))
    residual = float((np.abs(om - o[:, perm] * sign)[:, free] / scale[free]).max())
    return perm, sign, residual
