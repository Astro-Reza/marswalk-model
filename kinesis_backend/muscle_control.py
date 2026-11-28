from __future__ import annotations

import numpy as np

MINVAL = 1e-15


def _params(model):
    gain = np.asarray(model.actuator_gainprm[:, :9], dtype=float)
    bias = np.asarray(model.actuator_biasprm[:, :9], dtype=float)
    lr = np.asarray(model.actuator_lengthrange, dtype=float)
    acc0 = np.asarray(model.actuator_acc0, dtype=float)
    return gain, bias, lr, acc0


def _force_scale(prm, acc0):
    force = prm[:, 2].copy()
    neg = force < 0
    force[neg] = prm[neg, 3] / np.maximum(MINVAL, acc0[neg])
    return force


def _norm_length(length, prm, lr):
    L0 = (lr[:, 1] - lr[:, 0]) / np.maximum(MINVAL, prm[:, 1] - prm[:, 0])
    return prm[:, 0] + (length - lr[:, 0]) / np.maximum(MINVAL, L0), L0


def _gain_length(L, lmin, lmax):
    a = 0.5 * (lmin + 1)
    b = 0.5 * (1 + lmax)
    out = np.zeros_like(L)
    r1 = (L >= lmin) & (L <= a)
    r2 = (L > a) & (L <= 1)
    r3 = (L > 1) & (L <= b)
    r4 = (L > b) & (L <= lmax)
    x = (L - lmin) / np.maximum(MINVAL, a - lmin)
    out[r1] = 0.5 * x[r1] ** 2
    x = (1 - L) / np.maximum(MINVAL, 1 - a)
    out[r2] = 1 - 0.5 * x[r2] ** 2
    x = (L - 1) / np.maximum(MINVAL, b - 1)
    out[r3] = 1 - 0.5 * x[r3] ** 2
    x = (lmax - L) / np.maximum(MINVAL, lmax - b)
    out[r4] = 0.5 * x[r4] ** 2
    return out


def muscle_gain(length, velocity, lr, acc0, prm):
    force = _force_scale(prm, acc0)
    L, L0 = _norm_length(length, prm, lr)
    V = velocity / np.maximum(MINVAL, L0 * prm[:, 6])
    FL = _gain_length(L, prm[:, 4], prm[:, 5])
    fvmax = prm[:, 8]
    y = fvmax - 1
    FV = np.where(V <= -1, 0.0,
                  np.where(V <= 0, (V + 1) ** 2,
                           np.where(V <= y, fvmax - (y - V) ** 2 / np.maximum(MINVAL, y), fvmax)))
    return -force * FL * FV


def muscle_bias(length, lr, acc0, prm):
    force = _force_scale(prm, acc0)
    L, _ = _norm_length(length, prm, lr)
    b = 0.5 * (1 + prm[:, 5])
    fpmax = prm[:, 7]
    x1 = (L - 1) / np.maximum(MINVAL, b - 1)
    x2 = (L - b) / np.maximum(MINVAL, b - 1)
    return np.where(L <= 1, 0.0,
                    np.where(L <= b, -force * fpmax * 0.5 * x1 ** 2, -force * fpmax * (0.5 + x2)))


def action_to_target_length(action, model):
    hi = np.asarray(model.actuator_lengthrange[:, 1], dtype=float)
    return (np.asarray(action, dtype=float) + 1) / 2 * hi


def target_length_to_activation(lengths, data, model):
    gain_prm, bias_prm, lr, acc0 = _params(model)
    length = np.asarray(data.actuator_length, dtype=float)
    velocity = np.asarray(data.actuator_velocity, dtype=float)
    peak = bias_prm[:, 2]
    kp = 5 * peak
    kd = 0.1 * kp
    force = np.clip(kp * (np.asarray(lengths, dtype=float) - length) - kd * velocity, -peak, 0)
    bias = muscle_bias(length, lr, acc0, bias_prm)
    gain = np.minimum(-1.0, muscle_gain(length, velocity, lr, acc0, gain_prm))
    return np.clip((force - bias) / gain, 0, 1)


def install(module) -> None:
    module.action_to_target_length = action_to_target_length
    module.target_length_to_activation = target_length_to_activation
