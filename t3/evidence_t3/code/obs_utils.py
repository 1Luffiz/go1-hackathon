"""Общие константы и сборка наблюдений. Используется и в обучении, и в узле политики
(один и тот же код, чтобы наблюдения не разошлись)."""
import math

import numpy as np

DEFAULT_Q = np.array([0.0, 0.9, -1.8] * 4)          # поза home из модели
Q_LO = np.array([-0.863, -0.686, -2.818] * 4)
Q_HI = np.array([0.863, 4.501, -0.888] * 4)
ACTION_SCALE = 0.25
ACTION_CLIP = 5.0
CMD_SCALE = np.array([2.0, 2.0, 0.25])
POLICY_DT = 0.02                                    # 50 Гц
GAIT_FREQ = 2.0                                     # Гц, ритм рыси
OBS_DIM = 47
ACT_DIM = 12


def gravity_body(quat):
    """Единичный вектор силы тяжести в системе корпуса. quat = (w, x, y, z)."""
    w, x, y, z = (float(v) for v in quat)
    return np.array([-2.0 * (x * z - w * y),
                     -2.0 * (y * z + w * x),
                     -(w * w - x * x - y * y + z * z)])


def quat_yaw(quat):
    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def build_obs(gyro, grav, q, dq, cmd, last_action, phase):
    """47 значений: gyro(3), gravity(3), cmd(3), q-default(12), dq(12), last_action(12), sin, cos."""
    return np.concatenate([
        np.asarray(gyro, dtype=float) * 0.25,
        np.asarray(grav, dtype=float),
        np.asarray(cmd, dtype=float) * CMD_SCALE,
        np.asarray(q, dtype=float) - DEFAULT_Q,
        np.asarray(dq, dtype=float) * 0.05,
        np.asarray(last_action, dtype=float),
        [math.sin(phase), math.cos(phase)],
    ]).astype(np.float32)
