#!/usr/bin/env python3
"""Проверка политики по критериям T3: 3 м вперёд за 90 с без падения.
Падение: высота < 0,16 м, крен или тангаж > 50 градусов непрерывно более 0,5 с.
python3 eval_policy.py runs/<run>/policy_last.npz --speed 0.35 --episodes 10 [--randomize]"""
import argparse
import math
import multiprocessing as mp
import os

import numpy as np

from go1_env import Go1Env
from obs_utils import POLICY_DT, gravity_body, quat_yaw, wrap_pi
from policy_numpy import NumpyPolicy

DEFAULT_SCENE = os.path.expanduser("~/go1-simulator-public/models/mujoco/unitree_go1/scene.xml")


def episode(args):
    path, scene, speed, seed, randomize, yaw_hold = args
    pol = NumpyPolicy(path)
    env = Go1Env(scene, seed=seed, randomize=randomize, max_steps=10 ** 9)
    env.fixed_cmd = [speed, 0.0, 0.0]
    obs = env.reset()
    warm = int(1.5 / POLICY_DT)
    total = warm + int(90.0 / POLICY_DT)
    d = env.d
    x0 = y0 = yaw0 = None
    best = 0.0
    t_reach = None
    bad = 0
    fell = False
    for i in range(total):
        if i == warm:
            x0, y0, yaw0 = float(d.qpos[0]), float(d.qpos[1]), quat_yaw(d.qpos[3:7])
        if yaw_hold and yaw0 is not None:
            env.fixed_cmd = [speed, 0.0, float(np.clip(-1.0 * wrap_pi(quat_yaw(d.qpos[3:7]) - yaw0), -0.4, 0.4))]
        obs, _, _, _, _ = env.step(pol(obs))
        g = gravity_body(d.qpos[3:7])
        roll = math.degrees(math.atan2(g[1], -g[2]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -g[0]))))
        if d.qpos[2] < 0.16 or abs(roll) > 50 or abs(pitch) > 50:
            bad += 1
            if bad * POLICY_DT > 0.5:
                fell = True
                break
        else:
            bad = 0
        if x0 is not None:
            fwd = (d.qpos[0] - x0) * math.cos(yaw0) + (d.qpos[1] - y0) * math.sin(yaw0)
            best = max(best, fwd)
            if t_reach is None and fwd >= 3.0:
                t_reach = (i - warm) * POLICY_DT
    return best, t_reach, fell, math.degrees(wrap_pi(quat_yaw(d.qpos[3:7]) - (yaw0 or 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--scene", default=DEFAULT_SCENE)
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--no-yaw-hold", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(a.policy, a.scene, a.speed, 100 + i, a.randomize, not a.no_yaw_hold) for i in range(a.episodes)]
    with mp.Pool(a.procs) as pool:
        res = pool.map(episode, jobs)
    ok = 0
    for i, (best, tr, fell, dyaw) in enumerate(res):
        success = (best >= 3.0) and not fell
        ok += success
        print(f"эпизод {i}: {'УСПЕХ' if success else 'провал'} | макс. путь {best:5.2f} м | "
              f"3 м за {('%.1f с' % tr) if tr else '-':>7} | падение: {'да' if fell else 'нет'} | отклонение курса {dyaw:6.1f}°")
    print(f"успешных эпизодов: {ok} из {a.episodes} (скорость {a.speed} м/с, рандомизация: {a.randomize})")


if __name__ == "__main__":
    main()
