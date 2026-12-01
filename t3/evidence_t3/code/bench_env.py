#!/usr/bin/env python3
"""Замер скорости физики Go1 на CPU. Закон управления как в go1_mujoco.py:
tau = clip(kp*(q_des - q) - kd*dq), встроенные позиционные приводы выключены, шаг физики 2 мс.
Запуск: python3 bench_env.py [путь/к/scene.xml]"""
import multiprocessing as mp
import os
import sys
import time

import mujoco
import numpy as np

SCENE = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else
                           "~/go1-simulator-public/models/mujoco/unitree_go1/scene.xml")
NAMES = [f"{l}_{j}_joint" for l in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
LIM = np.array([23.7, 23.7, 35.55] * 4)
DEFAULT = np.array([0.0, 0.9, -1.8] * 4)
KP, KD, DECIMATION = 20.0, 0.5, 10   # политика 50 Гц = 10 шагов по 2 мс


def make():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    m.actuator_gainprm[:, 0] = 0.0
    m.actuator_biasprm[:, :] = 0.0
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    return m, d, key


def worker(args):
    seconds, seed = args
    m, d, key = make()
    qadr = [int(m.joint(n).qposadr[0]) for n in NAMES]
    dadr = [int(m.joint(n).dofadr[0]) for n in NAMES]
    rng = np.random.default_rng(seed)
    mujoco.mj_resetDataKeyframe(m, d, key)
    steps = pol = resets = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        qdes = DEFAULT + rng.uniform(-1, 1, 12) * 0.25
        for _ in range(DECIMATION):
            tau = np.clip(KP * (qdes - d.qpos[qadr]) - KD * d.qvel[dadr], -LIM, LIM)
            d.qfrc_applied[dadr] = tau
            mujoco.mj_step(m, d)
            steps += 1
        pol += 1
        if d.qpos[2] < 0.16 or not np.all(np.isfinite(d.qpos)):
            mujoco.mj_resetDataKeyframe(m, d, key)
            resets += 1
    return steps, pol, resets, time.perf_counter() - t0


if __name__ == "__main__":
    print(f"mujoco {mujoco.__version__}, сцена: {SCENE}, ядер: {os.cpu_count()}")
    for n in (1, 4, 8):
        with mp.Pool(n) as pool:
            res = pool.map(worker, [(10.0, i) for i in range(n)])
        steps = sum(r[0] for r in res)
        pol = sum(r[1] for r in res)
        wall = max(r[3] for r in res)
        print(f"{n} проц.: физика {steps / wall:8.0f} шагов/с, "
              f"политика {pol / wall:7.0f} шагов/с, сброс по падению: {sum(r[2] for r in res)}")
