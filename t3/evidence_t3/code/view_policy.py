#!/usr/bin/env python3
"""Просмотр походки в окне MuJoCo (среда обучения, без Docker и ROS).
python3 view_policy.py runs/<папка>/policy_snapshot_v1.npz --speed 0.35 [--randomize]"""
import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from go1_env import Go1Env
from obs_utils import POLICY_DT, quat_yaw, wrap_pi
from policy_numpy import NumpyPolicy

DEFAULT_SCENE = os.path.expanduser("~/go1-simulator-public/models/mujoco/unitree_go1/scene.xml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--scene", default=DEFAULT_SCENE)
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--randomize", action="store_true")
    a = ap.parse_args()
    pol = NumpyPolicy(a.policy)
    env = Go1Env(a.scene, seed=7, randomize=a.randomize, max_steps=10 ** 9)
    env.fixed_cmd = [a.speed, 0.0, 0.0]
    obs = env.reset()
    yaw_ref = quat_yaw(env.d.qpos[3:7])
    with mujoco.viewer.launch_passive(env.m, env.d) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = 1
        v.cam.distance = 2.5
        v.cam.azimuth = 135
        v.cam.elevation = -20
        while v.is_running():
            t0 = time.time()
            with v.lock():
                wz = float(np.clip(-1.0 * wrap_pi(quat_yaw(env.d.qpos[3:7]) - yaw_ref), -0.4, 0.4))
                env.fixed_cmd = [a.speed, 0.0, wz]
                obs, _, term, _, _ = env.step(pol(obs))
                if term:                       # упал: начать заново
                    obs = env.reset()
                    yaw_ref = quat_yaw(env.d.qpos[3:7])
            v.sync()
            time.sleep(max(0.0, POLICY_DT - (time.time() - t0)))


if __name__ == "__main__":
    main()
