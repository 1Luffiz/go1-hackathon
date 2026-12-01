"""Среда Go1: копия симулятора go1_mujoco.py для обучения.
Закон управления как в симуляторе: tau = clip(kp*(q_des - q) - kd*dq), встроенные приводы выключены,
шаг физики 2 мс. Плюс эмуляция Safety Block (шаг цели <= 4,5 градуса за 10 мс) и задержки команд."""
import math
import os

import mujoco
import numpy as np

from obs_utils import (ACT_DIM, ACTION_CLIP, ACTION_SCALE, DEFAULT_Q, GAIT_FREQ, POLICY_DT, Q_HI, Q_LO,
                       build_obs, gravity_body)

JOINTS = [f"{l}_{j}_joint" for l in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
LIM = np.array([23.7, 23.7, 35.55] * 4)
KP, KD = 25.0, 0.5
DECIM = 10                          # 10 x 2 мс = 20 мс
SAFETY_STEP = math.radians(4.5)
SAFETY_EVERY = 5                    # физических шагов = 10 мс
FOOT_THR = 0.012
GAIT_OFFSETS = np.array([0.0, math.pi, math.pi, 0.0])   # FR, FL, RR, RL: диагональная рысь
GAIT_DUTY = 0.6
AIR_TARGET = 0.2
TWO_PI = 2.0 * math.pi


class Go1Env:
    def __init__(self, scene, seed=0, randomize=True, max_steps=1000):
        self.m = mujoco.MjModel.from_xml_path(scene)
        self.d = mujoco.MjData(self.m)
        m = self.m
        m.actuator_gainprm[:, 0] = 0.0
        m.actuator_biasprm[:, :] = 0.0
        self.key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        qadr = [int(m.joint(n).qposadr[0]) for n in JOINTS]
        dadr = [int(m.joint(n).dofadr[0]) for n in JOINTS]
        assert qadr == list(range(7, 19)) and dadr == list(range(6, 18)), (qadr, dadr)
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.max_steps = max_steps
        self.nom_mass = m.body_mass.copy()
        self.nom_fric = m.geom_friction.copy()
        self.nom_damp = m.dof_damping.copy()
        self.nom_floss = m.dof_frictionloss.copy()
        self.feet = self._foot_geoms()
        self.foot_r = m.geom_size[self.feet, 0].copy()
        self.fixed_cmd = None
        self.cmd = np.zeros(3)
        self.inv = np.zeros(4)
        self.tmp = np.zeros(3)
        self.ep_ret = 0.0
        self.t = 0

    def _foot_geoms(self):
        out = []
        for leg in ("FR", "FL", "RR", "RL"):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf")
            geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == bid]
            spheres = [g for g in geoms if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
            out.append((spheres or geoms)[-1])
        return np.array(out)

    # ------------------------------------------------------------------ сброс
    def reset(self):
        m, d, rng = self.m, self.d, self.rng
        mujoco.mj_resetDataKeyframe(m, d, self.key)
        m.body_mass[:] = self.nom_mass
        m.geom_friction[:] = self.nom_fric
        m.dof_damping[:] = self.nom_damp
        m.dof_frictionloss[:] = self.nom_floss
        self.kp, self.kd, self.delay = KP, KD, 5
        if self.randomize:
            m.geom_friction[:, 0] = self.nom_fric[:, 0] * rng.uniform(0.5, 1.25)
            m.body_mass[1] = self.nom_mass[1] + rng.uniform(-1.0, 1.0)
            m.dof_damping[6:18] = self.nom_damp[6:18] * rng.uniform(0.7, 1.3)
            m.dof_frictionloss[6:18] = self.nom_floss[6:18] * rng.uniform(0.5, 1.5)
            self.kp = KP * rng.uniform(0.85, 1.15)
            self.kd = KD * rng.uniform(0.85, 1.15)
            self.delay = int(rng.integers(2, 10))
            d.qpos[7:19] += rng.uniform(-0.05, 0.05, 12)
        mujoco.mj_forward(m, d)
        self.q_cmd = d.qpos[7:19].copy()
        self.q_safe = d.qpos[7:19].copy()
        self.last_action = np.zeros(ACT_DIM)
        self.phase = float(rng.uniform(0, TWO_PI)) if self.randomize else 0.0
        self.t = 0
        self.ep_ret = 0.0
        self.air_time = np.zeros(4)
        self.last_contact = np.zeros(4, dtype=bool)
        self.cmd_timer = 0
        self._sample_command()
        return self._obs()

    def _sample_command(self):
        rng = self.rng
        if self.fixed_cmd is not None:
            self.cmd = np.array(self.fixed_cmd, dtype=float)
            return
        vx = rng.uniform(0.15, 0.55) if rng.random() > 0.1 else 0.0
        vy = rng.uniform(-0.1, 0.1) if rng.random() < 0.5 else 0.0
        wz = rng.uniform(-0.4, 0.4) if rng.random() < 0.5 else 0.0
        self.cmd = np.array([vx, vy, wz])
        self.cmd_timer = int(rng.integers(150, 300))

    # ------------------------------------------------------------------ наблюдения
    def _obs(self):
        d, rng = self.d, self.rng
        if self.fixed_cmd is not None:
            self.cmd = np.array(self.fixed_cmd, dtype=float)
        gyro = d.qvel[3:6].copy()
        grav = gravity_body(d.qpos[3:7])
        q = d.qpos[7:19].copy()
        dq = d.qvel[6:18].copy()
        if self.randomize:
            gyro += rng.normal(0, 0.05, 3)
            grav += rng.normal(0, 0.02, 3)
            q += rng.normal(0, 0.01, 12)
            dq += rng.normal(0, 0.2, 12)
        return build_obs(gyro, grav, q, dq, self.cmd, self.last_action, self.phase)

    # ------------------------------------------------------------------ шаг
    def step(self, action):
        m, d = self.m, self.d
        a = np.clip(np.asarray(action, dtype=float), -ACTION_CLIP, ACTION_CLIP)
        q_new = np.clip(DEFAULT_Q + ACTION_SCALE * a, Q_LO, Q_HI)
        tau_sq = 0.0
        for k in range(DECIM):
            if k == self.delay:
                self.q_cmd = q_new
            if k % SAFETY_EVERY == 0:
                err = self.q_cmd - self.q_safe
                mx = float(np.max(np.abs(err)))
                if mx > SAFETY_STEP:
                    err *= SAFETY_STEP / mx
                self.q_safe += err
            tau = np.clip(self.kp * (self.q_safe - d.qpos[7:19]) - self.kd * d.qvel[6:18], -LIM, LIM)
            d.qfrc_applied[6:18] = tau
            mujoco.mj_step(m, d)
            tau_sq += float(tau @ tau)
        tau_sq /= DECIM

        quat = d.qpos[3:7]
        mujoco.mju_negQuat(self.inv, quat)
        mujoco.mju_rotVecQuat(self.tmp, d.qvel[0:3], self.inv)
        vb = self.tmp.copy()
        g = gravity_body(quat)
        gyro = d.qvel[3:6]
        z = float(d.qpos[2])
        q = d.qpos[7:19]
        contact = d.geom_xpos[self.feet, 2] < self.foot_r + FOOT_THR

        cmd = self.cmd
        lin_err = (cmd[0] - vb[0]) ** 2 + (cmd[1] - vb[1]) ** 2
        r = 1.5 * math.exp(-lin_err / 0.15) + 0.5 * math.exp(-(cmd[2] - gyro[2]) ** 2 / 0.25)
        r -= 2.0 * vb[2] ** 2 + 0.05 * (gyro[0] ** 2 + gyro[1] ** 2)
        r -= 2.0 * (g[0] ** 2 + g[1] ** 2)
        r -= 2e-5 * tau_sq
        r -= 0.01 * float(np.sum((a - self.last_action) ** 2))
        r -= 10.0 * (z - 0.27) ** 2
        r -= 0.3 * float(np.sum(q[0::3] ** 2)) + 0.02 * float(np.sum((q - DEFAULT_Q) ** 2))
        moving = abs(cmd[0]) > 0.1
        contact_f = contact | self.last_contact
        first = (self.air_time > 0.0) & contact_f
        self.air_time += POLICY_DT
        if moving:
            r += 1.0 * float(np.sum((self.air_time - AIR_TARGET) * first))
            ph = (self.phase + GAIT_OFFSETS) % TWO_PI
            r += 0.5 * float(np.mean(contact == (ph < TWO_PI * GAIT_DUTY)))
        self.air_time *= ~contact_f
        self.last_contact = contact

        self.last_action = a
        self.phase = (self.phase + TWO_PI * GAIT_FREQ * POLICY_DT) % TWO_PI
        self.t += 1
        self.ep_ret += r
        if self.randomize and self.t % 200 == 0:
            d.qvel[0:2] += self.rng.uniform(-0.3, 0.3, 2)
        if self.fixed_cmd is None:
            self.cmd_timer -= 1
            if self.cmd_timer <= 0:
                self._sample_command()

        terminated = bool(z < 0.18 or g[2] > -0.75)
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(), float(r), terminated, truncated, {"vx": float(vb[0])}


def vec_worker(conn, scene, n_envs, seed, kw):
    """Процесс-воркер: n_envs сред, автосброс по завершении эпизода."""
    envs = [Go1Env(scene, seed=seed + i, **kw) for i in range(n_envs)]
    conn.send(np.stack([e.reset() for e in envs]))
    obs_dim = envs[0]._obs().shape[0]
    while True:
        cmd, data = conn.recv()
        if cmd == "close":
            break
        obs = np.zeros((n_envs, obs_dim), np.float32)
        fin = np.zeros((n_envs, obs_dim), np.float32)
        rew = np.zeros(n_envs)
        term = np.zeros(n_envs, bool)
        trunc = np.zeros(n_envs, bool)
        infos = []
        for i, (e, a) in enumerate(zip(envs, data)):
            o, r, te, tr, _ = e.step(a)
            if te or tr:
                fin[i] = o
                infos.append((e.ep_ret, e.t))
                o = e.reset()
            obs[i], rew[i], term[i], trunc[i] = o, r, te, tr
        conn.send((obs, rew, term, trunc, fin, infos))
    conn.close()
