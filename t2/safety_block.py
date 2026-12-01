#!/usr/bin/env python3
"""T2 Safety Block: /lowcmd_bare -> проверка -> /lowcmd (Unitree Go1, MuJoCo Lowlevel)."""
import csv
import itertools
import math
import time
import os
from collections import Counter

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from unitree_go.msg import LowCmd, LowState

try:
    import mujoco
except ImportError: 
    mujoco = None

# Порядок: FR, FL, RR, RL; в каждой ноге hip, thigh, calf
Q_MIN = np.array([-0.863, -0.686, -2.818] * 4)
Q_MAX = np.array([0.863, 4.501, -0.888] * 4)
LIMIT_MARGIN = 1e-3                      
STAND = np.array([0.0, 0.9, -1.8] * 4)   
JOINT_NAMES = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL")
               for j in ("hip", "thigh", "calf")]


class CollisionChecker:
    """Самоколлизии по MuJoCo: глубина проникновения пар из t2_collision_pairs.csv."""

    def __init__(self, model_path, pairs_path, resolution_deg, log):
        self.ok = False
        self.res = math.radians(resolution_deg)
        if mujoco is None or not os.path.exists(model_path):
            log.error(f"MuJoCo или модель недоступны ({model_path}): самоколлизии НЕ проверяются")
            return
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.d = mujoco.MjData(self.m)
        self.qadr = [int(self.m.joint(n).qposadr[0]) for n in JOINT_NAMES]
        self.allowed = self._load_pairs(pairs_path, log)
        self.ok = True

    def _load_pairs(self, path, log):
        if not os.path.exists(path):
          log.warn("CSV с парами не найден: проверяются все пары, кроме контактов с миром")
          return None
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0].keys())
        if "geom1_id" not in cols or "geom2_id" not in cols:
            log.warn(f"Нет столбцов geom1_id/geom2_id (есть {cols}): проверяются все пары")
            return None
        ok_values = None
        if "diagnostic_policy" in cols:
            counts = Counter(r["diagnostic_policy"].strip() for r in rows)
            log.info(f"diagnostic_policy: {dict(counts)}")
            ok_values = {v for v, c in counts.items() if c == 655}
            if not ok_values:
                bad = ("exclu", "filter", "same", "weld", "parent", "mask")
                ok_values = {v for v in counts if not any(k in v.lower() for k in bad)}
        pairs = set()
        for r in rows:
            if ok_values is not None and r["diagnostic_policy"].strip() not in ok_values:
                continue
            a, b = int(r["geom1_id"]), int(r["geom2_id"])
            pairs.add((min(a, b), max(a, b)))
        log.info(f"Пар для проверки: {len(pairs)} (ожидается 655), geom в модели: {self.m.ngeom}")
        if len(pairs) != 655:
            log.warn("Число пар не 655: проверьте разбор CSV в _load_pairs")
        if pairs and max(max(p) for p in pairs) >= self.m.ngeom:
            log.warn("id геометрий из CSV выходят за число geom модели: используйте scene.xml")
        return pairs

    def penetration(self, q):
        """Максимальная глубина проникновения (м) среди проверяемых пар."""
        d, m = self.d, self.m
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        worst = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            depth = -float(c.dist)
            if depth <= worst:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if m.geom_bodyid[g1] == 0 or m.geom_bodyid[g2] == 0:
                continue  
            if self.allowed is not None and (min(g1, g2), max(g1, g2)) not in self.allowed:
                continue
            worst = depth
        return worst

    def segment_ok(self, q0, q1, tol, base_pen):
        """Прямая в пространстве суставов q0 -> q1 с шагом не более res на любой сустав."""
        n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / self.res)))
        limit = max(tol, base_pen)  # если старт уже в контакте, глубже не пускаем
        for k in range(1, n + 1):
            if self.penetration(q0 + (q1 - q0) * k / n) > limit:
                return False
        return True

    def segment_iter(self, q0, q1, limit, res):
        n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / res)))
        for k in range(1, n + 1):
            if self.penetration(q0 + (q1 - q0) * k / n) > limit:
                return False
            if k % CHUNK == 0:
                yield
        return True


CHUNK = 32
TYPE_MASKS = [np.array([j % 3 == k for j in range(12)]) for k in range(3)]
LEG_MASKS = [np.array([j // 3 == k for j in range(12)]) for k in range(4)]


def plan_detour(chk, q0, q1, tol, res, rng, lo, hi):
    base = chk.penetration(q0)

    def seg(a, b, first):
        ok = yield from chk.segment_iter(a, b, max(tol, base) if first else tol, res)
        yield
        return ok

    def path_ok(wps):
        a = q0
        for i, b in enumerate(wps):
            if not (yield from seg(a, b, i == 0)):
                return False
            a = b
        return True

    cands = []
    for masks in (TYPE_MASKS, LEG_MASKS):
        for perm in itertools.permutations(range(len(masks))):
            q, wps = q0.copy(), []
            for g in perm:
                q = q.copy()
                q[masks[g]] = q1[masks[g]]
                wps.append(q)
            cands.append(wps)
    for perm in itertools.permutations(range(3)):
        q, wps = q0.copy(), []
        for g in perm:
            q = q.copy()
            q[TYPE_MASKS[g]] = STAND[TYPE_MASKS[g]]
            wps.append(q)
        cands.append(wps + [q1.copy()])
    for wps in cands:
        if (yield from path_ok(wps)):
            return wps

    trees = [([q0], [-1]), ([q1], [-1])]
    step = 0.25

    def extend(tree, q, from_start):
        nodes, par = tree
        i = int(np.argmin([np.max(np.abs(x - q)) for x in nodes]))
        a = nodes[i]
        d = q - a
        m = float(np.max(np.abs(d)))
        b = q.copy() if m <= step else a + d * (step / m)
        if (yield from seg(a, b, from_start and i == 0)):
            nodes.append(b)
            par.append(i)
            return len(nodes) - 1, m <= step
        return None, False

    def branch(tree, k):
        nodes, par = tree
        out = []
        while k != -1:
            out.append(nodes[k])
            k = par[k]
        return out

    a_is_start = True
    for _ in range(3000):
        A, B = (trees[0], trees[1]) if a_is_start else (trees[1], trees[0])
        ia, _ = yield from extend(A, rng.uniform(lo, hi), a_is_start)
        if ia is not None:
            while True:
                ib, reached = yield from extend(B, A[0][ia], not a_is_start)
                if ib is None or reached:
                    break
            if ib is not None and reached:
                ga, gb = branch(A, ia), branch(B, ib)
                path = ga[::-1] + gb[1:]
                if not np.array_equal(path[0], q0):
                    path = path[::-1]
                pts = path
                for _ in range(40):
                    if len(pts) < 3:
                        break
                    i, j = sorted(rng.choice(len(pts), 2, replace=False))
                    if j - i >= 2 and (yield from seg(pts[i], pts[j], i == 0)):
                        pts = pts[:i + 1] + pts[j:]
                return pts[1:]
        a_is_start = not a_is_start
    return None


class SafetyBlock(Node):
    def __init__(self):
        super().__init__("safety_block",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        here = os.path.dirname(os.path.abspath(__file__))
        self.declare_parameter("model_path", os.path.join(here, "unitree_go1", "scene.xml"))
        self.declare_parameter("pairs_path", os.path.join(here, "unitree_go1", "t2_collision_pairs.csv"))
        self.declare_parameter("rate_hz", 100.0)
        self.declare_parameter("max_step_deg", 3.0)     
        self.declare_parameter("check_res_deg", 0.1)
        self.declare_parameter("pen_tol_m", 0.0008)     
        self.declare_parameter("kp_default", 40.0)
        self.declare_parameter("kd_default", 1.0)
        self.declare_parameter("kp_max", 1000.0)
        self.declare_parameter("kd_max", 100.0)
        self.declare_parameter("plan_budget_ms", 4.0)
        self.declare_parameter("plan_res_deg", 0.3)
        self.declare_parameter("plan_tol_m", 0.0005)
        g = self.get_parameter
        self.plan_budget = g("plan_budget_ms").value * 1e-3
        self.plan_res = math.radians(g("plan_res_deg").value)
        self.fine_res = math.radians(g("check_res_deg").value)
        self.plan_tol = g("plan_tol_m").value
        self.rng = np.random.default_rng(0)
        self.step = math.radians(g("max_step_deg").value)
        self.tol = g("pen_tol_m").value
        self.kp_def, self.kd_def = g("kp_default").value, g("kd_default").value
        self.kp_max, self.kd_max = g("kp_max").value, g("kd_max").value

        self.checker = CollisionChecker(g("model_path").value, g("pairs_path").value,
                                        g("check_res_deg").value, self.get_logger())
        self.q_cur = None   
        self.q_tgt = None   # последняя принятая безопасная цель
        self.kp = np.full(12, self.kp_def)
        self.kd = np.full(12, self.kd_def)
        self.t0 = None      
        self.n_rej = 0
        self.n_acc = 0
        self.plan = None
        self.planner = None
        self.plan_fine = False
        self.n_detour = 0

        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(LowCmd, "/lowcmd_bare", self.on_cmd, be)
        self.create_subscription(LowState, "/lowstate", self.on_state, be)
        self.pub = self.create_publisher(LowCmd, "/lowcmd", 10)
        self.create_timer(1.0 / g("rate_hz").value, self.tick)
        self.create_timer(5.0, self.report)

    def on_state(self, msg):
        if self.q_cur is not None:
            return
        q = np.array([msg.motor_state[i].q for i in range(12)], float)
        if np.all(np.isfinite(q)):
            self._init(q)

    def _init(self, q):
        q = np.clip(q, Q_MIN + LIMIT_MARGIN, Q_MAX - LIMIT_MARGIN)
        self.q_cur, self.q_tgt = q.copy(), q.copy()

    def on_cmd(self, msg):
        parsed = self.parse(msg)
        if parsed is None:
            self.n_rej += 1
            return
        q, kp, kd = parsed
        q = np.clip(q, Q_MIN + LIMIT_MARGIN, Q_MAX - LIMIT_MARGIN)
        if self.q_cur is None:
            return
        if self.checker.ok and self.checker.penetration(q) > self.tol:
            self.n_rej += 1  # цель с самоколлизией: отклоняем, держим прежнюю цель
            return
        if float(np.max(np.abs(q - self.q_tgt))) > 1e-9:
            self.plan, self.planner, self.plan_fine = None, None, False
        self.q_tgt, self.kp, self.kd = q, kp, kd
        self.n_acc += 1

    def parse(self, msg):
        """None, если в любом управляющем поле NaN/Inf: сообщение отклоняется целиком."""
        vals = []
        for mc in msg.motor_cmd:
            vals += [mc.q, mc.dq, mc.tau, mc.kp, mc.kd]
        if not np.all(np.isfinite(np.array(vals, float))):
            return None
        q = np.array([msg.motor_cmd[i].q for i in range(12)], float)
        kp = np.array([msg.motor_cmd[i].kp for i in range(12)], float)
        kd = np.array([msg.motor_cmd[i].kd for i in range(12)], float)
        kp = np.clip(kp, 0.0, self.kp_max)
        kd = np.clip(kd, 0.0, self.kd_max)
        return q, kp, kd

    def tick(self):
        if self.q_cur is None:
            now = self.get_clock().now()
            if now.nanoseconds == 0:
                return  
            if self.t0 is None:
                self.t0 = now
            if (now - self.t0).nanoseconds > 1e9:
                self._init(STAND)  
            else:
                return
        if self.planner is None:
            goal = self.plan[0] if self.plan else self.q_tgt
            moved = self._step_to(goal)
            if self.plan and float(np.max(np.abs(self.q_cur - self.plan[0]))) <= 1e-9:
                self.plan.pop(0)
                if not self.plan:
                    self.plan = None
            if not moved and self.checker.ok:
                self.plan_fine = self.plan_fine or self.plan is not None
                self.plan = None
                self.planner = plan_detour(
                    self.checker, self.q_cur.copy(), self.q_tgt.copy(), self.plan_tol,
                    self.fine_res if self.plan_fine else self.plan_res, self.rng,
                    Q_MIN + LIMIT_MARGIN, Q_MAX - LIMIT_MARGIN)
        if self.planner is not None:
            self._run_planner()
        self.publish()

    def _step_to(self, goal):
        err = goal - self.q_cur
        m = float(np.max(np.abs(err)))
        if m <= 1e-9:
            return True
        if not self.checker.ok:
            self.q_cur = self.q_cur + err * min(1.0, self.step / m)
            return True
        base = self.checker.penetration(self.q_cur)
        scale = min(1.0, self.step / m)
        for _ in range(5):
            q1 = goal.copy() if scale >= 1.0 else self.q_cur + err * scale
            if self.checker.segment_ok(self.q_cur, q1, self.tol, base):
                self.q_cur = q1
                return True
            scale *= 0.5
        return False

    def _run_planner(self):
        deadline = time.perf_counter() + self.plan_budget
        try:
            while time.perf_counter() < deadline:
                next(self.planner)
        except StopIteration as done:
            self.planner = None
            if done.value:
                self.plan = [np.array(w, float) for w in done.value]
                self.n_detour += 1

    def publish(self):
        out = LowCmd()
        for i in range(12):
            mc = out.motor_cmd[i]
            mc.mode = 0x0A
            mc.q = float(self.q_cur[i])
            mc.dq = 0.0
            mc.tau = 0.0
            mc.kp = float(self.kp[i])
            mc.kd = float(self.kd[i])
        self.pub.publish(out)

    def report(self):
        self.get_logger().info(f"accepted={self.n_acc} rejected={self.n_rej} detours={self.n_detour}")


def main():
    rclpy.init()
    node = SafetyBlock()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
