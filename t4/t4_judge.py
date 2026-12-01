#!/usr/bin/env python3
import argparse
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def st(s):
    return s.sec + s.nanosec * 1e-9


class Judge(Node):
    def __init__(self, a):
        super().__init__("t4_judge_sim", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.a = a
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=50)
        self.create_subscription(Odometry, "/odom/ground_truth", self.on_gt, be)
        self.create_subscription(Odometry, "/odom", self.on_odom, be)
        self.create_subscription(TFMessage, "/tf", self.on_tf, QoSProfile(depth=100))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.ready = False
        self.create_subscription(Bool, "/go1_ready", self.on_ready, latched)
        self.gt, self.od, self.tf = [], [], []
        self.bad_odom = 0
        self.frames_bad = set()
        self.phase = "wait"
        self.marks = {}

    def on_ready(self, m):
        self.ready = self.ready or bool(m.data)

    def on_gt(self, m):
        p = m.pose.pose
        self.gt.append((st(m.header.stamp), p.position.x, p.position.y, p.position.z, yaw_q(p.orientation)))

    def on_odom(self, m):
        p = m.pose.pose
        q = p.orientation
        vals = [p.position.x, p.position.y, p.position.z, q.x, q.y, q.z, q.w]
        n = math.sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2)
        if not all(math.isfinite(v) for v in vals) or abs(n - 1) > 1e-3:
            self.bad_odom += 1
            return
        if m.header.frame_id != "odom" or m.child_frame_id != "trunk":
            self.frames_bad.add((m.header.frame_id, m.child_frame_id))
        self.od.append((st(m.header.stamp), p.position.x, p.position.y, p.position.z, yaw_q(q),
                        self.now()))

    def on_tf(self, m):
        for t in m.transforms:
            if t.header.frame_id == "odom" and t.child_frame_id == "trunk":
                tr = t.transform
                self.tf.append((st(t.header.stamp), tr.translation.x, tr.translation.y, yaw_q(tr.rotation)))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, sec, v=0.0, w=None, hold_yaw=None):
        end = self.now() + sec
        while rclpy.ok() and self.now() < end:
            tw = Twist()
            tw.linear.x = v
            if hold_yaw is not None and self.gt:
                tw.angular.z = max(-0.3, min(0.3, 1.5 * wrap(hold_yaw - self.gt[-1][4])))
            elif w is not None:
                tw.angular.z = w
            self.cmd.publish(tw)
            rclpy.spin_once(self, timeout_sec=0.02)

    def turn90(self):
        y0 = self.gt[-1][4]
        target = wrap(y0 + math.pi / 2)
        end = self.now() + 12.0
        while rclpy.ok() and self.now() < end:
            err = wrap(target - self.gt[-1][4])
            if abs(err) < math.radians(1.0):
                break
            tw = Twist()
            tw.angular.z = 0.3 if err > 0 else -0.3
            if abs(err) < 0.1:
                tw.angular.z *= max(0.3, abs(err) / 0.1)
            self.cmd.publish(tw)
            rclpy.spin_once(self, timeout_sec=0.02)
        return target

    def run(self):
        print("Ожидание /clock, /odom/ground_truth и /go1_ready ...", flush=True)
        t_wait = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.now() > 0 and self.gt:
                t_wait = t_wait or self.now()
                if self.ready or self.now() - t_wait > 20:
                    break
        print(f"Старт (go1_ready={self.ready}), sim t={self.now():.1f}", flush=True)
        self.marks["start"] = self.now()
        self.spin_for(self.a.still)
        self.marks["move"] = self.now()
        yaw = self.gt[-1][4]
        for k in range(4):
            print(f"  участок {k + 1}: прямо {self.a.side} м", flush=True)
            self.spin_for(self.a.side / 0.2, v=0.2, hold_yaw=yaw)
            print(f"  поворот {k + 1}", flush=True)
            yaw = self.turn90()
        self.marks["stop"] = self.now()
        self.spin_for(3.0)
        self.marks["still"] = self.now()
        self.spin_for(self.a.final)
        self.marks["end"] = self.now()
        self.report()

    def report(self):
        od = np.array([o[:5] for o in self.od]) if self.od else np.zeros((0, 5))
        tfa = np.array(self.tf) if self.tf else np.zeros((0, 4))
        gt = np.array(self.gt)
        t0, t1 = self.marks["start"], self.marks["end"]
        print("\nT4: результаты")
        pts = {}

        def rate(ts):
            ts = ts[(ts >= t0) & (ts <= t1)]
            if len(ts) < 3:
                return 0.0, 1e9, 0.0
            worst = min(((ts >= a) & (ts < a + 5.0)).sum() / 5.0 for a in np.arange(t0, t1 - 5.0, 1.0))
            return (len(ts) - 1) / (ts[-1] - ts[0]), float(np.diff(ts).max()), worst

        ro, go, wo = rate(od[:, 0])
        rt, gtf, wt = rate(tfa[:, 0])
        print(f"1. /odom: {ro:.1f} Гц (худшее окно 5 с: {wo:.1f}), макс. интервал {go * 1e3:.0f} мс")
        print(f"   TF odom->trunk: {rt:.1f} Гц (худшее окно 5 с: {wt:.1f}), макс. интервал {gtf * 1e3:.0f} мс")
        print(f"   некорректных /odom (NaN/Inf/кватернион): {self.bad_odom}; неверные кадры: {self.frames_bad or 'нет'}")
        cons, miss = 0.0, 0
        tf_by_t = {round(r[0], 6): r for r in tfa}
        for r in od:
            m = tf_by_t.get(round(r[0], 6))
            if m is None:
                miss += 1
                continue
            cons = max(cons, math.hypot(r[1] - m[1], r[2] - m[2]), abs(wrap(r[4] - m[3])))
        print(f"   согласованность /odom и TF: без пары по метке {miss} из {len(od)}, макс. расхождение {cons:.2e}")
        ok1 = wo >= 20 and wt >= 20 and self.bad_odom == 0 and not self.frames_bad and miss <= 0.05 * len(od) and cons < 1e-3
        pts["Публикация /odom и TF >= 20 Гц"] = (3 if ok1 else 0, 3)

        def interp(ts):
            x = np.interp(ts, od[:, 0], od[:, 1])
            y = np.interp(ts, od[:, 0], od[:, 2])
            yw = np.interp(ts, od[:, 0], np.unwrap(od[:, 4]))
            return np.stack([x, y], 1), yw

        g = gt[(gt[:, 0] >= max(t0, od[0, 0])) & (gt[:, 0] <= min(t1, od[-1, 0]))]
        e, ey = interp(g[:, 0])
        dyaw = g[0, 4] - ey[0]
        c, s = math.cos(dyaw), math.sin(dyaw)
        ea = (e - e[0]) @ np.array([[c, s], [-s, c]]) + g[0, 1:3]
        mv = (g[:, 0] >= self.marks["move"]) & (g[:, 0] <= self.marks["still"])
        gm, em = g[mv], ea[mv]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gm[:, 1:3], axis=0), axis=1))])
        errs, i = [], 0
        while True:
            j = int(np.searchsorted(L, L[i] + 1.0))
            if j >= len(L):
                break
            errs.append(np.linalg.norm((em[j] - em[i]) - (gm[j, 1:3] - gm[i, 1:3])) / (L[j] - L[i]))
            i = j
        rpe = 100 * float(np.mean(errs)) if errs else float("nan")
        print(f"2. Путь {L[-1]:.2f} м, участков {len(errs)}; RPE средняя {rpe:.2f}%, макс. "
              f"{100 * max(errs) if errs else float('nan'):.2f}%")
        print(f"   ошибка конечной позиции: {np.linalg.norm(ea[-1] - g[-1, 1:3]):.3f} м")
        pts["RPE <= 50%"] = (5 if rpe <= 50 else 0, 5)
        pts["RPE <= 20%"] = (6 if rpe <= 20 else 0, 6)

        a_t, b_t = self.marks["end"] - 10.0, self.marks["end"]
        ia, ib = np.searchsorted(od[:, 0], a_t), min(len(od) - 1, np.searchsorted(od[:, 0], b_t))
        dp = math.dist(od[ia, 1:4], od[ib, 1:4])
        dy = math.degrees(abs(wrap(od[ib, 4] - od[ia, 4])))
        print(f"3. Дрейф за 10 с покоя: {dp:.4f} м, {dy:.3f}°")
        pts["Дрейф <= 0,10 м и 5°"] = (6 if dp <= 0.10 and dy <= 5 else 0, 6)

        tot = sum(v[0] for v in pts.values())
        print("\nБаллы:")
        for k, (v, m) in pts.items():
            print(f"   {k}: {v}/{m}")
        print(f"   Итого: {tot}/20")
        stop = Twist()
        for _ in range(5):
            self.cmd.publish(stop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=float, default=2.0, help="длина стороны квадрата, м")
    ap.add_argument("--still", type=float, default=5.0, help="начальная неподвижность, с")
    ap.add_argument("--final", type=float, default=12.0, help="заключительный покой, с (оценка по последним 10)")
    a = ap.parse_args()
    rclpy.init()
    j = Judge(a)
    try:
        j.run()
    except KeyboardInterrupt:
        j.report()
    finally:
        j.cmd.publish(Twist())
        j.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
