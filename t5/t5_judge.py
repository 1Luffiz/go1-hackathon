#!/usr/bin/env python3
import argparse
import glob
import json
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


WORLD_OVERRIDE = None


def world_marker_ids(width):
    name = "course_w10.world" if width == "1.0" else "course_w20.world"
    if WORLD_OVERRIDE:
        text = open(WORLD_OVERRIDE, encoding="utf-8").read()
        return sorted({int(m) for m in re.findall(r"GoCourse/Aruco(\d+)", text)}), WORLD_OVERRIDE
    paths = glob.glob(f"/home/ros/go1_ws/**/worlds/{name}", recursive=True) + glob.glob(f"/opt/**/worlds/{name}", recursive=True)
    if not paths:
        return None, None
    text = open(paths[0], encoding="utf-8").read()
    ids = sorted({int(m) for m in re.findall(r"GoCourse/Aruco(\d+)", text)})
    return ids, paths[0]


def world_obstacles(path):
    boxes, cyls = [], []
    if not path:
        return boxes, cyls
    for m in ET.parse(path).getroot().iter("model"):
        name = m.get("name", "")
        pose = m.find("pose")
        if pose is None or name == "ground_plane" or name.startswith("aruco"):
            continue
        x, y, _, _, _, yaw = map(float, pose.text.split())
        b = m.find(".//collision//box/size")
        c = m.find(".//collision//cylinder")
        if b is not None:
            sx, sy, _ = map(float, b.text.split())
            boxes.append((x, y, yaw, sx, sy))
        elif c is not None:
            cyls.append((x, y, float(c.findtext("radius"))))
    return boxes, cyls


ROBOT_L, ROBOT_W = 0.645, 0.28


def robot_outline(x, y, th, step=0.02):
    hl, hw = ROBOT_L / 2, ROBOT_W / 2
    pts = []
    for a, b in (((-hl, -hw), (hl, -hw)), ((hl, -hw), (hl, hw)), ((hl, hw), (-hl, hw)), ((-hl, hw), (-hl, -hw))):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
        for t in np.linspace(0, 1, n, endpoint=False):
            pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    p = np.array(pts)
    c, s = math.cos(th), math.sin(th)
    return np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], 1)


def clearance(pts, boxes, cyls):
    best = float("inf")
    for bx, by, byaw, sx, sy in boxes:
        c, s = math.cos(-byaw), math.sin(-byaw)
        dx, dy = pts[:, 0] - bx, pts[:, 1] - by
        lx, ly = np.abs(c * dx - s * dy) - sx / 2, np.abs(s * dx + c * dy) - sy / 2
        out = np.hypot(np.maximum(lx, 0), np.maximum(ly, 0))
        d = np.where((lx < 0) & (ly < 0), np.maximum(lx, ly), out)
        best = min(best, float(d.min()))
    for cx, cy, r in cyls:
        best = min(best, float((np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r).min()))
    return best


class Judge(Node):
    def __init__(self, a):
        super().__init__("t5_judge_sim", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.a = a
        self.client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=10)
        self.create_subscription(Odometry, "/odom/ground_truth", self.on_gt, be)
        self.create_subscription(String, "/aruco/detections", self.on_aruco, 50)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.gt = None
        self.gt0 = None
        self.ids = set()
        self.bad_json = 0
        self.max_ids_msg = 0
        self.min_range = float("inf")
        self.moving = False
        _, wpath = world_marker_ids(a.width)
        self.boxes, self.cyls = world_obstacles(wpath)
        self.min_clear = float("inf")
        self.n_touch = 0
        self.t_clear = 0.0

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_gt(self, m):
        p = m.pose.pose
        self.gt = (p.position.x, p.position.y, yaw_q(p.orientation))
        if self.gt0 is None:
            self.gt0 = self.gt
        if self.moving and (self.boxes or self.cyls) and self.now() - self.t_clear >= 0.05:
            self.t_clear = self.now()
            d = clearance(robot_outline(*self.gt_in_map()), self.boxes, self.cyls)
            self.min_clear = min(self.min_clear, d)
            if d <= 0.0:
                self.n_touch += 1

    def on_aruco(self, m):
        try:
            ids = json.loads(m.data)["ids"]
            self.ids.update(int(i) for i in ids)
            self.max_ids_msg = max(self.max_ids_msg, len(ids))
        except Exception:
            self.bad_json += 1

    def on_scan(self, m):
        if not self.moving:
            return
        for r in m.ranges:
            if math.isfinite(r) and r > m.range_min:
                self.min_range = min(self.min_range, r)

    def gt_in_map(self):
        x0, y0, th0 = self.gt0
        x, y, th = self.gt
        c, s = math.cos(-th0), math.sin(-th0)
        dx, dy = x - x0, y - y0
        lx, ly, lth = c * dx - s * dy, s * dx + c * dy, wrap(th - th0)
        sx, sy, sth = self.a.sx, self.a.sy, self.a.syaw
        cs, ss = math.cos(sth), math.sin(sth)
        return sx + cs * lx - ss * ly, sy + ss * lx + cs * ly, wrap(sth + lth)

    def run(self):
        print("Ожидание /clock, /odom/ground_truth и Action /navigate_to_pose ...", flush=True)
        while rclpy.ok() and (self.now() == 0 or self.gt is None):
            rclpy.spin_once(self, timeout_sec=0.1)
        if not self.client.wait_for_server(timeout_sec=120.0):
            print("Action-сервер /navigate_to_pose не появился за 120 с")
            return
        self.gt0 = self.gt
        ip = PoseWithCovarianceStamped()
        ip.header.frame_id = "map"
        ip.header.stamp = self.get_clock().now().to_msg()
        ip.pose.pose.position.x = self.a.sx
        ip.pose.pose.position.y = self.a.sy
        ip.pose.pose.orientation.z = math.sin(self.a.syaw / 2)
        ip.pose.pose.orientation.w = math.cos(self.a.syaw / 2)
        for _ in range(3):
            self.init_pub.publish(ip)
            end = self.now() + 0.5
            while self.now() < end:
                rclpy.spin_once(self, timeout_sec=0.05)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = self.a.x
        goal.pose.pose.position.y = self.a.y
        goal.pose.pose.orientation.z = math.sin(self.a.yaw / 2)
        goal.pose.pose.orientation.w = math.cos(self.a.yaw / 2)
        t0 = self.now()
        print(f"Цель: map x={self.a.x} y={self.a.y} yaw={math.degrees(self.a.yaw):.0f}°, sim t={t0:.1f}", flush=True)
        fut = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        gh = fut.result()
        if not gh.accepted:
            print("Цель отклонена Nav2")
            return
        self.moving = True
        res = gh.get_result_async()
        last = 0.0
        while rclpy.ok() and not res.done():
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.now() - last > 10:
                last = self.now()
                x, y, th = self.gt_in_map()
                print(f"  t={self.now() - t0:5.0f} с  факт x={x:6.2f} y={y:6.2f} yaw={math.degrees(th):6.1f}°  "
                      f"меток {len(self.ids)}", flush=True)
            if self.now() - t0 > self.a.timeout:
                print("Тайм-аут, отмена цели")
                gh.cancel_goal_async()
                break
        status = res.result().status if res.done() else None
        self.moving = False
        end = self.now() + 2.0
        while self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.report(status, self.now() - t0)

    def report(self, status, dur):
        x, y, th = self.gt_in_map()
        dpos = math.hypot(x - self.a.x, y - self.a.y)
        dyaw = abs(math.degrees(wrap(th - self.a.yaw)))
        reached = dpos <= 0.5 and dyaw <= 30.0
        names = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
        print("\nT5: результаты")
        print(f"1. Статус Nav2: {names.get(status, status)}, время {dur:.0f} с sim")
        print(f"   Фактическая поза: x={x:.3f} y={y:.3f} yaw={math.degrees(th):.1f}°")
        print(f"   Ошибка: {dpos:.3f} м, {dyaw:.1f}°  ->  {'цель достигнута' if reached else 'цель НЕ достигнута'}")
        expected, path = world_marker_ids(self.a.width)
        print(f"2. ArUco: опубликовано уникальных {len(self.ids)}: {sorted(self.ids)}")
        print(f"   битых JSON {self.bad_json}, макс. меток в одном сообщении {self.max_ids_msg}")
        pct = None
        if expected:
            good = self.ids & set(expected)
            wrong = self.ids - set(expected)
            pct = 100.0 * len(good) / len(expected)
            print(f"   на трассе {len(expected)} меток, найдено {len(good)} ({pct:.0f}%), чужих ID {sorted(wrong)}")
        else:
            print("   файл мира не найден, процент не посчитан")
        print(f"3. Минимальная дистанция по лидару за проход: {self.min_range:.3f} м")
        if self.boxes or self.cyls:
            print(f"4. Габарит {ROBOT_L}x{ROBOT_W} м по истинной позе: мин. зазор до стен и колонн "
                  f"{100 * self.min_clear:.1f} см, моментов с касанием {self.n_touch}")
        pts = {"Цель (<=0,5 м, <=30°)": (15 if reached else 0, 15)}
        if pct is not None:
            pts["ArUco >= 50%"] = (5 if pct >= 50 else 0, 5)
            pts["ArUco >= 80%"] = (7 if pct >= 80 else 0, 7)
        if self.boxes or self.cyls:
            pts["Без касаний (оценка по габариту, только при достижении цели)"] = (8 if reached and self.n_touch == 0 else 0, 8)
        print("\nБаллы (касания оценены по габариту; точную проверку делает Judge):")
        for k, (v, m) in pts.items():
            print(f"   {k}: {v}/{m}")
        print(f"   Итого: {sum(v for v, _ in pts.values())}/{sum(m for _, m in pts.values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=22.7)
    ap.add_argument("--y", type=float, default=None, help="по умолчанию 0.0 для 1.0 и 0.35 для 2.0")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--width", default="1.0", choices=["1.0", "2.0"])
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--world", default=None, help="файл мира для подсчёта меток и зазоров")
    ap.add_argument("--sx", type=float, default=0.0, help="поза спавна в map (если симулятор запущен со start_x)")
    ap.add_argument("--sy", type=float, default=0.0)
    ap.add_argument("--syaw", type=float, default=0.0, help="рад")
    a = ap.parse_args()
    global WORLD_OVERRIDE
    WORLD_OVERRIDE = a.world
    if a.y is None:
        a.y = 0.35 if a.width == "2.0" else 0.0
    rclpy.init()
    j = Judge(a)
    try:
        j.run()
    except KeyboardInterrupt:
        print("Остановлено, текущий результат:")
        j.report(None, j.now())
    finally:
        j.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
