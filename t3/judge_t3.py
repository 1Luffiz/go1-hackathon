#!/usr/bin/env python3
"""Локальный Judge для T3 (внутри контейнера Participant). Использует ОТЛАДОЧНЫЙ /odom/ground_truth.
Публикует /cmd_vel, прогрев 1,5 с, затем до 90 с sim-времени; успех: 3 м вперёд без падения.
Падение: высота < 0,16 м, крен/тангаж > 50 градусов непрерывно более 0,5 с.
Печатает строку RESULT {...}."""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy


def euler(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class Judge(Node):
    def __init__(self, speed):
        super().__init__("judge_t3", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.speed = speed
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom/ground_truth", self.on_odom,
                                 QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=50))
        self.create_timer(0.05, self.tick)
        self.seen = False
        self.t_start = None
        self.x0 = None
        self.best = 0.0
        self.t_reach = None
        self.bad_since = None
        self.fell = False
        self.done = False
        self.last = None

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        if self.done or not self.seen or self.now() == 0.0:
            return
        if self.t_start is None:
            self.t_start = self.now()
        m = Twist()
        m.linear.x = self.speed
        self.pub.publish(m)

    def on_odom(self, m):
        self.seen = True
        if self.t_start is None or self.done:
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p, o = m.pose.pose.position, m.pose.pose.orientation
        roll, pitch, yaw = euler(o.x, o.y, o.z, o.w)
        el = t - self.t_start
        if el >= 1.5 and self.x0 is None:
            self.x0, self.y0, self.yaw0 = p.x, p.y, yaw
        if self.x0 is None:
            return
        fwd = (p.x - self.x0) * math.cos(self.yaw0) + (p.y - self.y0) * math.sin(self.yaw0)
        self.last = (fwd, p.z, math.degrees(roll), math.degrees(pitch), math.degrees(yaw - self.yaw0))
        if fwd > self.best:
            self.best = fwd
        if self.t_reach is None and fwd >= 3.0:
            self.t_reach = el - 1.5
        if p.z < 0.16 or abs(roll) > math.radians(50) or abs(pitch) > math.radians(50):
            if self.bad_since is None:
                self.bad_since = t
            elif t - self.bad_since > 0.5:
                self.fell = True
        else:
            self.bad_since = None
        if self.fell or el >= 1.5 + 90.0:
            self.finish()

    def finish(self):
        self.done = True
        res = dict(success=bool(self.best >= 3.0 and not self.fell), max_forward=round(self.best, 3),
                   t_reach=None if self.t_reach is None else round(self.t_reach, 1), fell=self.fell,
                   final=None if self.last is None else [round(v, 2) for v in self.last], speed=self.speed)
        print("RESULT " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--wall-timeout", type=float, default=400.0)
    a = ap.parse_args()
    rclpy.init()
    j = Judge(a.speed)
    t0 = time.time()
    while rclpy.ok() and not j.done and time.time() - t0 < a.wall_timeout:
        rclpy.spin_once(j, timeout_sec=0.1)
    if not j.done:
        j.finish()
        print("RESULT-TIMEOUT", flush=True)
    j.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
