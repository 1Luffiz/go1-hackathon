#!/usr/bin/env python3
import json
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

DEFAULT_TOPICS = [
    "/camera/image_raw",
    "/camera_left/image_raw",
    "/camera_right/image_raw",
]


class ArucoDetector:
    def __init__(self, min_side_px=10.0):
        aruco = cv2.aruco
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        if hasattr(aruco, "DetectorParameters"):
            params = aruco.DetectorParameters()
        else:
            params = aruco.DetectorParameters_create()
        params.cornerRefinementMethod = getattr(aruco, "CORNER_REFINE_SUBPIX", 1)
        self.params = params
        self.detector = aruco.ArucoDetector(self.dictionary, params) if hasattr(aruco, "ArucoDetector") else None
        self.min_side = min_side_px

    def detect(self, gray):
        if self.detector is not None:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        out = set()
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2)
            side = min(np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4))
            if side >= self.min_side and 0 <= int(i) < 50:
                out.add(int(i))
        return out


def to_gray(msg):
    h, w, step = msg.height, msg.width, msg.step
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if enc == "rgb8" else cv2.COLOR_BGR2GRAY)
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY if enc == "rgba8" else cv2.COLOR_BGRA2GRAY)
    if enc in ("mono8", "8uc1"):
        return buf.reshape(h, step)[:, :w].copy()
    return None


class ArucoNode(Node):
    def __init__(self):
        super().__init__("t5_aruco", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.declare_parameter("image_topics", DEFAULT_TOPICS)
        self.declare_parameter("window_sec", 0.4)
        self.declare_parameter("confirm_frames", 2)
        self.declare_parameter("min_side_px", 10.0)
        self.declare_parameter("resubscribe_sec", 15.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.window = g("window_sec")
        self.confirm = int(g("confirm_frames"))
        self.det = ArucoDetector(g("min_side_px"))
        self.pub = self.create_publisher(String, "/aruco/detections", 10)
        self.seen = {}
        self.hits = {}
        self.all_ids = set()
        self.n_frames = 0
        self.resub = float(g("resubscribe_sec"))
        self.cam_subs = {}
        self.cam_rel = {}
        self.last_rx = {}
        self.n_resub = 0
        self.any_rx = time.monotonic()
        for topic in g("image_topics"):
            self.subscribe(topic)
        self.create_timer(5.0, self.report)
        self.create_timer(3.0, self.watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"камеры: {list(g('image_topics'))}")

    def publishers_reliable(self, topic):
        try:
            infos = self.get_publishers_info_by_topic(topic)
        except Exception:
            return False
        return bool(infos) and all(i.qos_profile.reliability == ReliabilityPolicy.RELIABLE for i in infos)

    def subscribe(self, topic):
        old = self.cam_subs.pop(topic, None)
        if old is not None:
            self.destroy_subscription(old)
        rel = self.publishers_reliable(topic)
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE) \
            if rel else qos_profile_sensor_data
        self.cam_subs[topic] = self.create_subscription(
            Image, topic, lambda m, t=topic: self.on_image(m, t), qos)
        self.cam_rel[topic] = rel
        self.last_rx[topic] = time.monotonic()

    def watchdog(self):
        now = time.monotonic()
        live = [t for t in self.cam_subs if self.count_publishers(t) > 0]
        if live and now - self.any_rx > 2 * self.resub and self.n_resub >= len(live):
            self.get_logger().warn("кадры не приходят и после переподписки, перезапуск узла")
            os._exit(3)
        for topic in live:
            if self.publishers_reliable(topic) and not self.cam_rel.get(topic):
                self.get_logger().info(f"{topic}: публикатор reliable, подписка с подтверждением доставки")
                self.subscribe(topic)
                continue
            if now - self.last_rx[topic] > self.resub:
                self.n_resub += 1
                self.get_logger().warn(f"нет кадров с {topic} {now - self.last_rx[topic]:.0f} с, переподписка")
                self.subscribe(topic)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_image(self, msg, topic):
        self.last_rx[topic] = self.any_rx = time.monotonic()
        gray = to_gray(msg)
        if gray is None:
            return
        self.n_frames += 1
        t = self.now()
        for i in self.det.detect(gray):
            hist = [x for x in self.hits.get(i, []) if t - x <= self.window] + [t]
            self.hits[i] = hist
            if len(hist) >= self.confirm:
                self.seen[i] = t
        current = sorted(i for i, ts in self.seen.items() if t - ts <= self.window)
        self.all_ids.update(current)
        self.pub.publish(String(data=json.dumps({"ids": current})))

    def report(self):
        self.get_logger().info(f"кадров={self.n_frames} всего меток={len(self.all_ids)} {sorted(self.all_ids)} переподписок={self.n_resub}")


def main():
    rclpy.init()
    node = ArucoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
