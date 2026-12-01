#!/usr/bin/env python3
import math
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import TransformBroadcaster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odom_core import OdomCore


def stamp_sec(st):
    return st.sec + st.nanosec * 1e-9


class T4Odom(Node):
    def __init__(self):
        super().__init__("t4_odometry", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "trunk")
        self.declare_parameter("lidar_xyz", [0.22, 0.0, 0.11])
        self.declare_parameter("max_range", 10.0)
        g = lambda n: self.get_parameter(n).value
        self.odom_frame, self.base_frame = g("odom_frame"), g("base_frame")
        self.core = OdomCore(lidar_xyz=tuple(g("lidar_xyz")), max_range=g("max_range"))

        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / g("rate_hz"), self.tick)
        self.create_timer(5.0, self.report)
        self.n_pub = 0
        self.n_imu = 0
        self.n_scan = 0
        self.last_stamp = None

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, m):
        self.n_imu += 1
        t = stamp_sec(m.header.stamp) or self.now_sec()
        q = (m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w)
        if m.orientation_covariance[0] < 0:
            q = (0.0, 0.0, 0.0, 0.0)
        self.core.on_imu(q, m.angular_velocity.z, t)

    def on_scan(self, m):
        self.n_scan += 1
        t = stamp_sec(m.header.stamp) or self.now_sec()
        try:
            self.core.on_scan(m.ranges, m.angle_min, m.angle_increment, t)
        except Exception as e:
            self.get_logger().warn(f"скан пропущен: {e}")

    def tick(self):
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.last_stamp is not None and now.nanoseconds <= self.last_stamp:
            return
        p, q, vb, wz = self.core.pose_at(now.nanoseconds * 1e-9)
        vals = list(p) + list(q) + list(vb) + [wz]
        if not all(math.isfinite(v) for v in vals) or abs(np.linalg.norm(q) - 1.0) > 1e-3:
            self.get_logger().error("некорректная поза - сообщение не публикуется")
            return
        self.last_stamp = now.nanoseconds
        st = now.to_msg()

        od = Odometry()
        od.header.stamp = st
        od.header.frame_id = self.odom_frame
        od.child_frame_id = self.base_frame
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, p)
        (od.pose.pose.orientation.x, od.pose.pose.orientation.y,
         od.pose.pose.orientation.z, od.pose.pose.orientation.w) = map(float, q)
        cov = [0.0] * 36
        for i, v in enumerate((1e-3, 1e-3, 1e-2, 1e-3, 1e-3, 1e-3)):
            cov[i * 7] = v
        od.pose.covariance = cov
        od.twist.twist.linear.x, od.twist.twist.linear.y = float(vb[0]), float(vb[1])
        od.twist.twist.angular.z = float(wz)
        od.twist.covariance = cov
        self.pub.publish(od)

        tf = TransformStamped()
        tf.header.stamp = st
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, p)
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = map(float, q)
        self.tf.sendTransform(tf)
        self.n_pub += 1

    def report(self):
        c = self.core
        self.get_logger().info(
            f"pub={self.n_pub} imu={self.n_imu} scan={self.n_scan} icp_ok={c.stats['icp_ok']} "
            f"icp_bad={c.stats['icp_bad']} kf={c.stats['kf']} x={c.x[0]:.3f} y={c.x[1]:.3f} "
            f"yaw={math.degrees(c.yaw):.1f}")


def main():
    rclpy.init()
    node = T4Odom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
