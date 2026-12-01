#!/usr/bin/env python3
import math
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odom_core import OdomCore, quat_to_rot, rz, yaw_of, wrap  # noqa: E402


def stamp_sec(st):
    return st.sec + st.nanosec * 1e-9


class T5Odom(Node):
    def __init__(self):
        super().__init__("t5_odometry", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "trunk")
        self.declare_parameter("lidar_xyz", [0.22, 0.0, 0.11])
        self.declare_parameter("max_range", 19.0)
        self.declare_parameter("tf_future_sec", 0.1)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.map_frame, self.odom_frame, self.base_frame = g("map_frame"), g("odom_frame"), g("base_frame")
        self.tf_future = int(g("tf_future_sec") * 1e9)
        self.core = OdomCore(lidar_xyz=tuple(g("lidar_xyz")), max_range=g("max_range"))
        self.map_odom = (0.0, 0.0, 0.0)

        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initialpose, 10)
        self.pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        self.map_odom_sent = None
        self.create_timer(1.0 / g("rate_hz"), self.tick)
        self.create_timer(5.0, self.report)
        self.n_pub = 0
        self.last_stamp = None

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, m):
        t = stamp_sec(m.header.stamp) or self.now_sec()
        q = (m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w)
        if m.orientation_covariance[0] < 0:
            q = (0.0, 0.0, 0.0, 0.0)
        self.core.on_imu(q, m.angular_velocity.z, t)

    def on_scan(self, m):
        t = stamp_sec(m.header.stamp) or self.now_sec()
        try:
            self.core.on_scan(m.ranges, m.angle_min, m.angle_increment, t)
        except Exception as e:
            self.get_logger().warn(f"скан пропущен: {e}")

    def on_cmd(self, m):
        self.core.on_cmd(m.linear.x, m.linear.y, self.now_sec())

    def on_initialpose(self, m):
        if m.header.frame_id and m.header.frame_id != self.map_frame:
            self.get_logger().warn(f"/initialpose во фрейме {m.header.frame_id}, ожидался {self.map_frame}")
        p, o = m.pose.pose.position, m.pose.pose.orientation
        vals = [p.x, p.y, o.x, o.y, o.z, o.w]
        if not all(math.isfinite(v) for v in vals) or (o.x ** 2 + o.y ** 2 + o.z ** 2 + o.w ** 2) < 0.5:
            self.get_logger().warn("некорректная /initialpose пропущена")
            return
        yaw_map = yaw_of(quat_to_rot(o.x, o.y, o.z, o.w))
        xo, yo = self.core.x
        yi = self.core.imu_yaw()
        yaw_o = yi if yi is not None else self.core.yaw
        dyaw = wrap(yaw_map - yaw_o)
        c, s = math.cos(dyaw), math.sin(dyaw)
        tx = p.x - (c * xo - s * yo)
        ty = p.y - (s * xo + c * yo)
        self.map_odom = (tx, ty, dyaw)
        self.get_logger().info(f"начальная поза: map x={p.x:.3f} y={p.y:.3f} yaw={math.degrees(yaw_map):.1f}°")

    def tick(self):
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.last_stamp is not None and now.nanoseconds <= self.last_stamp:
            if self.last_stamp - now.nanoseconds > 500_000_000:
                self.get_logger().warn("время симуляции пошло назад, публикация TF продолжается с нового времени")
                self.last_stamp = None
            else:
                return
        p, q, vb, wz = self.core.pose_at(now.nanoseconds * 1e-9)
        vals = list(p) + list(q) + list(vb) + [wz] + list(self.map_odom)
        if not all(math.isfinite(v) for v in vals) or abs(np.linalg.norm(q) - 1.0) > 1e-3:
            self.get_logger().error("некорректная поза, сообщение не публикуется")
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

        t_tf = now.nanoseconds + self.tf_future
        p_tf, q_tf, _, _ = self.core.pose_at(t_tf * 1e-9)
        t_ot = TransformStamped()
        t_ot.header.stamp = Time(nanoseconds=t_tf, clock_type=now.clock_type).to_msg()
        t_ot.header.frame_id = self.odom_frame
        t_ot.child_frame_id = self.base_frame
        t_ot.transform.translation.x, t_ot.transform.translation.y, t_ot.transform.translation.z = map(float, p_tf)
        (t_ot.transform.rotation.x, t_ot.transform.rotation.y,
         t_ot.transform.rotation.z, t_ot.transform.rotation.w) = map(float, q_tf)

        if self.map_odom_sent != self.map_odom:
            tx, ty, dyaw = self.map_odom
            t_mo = TransformStamped()
            t_mo.header.stamp = st
            t_mo.header.frame_id = self.map_frame
            t_mo.child_frame_id = self.odom_frame
            t_mo.transform.translation.x, t_mo.transform.translation.y = float(tx), float(ty)
            t_mo.transform.rotation.z, t_mo.transform.rotation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
            self.tf_static.sendTransform(t_mo)
            self.map_odom_sent = self.map_odom
        self.tf.sendTransform(t_ot)
        self.n_pub += 1

    def report(self):
        c = self.core
        mx, my, myaw = self.map_odom
        self.get_logger().info(
            f"pub={self.n_pub} scan={c.stats['scans']} icp_ok={c.stats['icp_ok']} icp_bad={c.stats['icp_bad']} "
            f"odom x={c.x[0]:.2f} y={c.x[1]:.2f} yaw={math.degrees(c.yaw):.1f} "
            f"map->odom {mx:.2f} {my:.2f} {math.degrees(myaw):.1f}")


def main():
    rclpy.init()
    node = T5Odom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
