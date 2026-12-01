#!/usr/bin/env python3
"""T3: узел RL-политики. /cmd_vel + /lowstate -> /lowcmd_bare (дальше Safety Block -> /lowcmd)."""
import math
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from unitree_go.msg import LowCmd, LowState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from obs_utils import (ACTION_CLIP, ACTION_SCALE, DEFAULT_Q, GAIT_FREQ, POLICY_DT, Q_HI, Q_LO,  # noqa: E402
                       build_obs, gravity_body, quat_yaw, wrap_pi)
from policy_numpy import NumpyPolicy  # noqa: E402

KP, KD = 25.0, 0.5    


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.declare_parameter("policy_path", os.path.join(HERE, "policy.npz"))
        self.declare_parameter("ramp_time", 1.0)
        self.declare_parameter("yaw_hold", True)
        self.policy = NumpyPolicy(self.get_parameter("policy_path").value)
        self.ramp_time = float(self.get_parameter("ramp_time").value)
        self.yaw_hold = bool(self.get_parameter("yaw_hold").value)
        self.state = None
        self.cmd = np.zeros(3)
        self.mode = "wait"
        self.idle = True        
        self.phase = 0.0
        self.last_action = np.zeros(12)
        self.n = 0
        be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(LowState, "/lowstate", self.on_state, be)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.pub = self.create_publisher(LowCmd, "/lowcmd_bare", 10)
        self.create_timer(POLICY_DT, self.tick)
        self.create_timer(5.0, self.report)

    def on_state(self, m):
        self.state = (np.array([m.motor_state[i].q for i in range(12)]),
                      np.array([m.motor_state[i].dq for i in range(12)]),
                      np.array(m.imu_state.gyroscope, dtype=float),
                      np.array(m.imu_state.quaternion, dtype=float))   # (w, x, y, z)

    def on_cmd(self, m):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z], dtype=float)

    def publish(self, q_des):
        out = LowCmd()
        for i in range(12):
            c = out.motor_cmd[i]
            c.mode = 0x0A
            c.q = float(q_des[i])
            c.dq = 0.0
            c.tau = 0.0
            c.kp = KP
            c.kd = KD
        self.pub.publish(out)

    def tick(self):
        if self.state is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now == 0.0:
            return
        q, dq, gyro, quat = self.state
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(quat))):
            return
        if self.mode == "wait":
            self.t0, self.q0 = now, q.copy()
            self.yaw_ref = quat_yaw(quat)
            self.mode = "ramp"
            self.get_logger().info("политика: плавный выход в нейтральную позу")
        if self.mode == "ramp":
            u = min(1.0, (now - self.t0) / self.ramp_time)
            s = u * u * (3.0 - 2.0 * u)
            self.publish(self.q0 + (DEFAULT_Q - self.q0) * s)
            if u >= 1.0:
                self.mode = "run"
                self.get_logger().info("политика: запуск ходьбы")
            return
        if self.idle:
            if np.max(np.abs(self.cmd)) < 0.05:
                self.publish(DEFAULT_Q)       # без команды политика не включается: нет дрейфа и подёргиваний
                return
            self.idle = False
            self.get_logger().info("политика: пришла команда, включаю ходьбу")
        vx = float(np.clip(self.cmd[0], 0.0, 0.6))
        vy = float(np.clip(self.cmd[1], -0.2, 0.2))
        yaw = quat_yaw(quat)
        if self.yaw_hold and abs(self.cmd[2]) < 0.05:
            wz = float(np.clip(-1.0 * wrap_pi(yaw - self.yaw_ref), -0.4, 0.4))
        else:
            wz = float(np.clip(self.cmd[2], -0.4, 0.4))
            self.yaw_ref = yaw
        obs = build_obs(gyro, gravity_body(quat), q, dq, [vx, vy, wz], self.last_action, self.phase)
        a = np.clip(self.policy(obs), -ACTION_CLIP, ACTION_CLIP)
        self.publish(np.clip(DEFAULT_Q + ACTION_SCALE * a, Q_LO, Q_HI))
        self.last_action = a
        self.phase = (self.phase + 2.0 * math.pi * GAIT_FREQ * POLICY_DT) % (2.0 * math.pi)
        self.n += 1

    def report(self):
        self.get_logger().info(f"режим={self.mode} шагов политики={self.n} cmd_vel={np.round(self.cmd, 2).tolist()}")


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
