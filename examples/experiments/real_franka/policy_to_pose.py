#!/usr/bin/env python3
"""
policy_to_pose.py -- 策略速度 → 位姿 积分节点（ROS2 + HTTP）
================================================================

作用
----
把策略输出的"速度"动作（6 维 [vx, vy, vz, rx, ry, rz]），在 100Hz 下积分成"位置"，
发布到 /cartesian_impedance_controller/reference_pose，从而控制机械臂。

为什么需要它
------------
demo 采集时，机械臂由 mouse_to_pose.py 控制：
    SpaceMouse 速度 → 100Hz 积分  position += v * 0.001 → 发布 Pose

策略在训练时学到的正是这个"速度"语义（demo 里记录的动作就是 SpaceMouse 的速度读数）。
所以 eval / 在线训练也必须用同样的"速度 → 位置积分"路径，否则动作语义不一致，
会导致机械臂动得太快 / 太慢 / 乱动（这正是之前 action_scale 怎么调都不对的原因）。

与 mouse_to_pose.py 的唯一区别：速度来源不同
    - mouse_to_pose.py：订阅 SpaceMouse 话题
    - 本节点：通过 HTTP 接收策略（或人类干预后）的速度

启动（需要 ROS2 环境，和 mouse_to_pose.py 用同一个终端方式）：
    source /opt/ros/humble/setup.bash
    source ~/franka_ros2_ws/install/setup.bash
    python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/policy_to_pose.py \
        --server_url=http://127.0.0.2:5000/ --port=5001

启动复位（默认开启，处理"别人刚用完机械臂、停在任意位置"的情况）：
    启动时先把机械臂直接插值移动到 reset_pose（100Hz 直接发布，不经过 /pose 的 5cm 钳制），
    再开始接受速度指令。
        --reset_on_start=False             关闭启动复位
        --reset_pose "x,y,z,qx,qy,qz,qw"   指定其他物体的 reset pose（默认 tomato 的）
        --reset_duration=2.0               插值时长（秒）

HTTP 接口（由 FrankaEnv.step/reset 自动调用，一般无需手动发）：
    POST /velocity  {"action": [vx,vy,vz,rx,ry,rz]}  设置速度，开始 100Hz 积分发布
    POST /set_pose  {"pose": [x,y,z,qx,qy,qz,qw]}    同步积分起点（复位后调用），并停止发布
    POST /reset     {"pose": [x,y,z,qx,qy,qz,qw], "duration": 2.0}  复位到给定位姿（阻塞）
    POST /stop      {}                               停止发布
    GET  /get_pose  {}                               查询当前积分位姿（调试用）

注意：
    - 只积分平移 3 维，旋转 3 维忽略 —— 和 mouse_to_pose.py 完全一致。
    - 启动复位（--reset_on_start）会先把机械臂移到 reset_pose；若机械臂正夹着物体，
      建议传 --reset_on_start=False 避免拖动。
    - 每条轨迹之间的复位、以及跑完最后一条的复位，现在也由 robot_client.py 的 env.reset()
      调本节点的 /reset 完成（100Hz 直接发布），因此和启动复位到达同一位置。
"""

import threading
import time

import numpy as np
import requests

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Pose

from flask import Flask, request, jsonify
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "server_url", "http://127.0.0.2:5000/",
    "franka_server_ros2.py 的地址，用于启动时读取当前位姿作为积分起点",
)
flags.DEFINE_integer("port", 5001, "本节点 HTTP 服务端口")
flags.DEFINE_float("step", 0.002, "速度积分步长（与 mouse_to_pose.py 保持一致）")
flags.DEFINE_float("rate", 100.0, "积分/发布频率 Hz（与 spacemouse_publisher 保持一致）")
flags.DEFINE_bool(
    "reset_on_start", True,
    "启动时把机械臂插值复位到 reset_pose（处理别人刚用完、机械臂停在任意位置的情况）",
)
flags.DEFINE_list(
    "reset_pose", ["0.44", "-0.02", "0.52", "1.0", "0.0", "0.0", "0.0"],
    "启动复位目标位姿 [x,y,z,qx,qy,qz,qw]（默认 tomato 的 reset pose）",
)
flags.DEFINE_float("reset_duration", 2.0, "启动复位插值时长（秒）")


class PolicyToPose(Node):
    """接收速度，积分成位置，发布到控制器参考位姿话题。"""

    def __init__(self):
        super().__init__("policy_to_pose")
        self._lock = threading.Lock()

        # 发布到阻抗控制器的参考位姿话题（与 mouse_to_pose.py / franka_server_ros2.py 一致）
        self.pose_pub = self.create_publisher(
            Pose, "/cartesian_impedance_controller/reference_pose", 10
        )

        # 当前积分位姿 [x,y,z,qx,qy,qz,qw]，启动时从真实机械臂同步
        self.position = self._read_current_pose()
        # 速度（只积分平移 3 维；旋转忽略，和 mouse_to_pose.py 一致）
        self.velocity = np.zeros(3, dtype=np.float64)
        # True 时 100Hz 定时器会积分并发布；False 时静默（复位期间不抢控制权）
        self.active = False

        self._timer = self.create_timer(1.0 / FLAGS.rate, self._timer_cb)
        self.get_logger().info(
            f"policy_to_pose 已启动，初始位姿={np.round(self.position, 4)}"
        )

    # ------------------------------------------------------------------
    def _read_current_pose(self):
        """从 franka_server_ros2.py 读当前位姿，作为积分起点。"""
        # 自动补结尾斜杠，避免 server_url 没带 / 时拼出 "5000getstate" 这种错误 URL
        url = FLAGS.server_url if FLAGS.server_url.endswith("/") else FLAGS.server_url + "/"
        try:
            resp = requests.post(url + "getstate", timeout=3).json()
            pose = np.array(resp["pose"], dtype=np.float64)
            print(f"[policy_to_pose] 已同步当前位姿: {np.round(pose, 4)}")
            return pose
        except Exception as e:
            # 回退到与 mouse_to_pose.py 相同的默认位姿
            fallback = np.array([0.44, -0.02, 0.52, 1.0, 0.0, 0.0, 0.0])
            print(f"[policy_to_pose][WARN] 同步位姿失败({e})，使用默认 {fallback}")
            return fallback

    def _interpolate_to(self, target, duration):
        """把机械臂从当前位姿平滑插值到 target，直接发布 reference_pose（100Hz）。

        直接发布（绕过 franka_server_ros2 的 /pose 5cm 钳制），因此跟踪准确、
        能真正到达目标位姿。
        """
        start = self.position.copy()
        steps = max(1, int(duration * FLAGS.rate))
        print(f"[policy_to_pose] 复位: {np.round(start, 3)} → {np.round(target, 3)} ({duration}s)")
        for i in range(1, steps + 1):
            with self._lock:
                self.position = start + (target - start) * (i / steps)
                self._publish()
            time.sleep(1.0 / FLAGS.rate)
        print("[policy_to_pose] 复位完成")

    def do_startup_reset(self):
        """启动时复位到 reset_pose（处理"别人刚用完机械臂、停在任意位置"的情况）。"""
        target = np.array(FLAGS.reset_pose, dtype=np.float64)
        if target.shape != (7,):
            print(f"[policy_to_pose][WARN] reset_pose 应为 7 维，实际 {target.shape}，跳过启动复位")
            return
        self._interpolate_to(target, FLAGS.reset_duration)

    def reset_to(self, pose, duration=None):
        """HTTP /reset 接口：把机械臂复位到给定位姿（100Hz 直接发布）。"""
        target = np.array(pose, dtype=np.float64)
        if target.shape != (7,):
            raise ValueError(f"pose 应为 7 维，实际 {target.shape}")
        d = duration if duration is not None else FLAGS.reset_duration
        self._interpolate_to(target, d)

    def _timer_cb(self):
        """100Hz 定时器：积分速度并发布位姿。"""
        with self._lock:
            if not self.active:
                return
            # 只积分平移（与 mouse_to_pose.py 完全一致：position += v * step）
            self.position[:3] = self.position[:3] + self.velocity * FLAGS.step
            self._publish()

    def _publish(self):
        msg = Pose()
        msg.position.x = float(self.position[0])
        msg.position.y = float(self.position[1])
        msg.position.z = float(self.position[2])
        msg.orientation.x = float(self.position[3])
        msg.orientation.y = float(self.position[4])
        msg.orientation.z = float(self.position[5])
        msg.orientation.w = float(self.position[6])
        self.pose_pub.publish(msg)

    # ------------------------------------------------------------------
    # 供 HTTP 接口调用的方法
    # ------------------------------------------------------------------
    def set_velocity(self, action):
        """设置速度（6 维，只取前 3 维平移），并开始发布。"""
        with self._lock:
            self.velocity = np.asarray(action[:3], dtype=np.float64)
            self.active = True

    def set_pose(self, pose):
        """同步积分起点为给定 7 维位姿，并停止发布（复位后调用）。"""
        with self._lock:
            self.position = np.asarray(pose, dtype=np.float64)
            self.velocity = np.zeros(3, dtype=np.float64)
            self.active = False

    def stop(self):
        """停止发布。"""
        with self._lock:
            self.velocity = np.zeros(3, dtype=np.float64)
            self.active = False

    def get_pose(self):
        with self._lock:
            return self.position.copy()


def make_app(node: PolicyToPose) -> Flask:
    """构造 Flask 应用，把 HTTP 请求转发给 node 的方法。"""
    webapp = Flask(__name__)

    @webapp.route("/velocity", methods=["POST"])
    def route_velocity():
        data = request.get_json(silent=True) or {}
        action = data.get("action", [0.0] * 6)
        node.set_velocity(action)
        return jsonify({"status": "ok", "velocity": list(np.asarray(action[:3]))})

    @webapp.route("/set_pose", methods=["POST"])
    def route_set_pose():
        data = request.get_json(silent=True) or {}
        pose = data.get("pose")
        if pose is None:
            return jsonify({"error": "missing pose"}), 400
        node.set_pose(pose)
        return jsonify({"status": "ok", "pose": list(np.asarray(pose))})

    @webapp.route("/reset", methods=["POST"])
    def route_reset():
        """把机械臂复位到给定位姿（100Hz 直接发布，阻塞直到完成）。"""
        data = request.get_json(silent=True) or {}
        pose = data.get("pose")
        duration = data.get("duration")
        if pose is None:
            return jsonify({"error": "missing pose"}), 400
        try:
            node.reset_to(pose, duration)
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        return jsonify({"status": "ok"})

    @webapp.route("/stop", methods=["POST"])
    def route_stop():
        node.stop()
        return jsonify({"status": "ok"})

    @webapp.route("/get_pose", methods=["GET", "POST"])
    def route_get_pose():
        return jsonify({"pose": node.get_pose().tolist()})

    return webapp


def main(_):
    rclpy.init()
    node = PolicyToPose()

    # ROS2 在后台线程 spin，Flask 在主线程跑（与 franka_server_ros2.py 的结构一致）
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    # 启动复位：ROS2 spin 已启动，publish 能送达；把机械臂插值到 reset_pose
    if FLAGS.reset_on_start:
        node.do_startup_reset()

    webapp = make_app(node)
    print(f"[policy_to_pose] HTTP 服务: http://127.0.0.1:{FLAGS.port}")
    webapp.run(host="0.0.0.0", port=FLAGS.port)


if __name__ == "__main__":
    app.run(main)