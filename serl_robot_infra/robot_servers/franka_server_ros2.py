"""
ROS2 version of franka_server.py
Uses cartesian_impedance_control (ROS2) instead of serl_franka_controllers (ROS1).
Provides the same Flask HTTP API so that FrankaEnv does not need any changes.

Prerequisites:
    - ROS2 Humble
    - franka_ros2 (with franka_robot_state_broadcaster)
    - cartesian_impedance_control (https://github.com/CurdinDeplazes/cartesian_impedance_control)
    - messages_fr3

Usage:
    # Terminal 1: Launch the robot hardware + impedance controller
    source /opt/ros/humble/setup.bash
    source ~/franka_ros2_ws/install/setup.bash
    ros2 launch franka_bringup franka.launch.py \\
        robot_ip:=<ROBOT_IP> arm_id:=fr3 load_gripper:=true use_rviz:=false
    # Then in another terminal:
    ros2 run controller_manager spawner cartesian_impedance_controller

    # Terminal 2: Launch this server
    source /opt/ros/humble/setup.bash
    source ~/franka_ros2_ws/install/setup.bash
    cd <project_root>/serl_robot_infra
    python robot_servers/franka_server_ros2.py \\
        --robot_ip=<ROBOT_IP> --flask_url=127.0.0.2
"""

from flask import Flask, request, jsonify
import numpy as np
import time
import threading
import subprocess
from scipy.spatial.transform import Rotation as R
from absl import app, flags

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from franka_msgs.msg import FrankaRobotState
from franka_msgs.action import ErrorRecovery, Grasp, Move as GripperMove
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from controller_manager_msgs.srv import SwitchController

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_ip", "172.16.0.2",
                    "IP address of the Franka controller box")
flags.DEFINE_string("gripper_type", "Franka",
                    "Gripper type: Franka or None")
flags.DEFINE_list("reset_joint_target",
                  [0, 0, 0, -1.9, 0, 2, 0],
                  "Target joint angles for reset")
flags.DEFINE_string("flask_url", "127.0.0.2",
                    "Flask server bind address")
flags.DEFINE_integer("flask_port", 5000,
                     "Flask server port")
flags.DEFINE_string("arm_id", "fr3",
                    "Arm ID used by franka_ros2 (fr3 / fer / fp3)")
flags.DEFINE_string("gripper_ns", "/franka_gripper_node",
                    "夹爪节点 namespace（action server 路径，需与 franka_gripper_node 启动名一致）")
flags.DEFINE_float("max_delta_pos", 0.05,
                   "Safety: max position change per command [m]")
flags.DEFINE_float("max_delta_rot", 1.0,
                   "Safety: max rotation change per command [rad]")


###############################################################################
# ROS2 Node
###############################################################################

class FrankaROS2Node(Node):
    """ROS2 node that mirrors the original FrankaServer class."""

    def __init__(self, gripper_type, reset_joint_target, arm_id):
        super().__init__("franka_control_api_ros2")

        self.gripper_type = gripper_type
        self.reset_joint_target = [float(x) for x in reset_joint_target]
        self.arm_id = arm_id

        cb = ReentrantCallbackGroup()

        # ---- state variables (same names as original) ----
        self.pos = np.zeros(7)          # [x,y,z, qx,qy,qz,qw]
        self.vel = np.zeros(6)          # [vx,vy,vz, wx,wy,wz]
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.jacobian = np.zeros((6, 7))
        self.gripper_pos = 0.0
        self.state_received = False

        # for numerical velocity computation
        self._prev_pos = None
        self._prev_time = None

        # safety limits
        self._max_dp = FLAGS.max_delta_pos
        self._max_dr = FLAGS.max_delta_rot

        # ---- publisher: target pose ----
        self.pose_pub = self.create_publisher(
            Pose,
            "/cartesian_impedance_controller/reference_pose",
            10,
        )

        # ---- subscribers ----
        self.create_subscription(
            FrankaRobotState,
            "franka_robot_state_broadcaster/robot_state",
            self._state_cb, 10, callback_group=cb,
        )
        self.create_subscription(
            JointState, "/franka_gripper_node/joint_states",
            self._joint_state_cb, 10, callback_group=cb,
        )

        # ---- action clients ----
        self.error_recovery_client = ActionClient(
            self, ErrorRecovery,
            "/service_server/error_recovery",
            callback_group=cb,
        )

        self.binary_gripper_pose = 0   # 0=open 1=closed
        if gripper_type == "Franka":
            # 注意：franka_gripper_node 默认无 namespace，action server 在
            # /franka_gripper_node/{grasp,move,homing}，而非 /fr3_gripper/...。
            # 之前用 f"/{arm_id}_gripper" 会导致 wait_for_server 超时、夹爪静默失效。
            ns = FLAGS.gripper_ns
            self.grasp_client = ActionClient(
                self, Grasp, f"{ns}/grasp", callback_group=cb)
            self.move_gripper_client = ActionClient(
                self, GripperMove, f"{ns}/move", callback_group=cb)

        # ---- service client: controller switching ----
        self.switch_ctrl_client = self.create_client(
            SwitchController,
            "/controller_manager/switch_controller",
            callback_group=cb,
        )

        self.get_logger().info("FrankaROS2Node initialised")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _state_cb(self, msg: FrankaRobotState):
        p = msg.o_t_ee.pose
        pos = np.array([p.position.x, p.position.y, p.position.z])
        quat = np.array([p.orientation.x, p.orientation.y,
                         p.orientation.z, p.orientation.w])
        self.pos = np.concatenate([pos, quat])

        if len(msg.measured_joint_state.position) >= 7:
            self.q = np.array(msg.measured_joint_state.position[:7])
        if len(msg.measured_joint_state.velocity) >= 7:
            self.dq = np.array(msg.measured_joint_state.velocity[:7])

        w = msg.k_f_ext_hat_k.wrench
        self.force = np.array([w.force.x, w.force.y, w.force.z])
        self.torque = np.array([w.torque.x, w.torque.y, w.torque.z])

        # numerical EE velocity
        now = time.time()
        if self._prev_pos is not None and self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 1e-6:
                lin = (pos - self._prev_pos[:3]) / dt
                prev_r = R.from_quat(self._prev_pos[3:])
                curr_r = R.from_quat(quat)
                ang = (curr_r * prev_r.inv()).as_rotvec() / dt
                self.vel = np.concatenate([lin, ang])
        self._prev_pos = self.pos.copy()
        self._prev_time = now
        self.state_received = True

    def _joint_state_cb(self, msg: JointState):
        finger_sum = 0.0
        n_fingers = 0
        for i, name in enumerate(msg.name):
            if "finger" in name:
                finger_sum += msg.position[i]
                n_fingers += 1
        if n_fingers >= 2:
            self.gripper_pos = finger_sum / 0.08

    # ------------------------------------------------------------------
    # Controller switching helpers
    # ------------------------------------------------------------------
    def _switch(self, activate, deactivate, timeout=10.0):
        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("switch_controller service unavailable")
            return False
        req = SwitchController.Request()
        req.activate_controllers = list(activate)
        req.deactivate_controllers = list(deactivate)
        req.strictness = SwitchController.Request.BEST_EFFORT
        future = self.switch_ctrl_client.call_async(req)
        deadline = time.time() + timeout
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        if not future.done():
            return False
        res = future.result()
        return res.ok if res else False

    # ------------------------------------------------------------------
    # Public API  (matches original FrankaServer)
    # ------------------------------------------------------------------
    def start_impedance(self):
        ok = self._switch(["cartesian_impedance_controller"], [])
        self.get_logger().info(
            "impedance started" if ok else "impedance start FAILED")
        time.sleep(1)

    def stop_impedance(self):
        ok = self._switch([], ["cartesian_impedance_controller"])
        self.get_logger().info(
            "impedance stopped" if ok else "impedance stop FAILED")
        time.sleep(1)

    def clear(self):
        if not self.error_recovery_client.wait_for_server(timeout_sec=0.1):
            self.get_logger().warn("ErrorRecovery action not available", throttle_duration_sec=5.0)
            return
        self.error_recovery_client.send_goal_async(ErrorRecovery.Goal())
        self.get_logger().info("error recovery sent")

    def reset_joint(self):
        self.get_logger().info("joint reset: stopping impedance ...")
        try:
            self.stop_impedance()
            self.clear()
        except Exception as e:
            self.get_logger().warn(f"stop impedance error: {e}")

        time.sleep(1)
        self.clear()

        # activate move_to_start controller
        ok = self._switch(["move_to_start_example_controller"], [])
        if not ok:
            self.get_logger().error(
                "Failed to activate move_to_start_example_controller")
            self.start_impedance()
            return

        self.get_logger().info("move_to_start activated, waiting ...")
        for _ in range(30):
            time.sleep(1)
            if np.allclose(self.reset_joint_target, self.q,
                           atol=1e-2, rtol=1e-2):
                break
        else:
            self.get_logger().warn("joint reset TIMEOUT")

        self._switch([], ["move_to_start_example_controller"])
        time.sleep(1)
        self.clear()
        self.get_logger().info(f"joint reset done, pos={self.pos[:3]}")
        self.start_impedance()
        self.get_logger().info("impedance restarted after reset")

    def move(self, pose):
        """Send a target pose [x,y,z, qx,qy,qz,qw] with safety clamping."""
        assert len(pose) == 7
        pose = np.array(pose, dtype=float)

        if self.state_received:
            # clamp linear delta
            dp = pose[:3] - self.pos[:3]
            d = np.linalg.norm(dp)
            if d > self._max_dp:
                dp = dp / d * self._max_dp
                pose[:3] = self.pos[:3] + dp

            # clamp rotation delta
            cur_r = R.from_quat(self.pos[3:])
            tgt_r = R.from_quat(pose[3:])
            dr = tgt_r * cur_r.inv()
            angle = dr.magnitude()
            if angle > self._max_dr:
                rv = dr.as_rotvec()
                rv = rv / angle * self._max_dr
                pose[3:] = (R.from_rotvec(rv) * cur_r).as_quat()

        msg = Pose()
        msg.position.x = float(pose[0])
        msg.position.y = float(pose[1])
        msg.position.z = float(pose[2])
        msg.orientation.x = float(pose[3])
        msg.orientation.y = float(pose[4])
        msg.orientation.z = float(pose[5])
        msg.orientation.w = float(pose[6])
        self.pose_pub.publish(msg)

    # ---- gripper ----
    def open_gripper(self):
        if self.gripper_type != "Franka" or self.binary_gripper_pose == 0:
            return
        if not self.move_gripper_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn("gripper move server unavailable")
            return
        goal = GripperMove.Goal()
        goal.width = 0.08
        goal.speed = 0.3
        self.move_gripper_client.send_goal_async(goal)
        self.binary_gripper_pose = 0

    def close_gripper(self, speed=0.3):
        if self.gripper_type != "Franka" or self.binary_gripper_pose == 1:
            return
        if not self.grasp_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn("gripper grasp server unavailable")
            return
        goal = Grasp.Goal()
        goal.width = 0.01
        goal.speed = speed
        goal.epsilon.inner = 1.0
        goal.epsilon.outer = 1.0
        goal.force = 1.0
        self.grasp_client.send_goal_async(goal)
        self.binary_gripper_pose = 1

    def move_gripper_to(self, position):
        """position: 0-255 integer"""
        if self.gripper_type != "Franka":
            return
        if not self.move_gripper_client.wait_for_server(timeout_sec=2.0):
            return
        goal = GripperMove.Goal()
        goal.width = float(position / (255 * 10))
        goal.speed = 0.3
        self.move_gripper_client.send_goal_async(goal)


###############################################################################
# Flask HTTP server  (same endpoints as original franka_server.py)
###############################################################################

def main(_):
    rclpy.init()
    node = FrankaROS2Node(
        gripper_type=FLAGS.gripper_type,
        reset_joint_target=FLAGS.reset_joint_target,
        arm_id=FLAGS.arm_id,
    )

    # spin ROS2 in background
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    # wait for first robot state
    node.get_logger().info("Waiting for robot state ...")
    t0 = time.time()
    while not node.state_received and time.time() - t0 < 30:
        time.sleep(0.1)
    if not node.state_received:
        node.get_logger().error(
            "No robot state received! "
            "Ensure franka_robot_state_broadcaster is running.")
        rclpy.shutdown()
        return
    node.get_logger().info(f"Robot state OK.  pose = {node.pos[:3]}")

    # ---- Flask ----
    webapp = Flask(__name__)

    @webapp.route("/startimp", methods=["POST"])
    def route_startimp():
        node.clear()
        node.start_impedance()
        return "Started impedance"

    @webapp.route("/stopimp", methods=["POST"])
    def route_stopimp():
        node.stop_impedance()
        return "Stopped impedance"

    @webapp.route("/getpos_euler", methods=["POST"])
    def route_getpos_euler():
        xyz = node.pos[:3]
        r = R.from_quat(node.pos[3:]).as_euler("xyz")
        return jsonify({"pose": np.concatenate([xyz, r]).tolist()})

    @webapp.route("/getpos", methods=["POST"])
    def route_getpos():
        return jsonify({"pose": node.pos.tolist()})

    @webapp.route("/getvel", methods=["POST"])
    def route_getvel():
        return jsonify({"vel": node.vel.tolist()})

    @webapp.route("/getforce", methods=["POST"])
    def route_getforce():
        return jsonify({"force": node.force.tolist()})

    @webapp.route("/gettorque", methods=["POST"])
    def route_gettorque():
        return jsonify({"torque": node.torque.tolist()})

    @webapp.route("/getq", methods=["POST"])
    def route_getq():
        return jsonify({"q": node.q.tolist()})

    @webapp.route("/getdq", methods=["POST"])
    def route_getdq():
        return jsonify({"dq": node.dq.tolist()})

    @webapp.route("/getjacobian", methods=["POST"])
    def route_getjacobian():
        return jsonify({"jacobian": node.jacobian.tolist()})

    @webapp.route("/get_gripper", methods=["POST"])
    def route_get_gripper():
        return jsonify({"gripper": node.gripper_pos})

    @webapp.route("/jointreset", methods=["POST"])
    def route_jointreset():
        node.clear()
        node.reset_joint()
        return "Reset Joint"

    @webapp.route("/activate_gripper", methods=["POST"])
    def route_activate_gripper():
        return "Activated (Franka gripper auto-activates)"

    @webapp.route("/reset_gripper", methods=["POST"])
    def route_reset_gripper():
        return "Reset (Franka gripper auto-resets)"

    @webapp.route("/open_gripper", methods=["POST"])
    def route_open():
        node.open_gripper()
        return "Opened"

    @webapp.route("/close_gripper", methods=["POST"])
    def route_close():
        node.close_gripper(speed=0.3)
        return "Closed"

    @webapp.route("/close_gripper_slow", methods=["POST"])
    def route_close_slow():
        node.close_gripper(speed=0.1)
        return "Closed"

    @webapp.route("/move_gripper", methods=["POST"])
    def route_move_gripper():
        pos = np.clip(int(request.json["gripper_pos"]), 0, 255)
        node.move_gripper_to(pos)
        return "Moved Gripper"

    @webapp.route("/clearerr", methods=["POST"])
    def route_clearerr():
        node.clear()
        return "Clear"

    @webapp.route("/pose", methods=["POST"])
    def route_pose():
        pos = np.array(request.json["arr"])
        node.move(pos)
        return "Moved"

    @webapp.route("/getstate", methods=["POST"])
    def route_getstate():
        return jsonify({
            "pose":        node.pos.tolist(),
            "vel":         node.vel.tolist(),
            "force":       node.force.tolist(),
            "torque":      node.torque.tolist(),
            "q":           node.q.tolist(),
            "dq":          node.dq.tolist(),
            "jacobian":    node.jacobian.tolist(),
            "gripper_pos": node.gripper_pos,
        })

    @webapp.route("/update_param", methods=["POST"])
    def route_update_param():
        params = request.json
        node.get_logger().info(f"update_param: {params}")
        # cartesian_impedance_control uses its own parameter server;
        # forward stiffness / damping if the user_input_server service
        # is available — for now we log and acknowledge.
        return "Updated compliance parameters"

    @webapp.route("/set_load", methods=["POST"])
    def route_set_load():
        node.get_logger().info("set_load called (stub)")
        return "Set Load"

    node.get_logger().info(
        f"Flask HTTP server starting on {FLAGS.flask_url}:{FLAGS.flask_port}")
    webapp.run(host=FLAGS.flask_url, port=FLAGS.flask_port)


if __name__ == "__main__":
    app.run(main)
