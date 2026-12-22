"""
鼠标按键 -> 夹爪开合桥接
========================
订阅 spacemouse_publisher 发布的夹爪宽度百分比 topic，
转换成 franka_gripper 的 Grasp / Move action。

用法（需要先启动 franka_gripper_node 并 homing）：
    source /opt/ros/humble/setup.bash
    source ~/franka_ros2_ws/install/setup.bash
    python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/gripper_bridge.py
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from rclpy.action import ActionClient
from franka_msgs.action import Grasp, Move


class MouseGripperBridge(Node):
    def __init__(self):
        super().__init__("mouse_gripper_bridge")
        self.sub = self.create_subscription(
            Float32,
            "/gripper_client/target_gripper_width_percent",
            self.callback,
            10,
        )
        self.grasp_client = ActionClient(self, Grasp, "/franka_gripper_node/grasp")
        self.move_client = ActionClient(self, Move, "/franka_gripper_node/move")
        print("鼠标按键桥接器已启动！等待按键...")

    def callback(self, msg):
        if msg.data < 0.5:
            print("收到按键！正在闭合夹爪...")
            goal = Grasp.Goal()
            goal.width = 0.00
            goal.speed = 0.05
            goal.force = 30.0
            self.grasp_client.send_goal_async(goal)
        else:
            print("收到按键！正在张开夹爪...")
            goal = Move.Goal()
            goal.width = 0.08
            goal.speed = 0.05
            self.move_client.send_goal_async(goal)


def main(args=None):
    rclpy.init(args=args)
    node = MouseGripperBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()