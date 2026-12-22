import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
import numpy as np
import struct
import threading

# Linux input_event 结构体：struct timeval(2 个 long) + type(H) + code(H) + value(i)
EVENT_FORMAT = "llHHi"
EVENT_SIZE = struct.calcsize(EVENT_FORMAT)
EV_KEY = 1
KEY_R = 19  # R 键，触发机械臂复位

# 键盘设备。如果重启后 event 号变了，改成实际的：
#   查看方法：grep -A2 "AT Translated Set 2 keyboard" /proc/bus/input/devices 里 Handlers= 后面的 eventX
KEYBOARD_DEV = "/dev/input/event3"


class MouseToPose(Node):
    def __init__(self):
        super().__init__("mouse_to_pose")
        # 初始位姿（复位目标，和 reset_pose 保持一致）
        self.initial_pose = np.array([0.44, -0.02, 0.52, 1.0, 0.0, 0.0, 0.0])
        self.current_pose = self.initial_pose.copy()

        # 订阅鼠标发出的速度指令
        self.sub = self.create_subscription(
            Twist, "franka_controller/target_cartesian_velocity_percent", self.callback, 10
        )
        # 发布给底层控制器需要的位置指令
        self.pub = self.create_publisher(
            Pose, "/cartesian_impedance_controller/reference_pose", 10
        )

        # 后台线程监听 R 键，触发复位
        self.kb_thread = threading.Thread(target=self.keyboard_listener, daemon=True)
        self.kb_thread.start()
        print("鼠标控制已启动，按 R 键复位机械臂到初始位姿")

    # ------------------------------------------------------------------
    def keyboard_listener(self):
        try:
            fd = open(KEYBOARD_DEV, "rb")
        except OSError as e:
            print(f"[WARN] 无法打开键盘设备 {KEYBOARD_DEV}: {e}")
            print("       请检查 udev 权限，或确认 event 号是否正确")
            return

        print(f"已监听键盘 {KEYBOARD_DEV}，按 R 键复位")
        while True:
            try:
                data = fd.read(EVENT_SIZE)
                if len(data) < EVENT_SIZE:
                    continue
                _, _, type_, code, value = struct.unpack(EVENT_FORMAT, data)
                if type_ == EV_KEY and value == 1 and code == KEY_R:  # 按下 R
                    self.reset_pose()
            except Exception as e:
                print(f"[WARN] 键盘读取异常: {e}")
                break

    # ------------------------------------------------------------------
    def reset_pose(self):
        self.current_pose = self.initial_pose.copy()
        self.publish_pose()
        print("机械臂已复位到初始位姿")

    # ------------------------------------------------------------------
    def publish_pose(self):
        pose_msg = Pose()
        pose_msg.position.x = float(self.current_pose[0])
        pose_msg.position.y = float(self.current_pose[1])
        pose_msg.position.z = float(self.current_pose[2])
        pose_msg.orientation.x = float(self.current_pose[3])
        pose_msg.orientation.y = float(self.current_pose[4])
        pose_msg.orientation.z = float(self.current_pose[5])
        pose_msg.orientation.w = float(self.current_pose[6])
        self.pub.publish(pose_msg)

    # ------------------------------------------------------------------
    def callback(self, msg):
        # 简单的时间积分（速度 -> 位置增量）
        step = 0.001  # 灵敏系数，太快可调小
        self.current_pose[0] += msg.linear.x * step
        self.current_pose[1] += msg.linear.y * step
        self.current_pose[2] += msg.linear.z * step
        self.publish_pose()


def main(args=None):
    rclpy.init(args=args)
    node = MouseToPose()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()