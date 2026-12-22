终端 1：机械臂底层
cd /home/robot/my_work/conrft_my_work_to_linux/serl_robot_infra/robot_servers
bash launch_ros2_server.sh


终端 2：HTTP 翻译官
cd /home/robot/my_work/conrft_my_work_to_linux/serl_robot_infra/robot_servers
bash launch_ros2_server.sh server


终端 3：鼠标节点
cd ~/franka_ros2_ws
source install/setup.bash
ros2 launch spacemouse_publisher spacemouse_publisher.launch.py config_file:=example_fr3_config.yaml


终端 4：速度转位置桥接
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/mouse_to_pose.py


终端 5：夹爪节点
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
ros2 run franka_gripper franka_gripper_node --ros-args -p robot_ip:="172.16.0.2" -p joint_names:="[fr3_finger_joint1, fr3_finger_joint2]"


终端 6：先发初始化指令，再跑按键桥接
第一步：初始化夹爪
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
ros2 action send_goal -f /franka_gripper_node/homing franka_msgs/action/Homing "{}"

第二步：紧接着，在同一个终端里，运行桥接脚本
python3 -c "
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from rclpy.action import ActionClient
from franka_msgs.action import Grasp, Move

class MouseGripperBridge(Node):
    def __init__(self):
        super().__init__('mouse_gripper_bridge')
        self.sub = self.create_subscription(Float32, '/gripper_client/target_gripper_width_percent', self.callback, 10)
        self.grasp_client = ActionClient(self, Grasp, '/franka_gripper_node/grasp')
        self.move_client = ActionClient(self, Move, '/franka_gripper_node/move')
        print('✅ 鼠标按键桥接器已启动！等待按键...')

    def callback(self, msg):
        if msg.data < 0.5:
            print('🖱️ 收到按键！正在闭合夹爪...')
            goal = Grasp.Goal()
            goal.width = 0.00
            goal.speed = 0.05
            goal.force = 30.0
            self.grasp_client.send_goal_async(goal)
        else:
            print('🖱️ 收到按键！正在张开夹爪...')
            goal = Move.Goal()
            goal.width = 0.08
            goal.speed = 0.05
            self.move_client.send_goal_async(goal)

rclpy.init()
node = MouseGripperBridge()
rclpy.spin(node)
"
