"""
采集奖励分类器训练数据（光滑控制版本）
========================================
完整工作流
    1、摆好物体，机械臂在复位点
    2、按 S → 开始采集（终端打印 >>> 采集状态: 开）
    3、遥控机械臂完成任务
    4、成功状态下按 空格 → 标成功（可反复点按多标几帧）
    5、按 S → 停止采集（>>> 采集状态: 关）
    6、按 R → 机械臂自动复位
    7、复位期间手动摆回物体
    8、回到步骤 2，循环

和 record_classifier_data.py 的区别：
    - 控制完全交给 ROS2 的 spacemouse_publisher + mouse_to_pose.py（速度积分，轨迹光滑）
    - 本脚本只负责：读相机图像 + 读机械臂状态 + 按空格标成功/失败 + 保存
    - 数据格式与 record_classifier_data.py 一致，train_classifier.py 可直接使用

依赖（需要先启动以下进程）：
    终端A（硬件）:
        cd serl_robot_infra/robot_servers && bash launch_ros2_server.sh
    终端B（HTTP）:
        cd serl_robot_infra/robot_servers && bash launch_ros2_server.sh server
    终端C（鼠标节点，ROS2）:
        cd ~/franka_ros2_ws && source install/setup.bash
        ros2 launch spacemouse_publisher spacemouse_publisher.launch.py config_file:=example_fr3_config.yaml
    终端D（速度转位置，ROS2，负责控制机械臂位置）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/mouse_to_pose.py
    终端E（夹爪节点）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        ros2 run franka_gripper franka_gripper_node --ros-args -p robot_ip:="172.16.0.2" \
            -p joint_names:="[fr3_finger_joint1, fr3_finger_joint2]"
    终端F（初始化夹爪 + 按键桥接，同终端两步）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        # 第一步：初始化夹爪
        ros2 action send_goal -f /franka_gripper_node/homing franka_msgs/action/Homing "{}"
        # 第二步：跑按键桥接（鼠标按键 -> 夹爪开合）
        python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/gripper_bridge.py
    终端G（本脚本，conrft 环境，负责采集）:
        cd ~/my_work/conrft_my_work_to_linux/examples
        python3 experiments/real_franka/record_classifier_data_smooth.py \
            --object_type=pepper --successes_needed=100

操作说明：
    - 鼠标移动控制机械臂位置（走 ROS2 速度积分，光滑）
    - 鼠标左右键控制夹爪开合（走 spacemouse_publisher -> gripper_bridge）
    - 按空格键：当前帧标记为成功
    - 不按空格：当前帧标记为失败
    - 采集够 successes_needed 个成功帧后自动保存并退出
    - 数据保存到 data/<object_type>/classifier_data/
"""
import sys
import os
import datetime
import pickle as pkl
import time
from collections import OrderedDict

import numpy as np
import requests
import cv2
import threading
from scipy.spatial.transform import Rotation as R
import evdev
from evdev import ecodes
from tqdm import tqdm
from absl import app, flags

# 确保 examples/ 和项目根在 Python 路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from experiments.real_franka.config import get_data_dir, make_env_config

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "tomato", "目标物体名称，对应 task_configs/<name>.yaml")
flags.DEFINE_integer("successes_needed", 200, "需要采集的成功帧数量")

# 空格键标记成功（全局标志，键盘监听线程里置 True，主循环里消费后置 False）
success_key = False
# 采集状态：S 键切换，True 时记录帧，False 时暂停（复位/摆物体期间）
collecting = False


def find_keyboard():
    """找到带空格键的键盘设备（evdev，Wayland 下也能工作）。"""
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
            if ecodes.KEY_SPACE in dev.capabilities().get(ecodes.EV_KEY, []):
                return dev
        except (PermissionError, OSError):
            continue
    return None


def keyboard_listener():
    """后台线程：监听空格（标成功）和 S（开始/停止采集）。"""
    global success_key, collecting
    kb = find_keyboard()
    if kb is None:
        print("[WARN] 未找到可读的键盘设备！请先配置 udev 权限规则")
        return
    print(f"已监听键盘: {kb.name} ({kb.path})")
    print("  - 按 S 开始/停止采集")
    print("  - 按空格标记当前帧为成功")
    for event in kb.read_loop():
        if event.type == ecodes.EV_KEY and event.value == 1:  # 按下
            if event.code == ecodes.KEY_SPACE:
                success_key = True
            elif event.code == ecodes.KEY_S:
                collecting = not collecting
                print(f"\n>>> 采集状态: {'开' if collecting else '关'}")


def init_cameras(name_serial_dict):
    """初始化 RealSense 相机。side_classifier 复用 side_policy_256 的相机实例。"""
    cap = OrderedDict()
    for cam_name, kwargs in name_serial_dict.items():
        if cam_name == "side_classifier":
            if "side_policy_256" in cap:
                cap["side_classifier"] = cap["side_policy_256"]
            else:
                cap[cam_name] = VideoCapture(RSCapture(name=cam_name, **kwargs))
        else:
            cap[cam_name] = VideoCapture(RSCapture(name=cam_name, **kwargs))
    return cap


def build_obs(server_url, cap) -> dict:
    """读机械臂状态 + 相机图像，构造成和 SERLObsWrapper 一致的 obs 结构。"""
    # 读状态（HTTP getstate）
    ps = requests.post(server_url + "getstate").json()
    pose = np.array(ps["pose"], dtype=np.float64)              # 7 维 [x,y,z,qx,qy,qz,qw]
    vel = np.array(ps["vel"], dtype=np.float32)                # 6 维
    force = np.array(ps["force"], dtype=np.float32)            # 3 维
    torque = np.array(ps["torque"], dtype=np.float32)          # 3 维
    gripper = np.array([ps["gripper_pos"]], dtype=np.float32)  # 1 维

    # tcp_pose：quat -> euler（6 维）
    tcp_pose = np.concatenate(
        [pose[:3], R.from_quat(pose[3:]).as_euler("xyz")]
    ).astype(np.float32)

    # state 展平：tcp_pose(6) + vel(6) + force(3) + torque(3) + gripper(1) = 19
    state = np.concatenate([tcp_pose, vel, force, torque, gripper])

    # 读图像
    images = {}
    for key, c in cap.items():
        rgb = c.read()  # BGR
        target = (256, 256) if "256" in key else (128, 128)
        resized = cv2.resize(rgb, target)
        images[key] = resized[..., ::-1]  # BGR -> RGB

    return {"state": state, **images}


def save_data(successes, failures, object_type, checkpoint=False):
    """保存采集数据。checkpoint=True 时保存到固定文件（覆盖），False 时保存到带时间戳的最终文件。"""
    save_dir = get_data_dir(object_type, "classifier_data")
    if checkpoint:
        success_file = os.path.join(save_dir, f"{object_type}_success_checkpoint.pkl")
        failure_file = os.path.join(save_dir, f"{object_type}_failure_checkpoint.pkl")
    else:
        uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        success_file = os.path.join(
            save_dir, f"{object_type}_{len(successes)}_success_images_{uuid}.pkl"
        )
        failure_file = os.path.join(
            save_dir, f"{object_type}_failure_images_{uuid}.pkl"
        )

    with open(success_file, "wb") as f:
        pkl.dump(successes, f)
    with open(failure_file, "wb") as f:
        pkl.dump(failures, f)
    return success_file, failure_file


def main(_):
    global success_key, collecting

    env_config = make_env_config(FLAGS.object_type)
    server_url = env_config.SERVER_URL

    # 初始化相机
    cap = init_cameras(env_config.REALSENSE_CAMERAS)

    # 键盘监听（空格标成功，用 evdev 线程）
    kb_thread = threading.Thread(target=keyboard_listener, daemon=True)
    kb_thread.start()

    successes = []
    failures = []
    obs = None
    prev_action = np.zeros(7, dtype=np.float32)  # actions 训练时会被覆盖，占位即可
    frame_count = 0  # 已采集帧数（用于定期 checkpoint）

    pbar = tqdm(total=FLAGS.successes_needed, desc=f"采集分类器数据 [{FLAGS.object_type}]")
    print(f"开始采集分类器数据 [{FLAGS.object_type}]，按 S 开始/停止采集，按空格标成功，Ctrl+C 停止")

    try:
        while len(successes) < FLAGS.successes_needed:
            if collecting:
                new_obs = build_obs(server_url, cap)
                action = np.zeros(7, dtype=np.float32)

                if obs is not None:
                    transition = dict(
                        observations=obs,
                        next_observations=new_obs,
                        actions=action,
                        prev_action=prev_action,
                        rewards=0.0,
                        masks=1.0,
                        dones=False,
                    )
                    if success_key:
                        successes.append(transition)
                        pbar.update(1)
                        success_key = False
                    else:
                        failures.append(transition)
                    frame_count += 1

                    # 每 20 帧自动保存一次 checkpoint（防中断丢数据）
                    if frame_count % 20 == 0:
                        save_data(successes, failures, FLAGS.object_type, checkpoint=True)

                obs = new_obs
                prev_action = action
            time.sleep(0.1)  # 10Hz
    except KeyboardInterrupt:
        print("\n手动停止，保存已采集数据...")

    # 最终保存（正常结束或 Ctrl+C）
    success_file, failure_file = save_data(
        successes, failures, FLAGS.object_type, checkpoint=False
    )
    print(f"保存 {len(successes)} 条成功数据到 {success_file}")
    print(f"保存 {len(failures)} 条失败数据到 {failure_file}")

    pbar.close()
    print("采集完成，退出。")


if __name__ == "__main__":
    app.run(main)
