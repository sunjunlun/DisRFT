"""
采集人工示教数据（ROS2 光滑控制版）
====================================
和 record_demos_raw.py 的区别：
    - 控制完全交给 ROS2 的 spacemouse_publisher + mouse_to_pose.py（速度积分，轨迹光滑）
    - 本脚本只负责：读相机 + 状态 + 读鼠标动作 + 按 S 开始/停止 + 分类器判定 + 保存
    - 数据格式与 record_demos_raw.py 一致，encode_demos.py 可直接使用

交互方式（和采集分类器数据一致）:
    - 按 S 第一次：开始采集这条轨迹
    - 按 S 第二次：结束这条轨迹（用分类器判定成功则保存，失败则丢弃）
    - 按 R：机械臂复位（在 mouse_to_pose.py 里）
    - 复位期间手动摆回物体

依赖（需要先启动以下进程）：
    终端A（硬件）:
        cd serl_robot_infra/robot_servers && bash launch_ros2_server.sh
    终端B（HTTP）:
        cd serl_robot_infra/robot_servers && bash launch_ros2_server.sh server
    终端C（鼠标节点，ROS2）:
        cd ~/franka_ros2_ws && source install/setup.bash
        ros2 launch spacemouse_publisher spacemouse_publisher.launch.py config_file:=example_fr3_config.yaml
    终端D（速度转位置，负责控制机械臂）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/mouse_to_pose.py
    终端E（夹爪节点）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        ros2 run franka_gripper franka_gripper_node --ros-args -p robot_ip:="172.16.0.2" \
            -p joint_names:="[fr3_finger_joint1, fr3_finger_joint2]"
    终端F（homing + 按键桥接）:
        source /opt/ros/humble/setup.bash
        source ~/franka_ros2_ws/install/setup.bash
        ros2 action send_goal -f /franka_gripper_node/homing franka_msgs/action/Homing "{}"
        python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/gripper_bridge.py
    终端G（本脚本，conrft 环境）:
        cd ~/my_work/conrft_my_work_to_linux/examples
        python3 experiments/real_franka/record_demos_smooth.py \
            --object_type=mangosteen --successes_needed=10
"""
import sys
import os
import datetime
import pickle as pkl
import time
import threading
from collections import OrderedDict, deque

import numpy as np
import requests
import cv2
from scipy.spatial.transform import Rotation as R
import evdev
from evdev import ecodes
from tqdm import tqdm
from absl import app, flags

import jax

# 确保 examples/ 和项目根在 Python 路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
from serl_launcher.networks.reward_classifier import load_classifier_func
from experiments.real_franka.config import TrainConfig, get_data_dir, make_env_config

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "tomato", "目标物体名称，对应 task_configs/<name>.yaml")
flags.DEFINE_integer("successes_needed", 30, "需要采集的成功 episode 数量")

# 键盘状态（全局标志，键盘线程置位，主循环消费）
collecting = False       # S 键切换：是否正在采集
toggle_requested = False # S 键按下事件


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
    """后台线程：监听 S 键（开始/停止采集）。"""
    global collecting, toggle_requested
    kb = find_keyboard()
    if kb is None:
        print("[WARN] 未找到可读的键盘设备！请先配置 udev 权限规则")
        return
    print(f"已监听键盘: {kb.name} ({kb.path})")
    print("  - 按 S 开始/结束一条轨迹")
    for event in kb.read_loop():
        if event.type == ecodes.EV_KEY and event.value == 1:  # 按下
            if event.code == ecodes.KEY_S:
                toggle_requested = True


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


def read_current_frame(server_url, cap):
    """读当前单帧：返回 (state_1d, images_dict)。state 是 19 维，images 是 {key: (H,W,C)}。"""
    ps = requests.post(server_url + "getstate").json()
    pose = np.array(ps["pose"], dtype=np.float64)
    vel = np.array(ps["vel"], dtype=np.float32)
    force = np.array(ps["force"], dtype=np.float32)
    torque = np.array(ps["torque"], dtype=np.float32)
    gripper = np.array([ps["gripper_pos"]], dtype=np.float32)

    tcp_pose = np.concatenate(
        [pose[:3], R.from_quat(pose[3:]).as_euler("xyz")]
    ).astype(np.float32)
    state = np.concatenate([tcp_pose, vel, force, torque, gripper])  # 19 维

    images = {}
    for key, c in cap.items():
        rgb = c.read()
        target = (256, 256) if "256" in key else (128, 128)
        resized = cv2.resize(rgb, target)
        images[key] = resized[..., ::-1]  # BGR -> RGB

    return state, images, float(ps["gripper_pos"])


class FrameStacker:
    """维护最近 2 帧，堆叠成 obs_horizon=2 的 obs（和 ChunkingWrapper 一致）。"""

    def __init__(self, obs_horizon=2):
        self.obs_horizon = obs_horizon
        self.state_buf = deque(maxlen=obs_horizon)
        self.image_buf = {}  # key -> deque(maxlen=obs_horizon)

    def reset(self, state, images):
        self.state_buf = deque([state] * self.obs_horizon, maxlen=self.obs_horizon)
        self.image_buf = {
            k: deque([v] * self.obs_horizon, maxlen=self.obs_horizon)
            for k, v in images.items()
        }

    def push(self, state, images):
        self.state_buf.append(state)
        for k, v in images.items():
            if k not in self.image_buf:
                self.image_buf[k] = deque([v] * self.obs_horizon, maxlen=self.obs_horizon)
            else:
                self.image_buf[k].append(v)

    def stacked_obs(self):
        obs = {"state": np.stack(list(self.state_buf), axis=0)}  # (2, 19)
        for k, buf in self.image_buf.items():
            obs[k] = np.stack(list(buf), axis=0)  # (2, H, W, C)
        return obs


def classifier_success(clf, obs, gripper_pos):
    """用分类器判定当前 obs 是否成功（置信 > 0.9 且夹爪张开 > 0.9）。"""
    logits = clf(obs)
    conf = 1.0 / (1.0 + np.exp(-float(np.asarray(logits).ravel()[0])))
    print(f"  [DEBUG] conf={conf:.4f}  gripper_pos={gripper_pos:.4f}")
    return conf > 0.6 and gripper_pos > 0.5


def main(_):
    global collecting, toggle_requested

    config = TrainConfig(object_type=FLAGS.object_type)
    env_config = make_env_config(FLAGS.object_type)
    server_url = env_config.SERVER_URL

    # ---- 加载分类器（用 fake env 获取 observation_space 的 sample 格式）----
    fake_env = config.get_environment(
        fake_env=True, save_video=False, classifier=False, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )
    sample = fake_env.observation_space.sample()
    classifier_ckpt_path = get_data_dir(FLAGS.object_type, "classifier_ckpt")
    if not (os.path.exists(classifier_ckpt_path) and os.listdir(classifier_ckpt_path)):
        raise FileNotFoundError(
            f"未找到分类器 checkpoint: {classifier_ckpt_path}\n"
            f"请先运行 train_classifier.py 并把权重放到该目录"
        )
    clf = load_classifier_func(
        key=jax.random.PRNGKey(0),
        sample=sample,
        image_keys=config.classifier_keys,
        checkpoint_path=classifier_ckpt_path,
    )
    print(f"已加载分类器: {classifier_ckpt_path}")

    # ---- 初始化相机 ----
    cap = init_cameras(env_config.REALSENSE_CAMERAS)

    # ---- 键盘监听（S 键）----
    kb_thread = threading.Thread(target=keyboard_listener, daemon=True)
    kb_thread.start()

    # ---- 鼠标读取（用于记录 actions，和原版 SpacemouseIntervention 一致）----
    mouse = SpaceMouseExpert()
    print("已连接 3D 鼠标（用于记录动作）")

    # ---- 初始化帧堆叠 ----
    state, images, _ = read_current_frame(server_url, cap)
    stacker = FrameStacker(obs_horizon=2)
    stacker.reset(state, images)

    # ---- 采集状态 ----
    save_dir = get_data_dir(FLAGS.object_type, "demo_raw")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    success_count = 0
    trajectory = []
    obs = None
    prev_action = np.zeros(7, dtype=np.float32)
    latched_gripper = 0.0   # 夹爪锁存状态：0=未命令，-1=闭合，+1=张开
    pbar = tqdm(total=FLAGS.successes_needed, desc=f"录制 demo [{FLAGS.object_type}]")

    print(f"开始采集示教数据 [{FLAGS.object_type}]")
    print("  按 S 开始/结束一条轨迹，按 R 复位（在终端 D）")

    try:
        while success_count < FLAGS.successes_needed:
            # 处理 S 键切换
            if toggle_requested:
                toggle_requested = False
                collecting = not collecting
                if collecting:
                    # 开始新轨迹
                    trajectory = []
                    state, images, _ = read_current_frame(server_url, cap)
                    stacker.reset(state, images)
                    obs = stacker.stacked_obs()
                    prev_action = np.zeros(7, dtype=np.float32)
                    latched_gripper = 0.0   # 每条新轨迹重置锁存状态
                    print(f"\n>>> 开始采集轨迹 {success_count + 1}")
                else:
                    # 结束轨迹：判定成功，保存或丢弃
                    if len(trajectory) > 0:
                        _, _, gripper_pos = read_current_frame(server_url, cap)
                        last_obs = trajectory[-1]["observations"]
                        if classifier_success(clf, last_obs, gripper_pos):
                            trajectory[-1]["rewards"] = 1.0
                            trajectory[-1]["dones"] = True
                            trajectory[-1]["masks"] = 0.0
                            ep_idx = success_count + 1
                            file_name = os.path.join(
                                save_dir, f"{FLAGS.object_type}_ep{ep_idx:04d}_{uuid}.pkl"
                            )
                            with open(file_name, "wb") as f:
                                pkl.dump(trajectory, f)
                            print(f"\n  [OK] episode {ep_idx} 保存 ({len(trajectory)} steps)")
                            success_count += 1
                            pbar.update(1)
                        else:
                            print(f"\n  [FAIL] 轨迹未判定成功，丢弃 ({len(trajectory)} steps)")
                    trajectory = []
                    obs = None
                    print(">>> 已结束采集，按 R 复位机械臂，摆好物体后再按 S 开始下一条")

            # 采集当前帧
            if collecting:
                state, images, gripper_pos = read_current_frame(server_url, cap)
                stacker.push(state, images)
                new_obs = stacker.stacked_obs()

                # 鼠标动作（7 维：6 维鼠标 + gripper）
                expert_a, buttons = mouse.get_action()
                left, right = buttons[0], buttons[-1]
                # 夹爪是 latching 命令：按一次闭合/张开后保持，直到下次相反命令。
                # 这样搬运阶段会持续记录 -1.0，语义与物理状态一致。
                if left:
                    latched_gripper = -1.0
                elif right:
                    latched_gripper = 1.0
                gripper = latched_gripper
                action = np.concatenate([expert_a, [gripper]]).astype(np.float32)

                if obs is not None:
                    transition = dict(
                        observations=obs,
                        actions=action,
                        next_observations=new_obs,
                        rewards=0.0,
                        masks=1.0,
                        dones=False,
                    )
                    trajectory.append(transition)

                obs = new_obs
                prev_action = action

            time.sleep(0.1)  # 10Hz
    except KeyboardInterrupt:
        print("\n手动停止...")

    pbar.close()
    print(f"\n采集完成! 共 {success_count} 条成功 demo")
    print(f"保存目录: {save_dir}")
    print(f"下一步: 将 demo_raw/ 传到 GPU 服务器，运行 encode_demos.py 编码")


if __name__ == "__main__":
    app.run(main)