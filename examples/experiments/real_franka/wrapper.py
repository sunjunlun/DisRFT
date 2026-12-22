"""
real_franka/wrapper.py -- 通用真机环境 Wrapper
===============================================
GeneralPickEnv: 继承 FrankaEnv，通用的抓取任务环境。
GripperPenaltyWrapper: 夹爪动作惩罚 wrapper。

这两个类的逻辑与 task1_pick_banana/wrapper.py 基本一致，
但不依赖特定任务，适用于任何抓取目标。
"""
from typing import OrderedDict
from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.utils.rotations import euler_2_quat
import numpy as np
import requests
import copy
import gymnasium as gym
import time
from franka_env.envs.franka_env import FrankaEnv


class GeneralPickEnv(FrankaEnv):
    """通用抓取环境，适用于不同目标物体。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_cameras(self, name_serial_dict=None):
        """初始化相机。side_classifier 复用 side_policy_256 的相机实例。"""
        if self.cap is not None:
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            if cam_name == "side_classifier":
                # 复用 side_policy_256 的相机，不重复打开
                if "side_policy_256" in self.cap:
                    self.cap["side_classifier"] = self.cap["side_policy_256"]
                else:
                    cap = VideoCapture(RSCapture(name=cam_name, **kwargs))
                    self.cap[cam_name] = cap
            else:
                cap = VideoCapture(RSCapture(name=cam_name, **kwargs))
                self.cap[cam_name] = cap

    def reset(self, **kwargs):
        self._recover()
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)

        # 注意：原实现这里会把机械臂降到 TARGET_POSE[2]+0.05≈0.063（贴桌面），
        # 既危险又无意义，已移除。复位只需直接回到 reset_pose（在 super().reset() 里完成）。

        obs, info = super().reset(**kwargs)
        # 打开夹爪
        self._send_gripper_command(1.0)
        time.sleep(1)
        self.success = False
        self._update_currpos()
        obs = self._get_obs()
        return obs, info

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """在 timeout 秒内直线插值移动到目标位姿。

        原实现只发一条指令，会被 franka_server_ros2 的 5cm 安全截断截住，
        导致 reset 无法真正到达目标位姿。这里改为逐点插值（与父类 FrankaEnv 一致）。
        """
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        steps = int(timeout * self.hz)
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        for p in path:
            self._send_pos_command(p)
            time.sleep(1 / self.hz)
        self.nextpos = path[-1]
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """执行 reset：关节复位 + 笛卡尔空间移动到复位位姿"""
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        if self.randomreset:
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1)
        else:
            reset_pose = self.resetpos.copy()
            # 复位走 policy_to_pose.py 的 /reset（100Hz 直接发布），和启动复位同一机制，
            # 能真正到达 reset pose。原来的 /pose 插值有 5cm 钳制 + 10Hz，跟踪不到位，
            # 会导致每条轨迹之间的复位位置和启动复位位置不一致。
            if self.policy_to_pose_url is not None:
                try:
                    requests.post(
                        self.policy_to_pose_url + "reset",
                        json={"pose": reset_pose.tolist()},
                        timeout=10,
                    )
                except Exception as e:
                    print(f"[WARN] 调用 policy_to_pose /reset 失败({e})，回退 /pose 插值")
                    self.interpolate_move(reset_pose, timeout=1)
            else:
                self.interpolate_move(reset_pose, timeout=1)
        time.sleep(1.0)

        # 切换到柔顺模式
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)


class GripperPenaltyWrapper(gym.Wrapper):
    """对夹爪开合动作施加惩罚，避免策略频繁切换夹爪状态。"""

    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def step(self, action):
        action = copy.deepcopy(action)
        grasp_action = action[..., -1]
        grasp_action = np.where(
            grasp_action > 0.5, 1,
            np.where(grasp_action < -0.5, -1, 0)
        )
        action[..., -1] = grasp_action

        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]

        if (action[-1] < -0.5 and self.last_gripper_pos > 0.7) or (
            action[-1] > 0.5 and self.last_gripper_pos < 0.7
        ):
            info["grasp_penalty"] = self.penalty
        else:
            info["grasp_penalty"] = 0.0

        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info
