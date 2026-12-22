"""
real_franka/config.py -- 通用真机实验配置
===========================================
根据 --object_type 命令行参数自动加载 task_configs/<object_type>.yaml，
所有数据路径（分类器数据、demo、checkpoint）按 object_type 自动隔离。

用法示例:
    python xxx.py --exp_name=real_franka --object_type=can
"""
import os
import yaml
import jax
import numpy as np
import jax.numpy as jnp
from absl import flags

from franka_env.envs.wrappers import (
    Quat2EulerWrapper,
    SpacemouseIntervention,
    MultiCameraBinaryRewardClassifierWrapper,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.real_franka.wrapper import GeneralPickEnv, GripperPenaltyWrapper

# ============================================================
# 工具函数
# ============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_task_yaml(object_type: str) -> dict:
    """从 task_configs/<object_type>.yaml 加载任务配置"""
    yaml_path = os.path.join(_HERE, "task_configs", f"{object_type}.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(
            f"找不到目标物体配置: {yaml_path}\n"
            f"请先创建 task_configs/{object_type}.yaml，"
            f"可参考 task_configs/can.yaml 模板。"
        )
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_data_dir(object_type: str, sub: str = "") -> str:
    """返回 real_franka/data/<object_type>/<sub> 路径，自动创建目录"""
    path = os.path.join(_HERE, "data", object_type, sub)
    os.makedirs(path, exist_ok=True)
    return path


def get_checkpoint_dir(object_type: str) -> str:
    """返回 real_franka/checkpoints/<object_type>/ 路径"""
    path = os.path.join(_HERE, "checkpoints", object_type)
    os.makedirs(path, exist_ok=True)
    return path


# ============================================================
# 动态生成 EnvConfig（根据 yaml 内容填充）
# ============================================================
def make_env_config(object_type: str) -> DefaultEnvConfig:
    """读取 yaml，生成 EnvConfig 实例"""
    tcfg = _load_task_yaml(object_type)

    class DynEnvConfig(DefaultEnvConfig):
        # ----- 需要你根据自己的硬件修改的部分 -----
        # Franka 控制服务器地址（与 launch_right_server.sh 中 --flask_url 对应）
        SERVER_URL: str = "http://127.0.0.2:5000/"

        # 速度→位姿 积分节点（policy_to_pose.py）的 HTTP 地址。
        # 设为非空时，eval/在线训练的 step() 会把策略动作作为"速度"发给该节点，
        # 由它 100Hz 积分成位置发布给控制器（与 demo 采集的 mouse_to_pose.py 路径一致）。
        # 这样不再依赖 action_scale 的位置缩放，动作语义与 demo 完全一致。
        # 若想回退到原来的"位置增量"控制，把这里改成 None 即可。
        POLICY_TO_POSE_URL: str = "http://127.0.0.1:5001/"

        # RealSense 相机配置
        # serial_number: 用 RealSense Viewer 查看你的相机序列号
        # dim: 相机分辨率
        # exposure: 曝光值（根据环境光照调整）
        REALSENSE_CAMERAS = {
            "wrist_1": {
                "serial_number": "409122272959",   # ← 改成你的腕部相机序列号
                "dim": (1280, 720),
                "exposure": 10500,
            },
            "side_policy_256": {
                "serial_number": "254922300335",   # ← 改成你的侧面相机序列号
                "dim": (1280, 720),
                "exposure": 13000,
            },
            "side_classifier": {
                "serial_number": "254922300335",   # ← 和 side_policy_256 同一个相机
                "dim": (1280, 720),
                "exposure": 13000,
            },
        }

        # 图像裁剪（根据实际画面调整，lambda 输入是 HxWx3 numpy 数组）
        IMAGE_CROP = {
            "wrist_1": lambda img: img,
            "side_policy_256": lambda img: img,
            "side_classifier": lambda img: img,
        }
        # ----- 硬件相关配置到此结束 -----

        # 以下从 yaml 自动填充
        TARGET_POSE = np.array(tcfg["target_pose"], dtype=np.float64)
        RESET_POSE = np.array(tcfg["reset_pose"], dtype=np.float64)
        ACTION_SCALE = np.array(tcfg["action_scale"], dtype=np.float64)
        RANDOM_RESET = tcfg.get("random_reset", True)
        RANDOM_XY_RANGE = tcfg.get("random_xy_range", 0.02)
        RANDOM_RZ_RANGE = tcfg.get("random_rz_range", 0.03)
        ABS_POSE_LIMIT_HIGH = np.array(tcfg["abs_pose_limit_high"], dtype=np.float64)
        ABS_POSE_LIMIT_LOW = np.array(tcfg["abs_pose_limit_low"], dtype=np.float64)
        REWARD_THRESHOLD = np.array(
            tcfg.get("reward_threshold", [0.05, 0.05, 0.05, 0.1, 0.1, 0.1]),
            dtype=np.float64,
        )
        MAX_EPISODE_LENGTH = tcfg.get("max_episode_length", 100)
        DISPLAY_IMAGE = True

        COMPLIANCE_PARAM = {
            "translational_stiffness": 2000,
            "translational_damping": 89,
            "rotational_stiffness": 150,
            "rotational_damping": 7,
            "translational_Ki": 0,
            "translational_clip_x": 0.008,
            "translational_clip_y": 0.005,
            "translational_clip_z": 0.005,
            "translational_clip_neg_x": 0.008,
            "translational_clip_neg_y": 0.005,
            "translational_clip_neg_z": 0.005,
            "rotational_clip_x": 0.02,
            "rotational_clip_y": 0.02,
            "rotational_clip_z": 0.02,
            "rotational_clip_neg_x": 0.02,
            "rotational_clip_neg_y": 0.02,
            "rotational_clip_neg_z": 0.02,
            "rotational_Ki": 0,
        }
        PRECISION_PARAM = {
            "translational_stiffness": 2000,
            "translational_damping": 89,
            "rotational_stiffness": 150,
            "rotational_damping": 7,
            "translational_Ki": 0.0,
            "translational_clip_x": 0.01,
            "translational_clip_y": 0.01,
            "translational_clip_z": 0.01,
            "translational_clip_neg_x": 0.01,
            "translational_clip_neg_y": 0.01,
            "translational_clip_neg_z": 0.01,
            "rotational_clip_x": 0.03,
            "rotational_clip_y": 0.03,
            "rotational_clip_z": 0.03,
            "rotational_clip_neg_x": 0.03,
            "rotational_clip_neg_y": 0.03,
            "rotational_clip_neg_z": 0.03,
            "rotational_Ki": 0.0,
        }

    return DynEnvConfig()


# ============================================================
# TrainConfig（通用，object_type 通过 FLAGS 传入）
# ============================================================
class TrainConfig(DefaultTrainingConfig):
    image_keys = ["side_policy_256", "wrist_1"]
    classifier_keys = ["side_classifier"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    buffer_period = 1000
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"
    reward_neg = -0.05

    # ---- 需要你修改的路径 ----
    octo_path = "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/octo-small"  # ← 改成你服务器上 Octo 模型的路径

    def __init__(self, object_type: str = "can"):
        self.object_type = object_type
        tcfg = _load_task_yaml(object_type)
        self.discount = tcfg.get("discount", 0.98)
        self.task_desc = tcfg.get("task_desc", f"Pick up the {object_type}")
        self.reward_neg = tcfg.get("reward_neg", -0.05)

    def get_environment(self, fake_env=False, save_video=False, classifier=False,
                        stack_obs_num=1, object_type=None):
        """创建真机环境，自动根据 object_type 加载配置"""
        ot = object_type or self.object_type
        env_config = make_env_config(ot)
        env = GeneralPickEnv(fake_env=fake_env, save_video=save_video, config=env_config)
        if not fake_env:
            env = SpacemouseIntervention(env)
        #env = RelativeFrame(env, include_relative_pose=False)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=stack_obs_num, act_exec_horizon=None)
        if classifier:
            classifier_ckpt_path = os.path.join(
                get_data_dir(ot, "classifier_ckpt"))
            if os.path.exists(classifier_ckpt_path) and os.listdir(classifier_ckpt_path):
                clf = load_classifier_func(
                    key=jax.random.PRNGKey(0),
                    sample=env.observation_space.sample(),
                    image_keys=self.classifier_keys,
                    checkpoint_path=classifier_ckpt_path,
                )

                # Pick-and-place 稀疏奖励（0/1）：
                # 成功 = 分类器置信 > 0.9（物体在盘子里）+ 夹爪全开 > 0.9（已释放）
                # 采集分类器数据时，应在"物体在盘子里、夹爪张开"的状态下按空格标成功。

                def reward_func(obs):
                    def sigmoid(x):
                        return 1 / (1 + jnp.exp(-x))
                    if (sigmoid(clf(obs)[0]) > 0.9
                            and env.curr_gripper_pos > 0.9):
                        return 1.0
                    else:
                        return 0.0

                env = MultiCameraBinaryRewardClassifierWrapper(env, reward_func)
            else:
                print(f"[WARN] 分类器 checkpoint 未找到: {classifier_ckpt_path}，跳过奖励分类器")
        env = GripperPenaltyWrapper(env, penalty=-0.2)
        return env
