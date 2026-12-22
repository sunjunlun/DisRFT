"""
baselines/common.py — Octo / CrossFormer baseline 公共工具
==========================================================
功能:
  1. 从 raw demo pkl 目录加载数据
  2. 将堆叠观测 (stack_obs_num=2) 拆解为 (window_size, ...) 格式
  3. 计算动作归一化统计量 (mean / std / mask)
  4. 创建训练 batch（适配 Octo / CrossFormer 的输入格式）
  5. 任务文本描述（从 task_configs/*.yaml 读取）

注意:
  - 不依赖 RLDS/TFDS，直接从 pkl 创建 batch
  - 不修改任何原始 ConRFT 代码
"""

import glob
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


# ============================================================
# 1. 加载 demo 数据
# ============================================================

def load_demos_from_dir(demo_dir: str) -> List[List[dict]]:
    """
    加载一个目录下所有 .pkl demo 文件。
    每个 pkl 是一条轨迹（list of transitions）。

    返回: list of trajectories, 每条轨迹是 list of transition dicts
         每个 transition: {observations, actions, next_observations, rewards, masks, dones}
    """
    pkl_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
    if not pkl_files:
        raise FileNotFoundError(f"在 {demo_dir} 下没有找到 .pkl 文件")
    trajectories = []
    for f in pkl_files:
        with open(f, "rb") as fp:
            traj = pickle.load(fp)
        if isinstance(traj, list):
            trajectories.append(traj)
        else:
            print(f"[WARN] 跳过非列表格式的 pkl: {f}")
    print(f"已加载 {len(trajectories)} 条轨迹，"
          f"共 {sum(len(t) for t in trajectories)} 个 transition "
          f"（来自 {demo_dir}）")
    return trajectories


def load_task_config(object_type: str, config_dir: str = None) -> dict:
    """
    加载 task_configs/<object_type>.yaml

    参数:
        object_type: 如 'tomato', 'can'
        config_dir: yaml 所在目录，默认为 real_franka/task_configs/
    返回:
        dict，包含 task_desc, action_scale, max_episode_length 等
    """
    if config_dir is None:
        config_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "task_configs")
    yaml_path = os.path.join(config_dir, f"{object_type}.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"找不到任务配置: {yaml_path}")
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ============================================================
# 2. 观测转换 — 堆叠 → (window_size, ...) 格式
# ============================================================

def _unstack_obs(obs: dict, window_size: int = 2) -> dict:
    """
    将 ConRFT 的堆叠观测拆解。
    输入: obs = {
        "state": (stack, 19) float32,
        "side_policy_256": (stack, 256, 256, 3) uint8,
        "wrist_1": (stack, 128, 128, 3) uint8,
        "side_classifier": (stack, 128, 128, 3) uint8,  # 不用
    }
    输出: 只取最近 window_size 帧
    """
    result = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray) and v.ndim >= 2:
            # v.shape[0] 是堆叠帧数
            stack = v.shape[0]
            if stack >= window_size:
                result[k] = v[-window_size:]  # 取最新的 window_size 帧
            else:
                result[k] = v
        else:
            result[k] = v
    return result


def obs_to_octo_format(obs: dict, window_size: int = 1) -> dict:
    """
    将一个 transition 的观测转换为 Octo 模型期望的格式。

    Octo 期望:
      observation = {
          "image_primary": (window_size, H, W, 3) uint8,  ← side_policy_256
          "image_wrist":   (window_size, H, W, 3) uint8,  ← wrist_1
          "proprio":       (window_size, D) float32,       ← state
          "timestep_pad_mask": (window_size,) bool
      }
    """
    unstacked = _unstack_obs(obs, window_size)

    result = {
        "image_primary": unstacked["side_policy_256"].astype(np.uint8),
        "timestep_pad_mask": np.ones(window_size, dtype=bool),
        "pad_mask_dict": {
            "image_primary": np.ones(window_size, dtype=bool),
        },
    }

    # wrist 相机（可选，有就加）
    if "wrist_1" in unstacked:
        result["image_wrist"] = unstacked["wrist_1"].astype(np.uint8)
        result["pad_mask_dict"]["image_wrist"] = np.ones(window_size, dtype=bool)

    # proprio（可选，有就加）
    if "state" in unstacked:
        result["proprio"] = unstacked["state"].astype(np.float32)
        result["pad_mask_dict"]["proprio"] = np.ones(window_size, dtype=bool)

    return result


def obs_to_crossformer_format(obs: dict, window_size: int = 1) -> dict:
    """
    将一个 transition 的观测转换为 CrossFormer 模型期望的格式。

    CrossFormer 期望:
      observation = {
          "image_primary":     (window_size, H, W, 3) uint8,  ← side_policy_256
          "image_left_wrist":  (window_size, H, W, 3) uint8,  ← wrist_1
          "proprio_single_arm": (window_size, D) float32,     ← state
          "timestep_pad_mask": (window_size,) bool
      }
    """
    unstacked = _unstack_obs(obs, window_size)

    result = {
        "image_primary": unstacked["side_policy_256"].astype(np.uint8),
        "timestep_pad_mask": np.ones(window_size, dtype=bool),
        "pad_mask_dict": {
            "image_primary": np.ones(window_size, dtype=bool),
        },
    }

    if "wrist_1" in unstacked:
        result["image_left_wrist"] = unstacked["wrist_1"].astype(np.uint8)
        result["pad_mask_dict"]["image_left_wrist"] = np.ones(window_size, dtype=bool)

    if "state" in unstacked:
        result["proprio_single_arm"] = unstacked["state"].astype(np.float32)
        result["pad_mask_dict"]["proprio_single_arm"] = np.ones(window_size, dtype=bool)

    return result


# ============================================================
# 3. 动作归一化统计量
# ============================================================

def compute_action_stats(trajectories: List[List[dict]],
                         normalization_mask: Optional[List[bool]] = None,
                         ) -> dict:
    """
    从所有 demo 轨迹中计算动作的归一化统计量。

    返回:
        {
            "mean": (action_dim,) float32,
            "std":  (action_dim,) float32,
            "mask": (action_dim,) bool,   # True=需要归一化, False=保持原值(如夹爪)
            "min":  (action_dim,),
            "max":  (action_dim,),
            "p01":  (action_dim,),
            "p99":  (action_dim,),
        }
    """
    all_actions = []
    for traj in trajectories:
        for t in traj:
            all_actions.append(t["actions"])
    all_actions = np.array(all_actions, dtype=np.float32)  # (N, action_dim)

    action_dim = all_actions.shape[1]
    if normalization_mask is None:
        # 默认: 前 6 维（速度）归一化，第 7 维（夹爪）不归一化
        normalization_mask = [True] * min(6, action_dim) + [False] * max(0, action_dim - 6)

    stats = {
        "mean": np.mean(all_actions, axis=0),
        "std": np.std(all_actions, axis=0) + 1e-8,
        "mask": np.array(normalization_mask, dtype=bool),
        "min": np.min(all_actions, axis=0),
        "max": np.max(all_actions, axis=0),
        "p01": np.percentile(all_actions, 1, axis=0).astype(np.float32),
        "p99": np.percentile(all_actions, 99, axis=0).astype(np.float32),
    }
    return stats


def normalize_action(action: np.ndarray, stats: dict) -> np.ndarray:
    """将动作归一化: (action - mean) / std，只对 mask=True 的维度操作"""
    normed = action.copy()
    mask = stats["mask"]
    normed[..., mask] = (action[..., mask] - stats["mean"][mask]) / stats["std"][mask]
    return normed


def unnormalize_action(normed_action: np.ndarray, stats: dict) -> np.ndarray:
    """反归一化: action = normed * std + mean，只对 mask=True 的维度操作"""
    action = normed_action.copy()
    mask = stats["mask"]
    action[..., mask] = normed_action[..., mask] * stats["std"][mask] + stats["mean"][mask]
    return action


# ============================================================
# 4. 创建训练 batch
# ============================================================

def create_train_dataset(
    trajectories: List[List[dict]],
    action_stats: dict,
    model_type: str = "octo",   # "octo" 或 "crossformer"
    window_size: int = 1,
    action_horizon: int = 4,
) -> List[dict]:
    """
    将所有 demo 轨迹转换为训练样本列表。

    每个样本:
    {
        "observation": { ... },      # Octo/CrossFormer 格式
        "task": {},                   # 占位，由模型的 create_tasks 在 batch 组装时填充
        "action": (window_size, action_horizon, action_dim) float32  # 归一化后
        "action_pad_mask": (window_size, action_horizon, action_dim) bool
    }
    """
    obs_fn = obs_to_octo_format if model_type == "octo" else obs_to_crossformer_format
    action_dim = trajectories[0][0]["actions"].shape[0]

    samples = []
    for traj in trajectories:
        T = len(traj)
        for t in range(T):
            obs = traj[t]["observations"]
            obs_converted = obs_fn(obs, window_size=window_size)

            # 收集 action chunk: 从 t 开始的 action_horizon 个动作
            action_chunk = []
            action_mask = []
            for h in range(action_horizon):
                idx = t + h
                if idx < T:
                    a = normalize_action(traj[idx]["actions"], action_stats)
                    action_chunk.append(a)
                    action_mask.append(np.ones(action_dim, dtype=bool))
                else:
                    # 超出轨迹末尾：用零填充 + mask=False
                    action_chunk.append(np.zeros(action_dim, dtype=np.float32))
                    action_mask.append(np.zeros(action_dim, dtype=bool))

            action_chunk = np.array(action_chunk, dtype=np.float32)  # (action_horizon, action_dim)
            action_mask = np.array(action_mask, dtype=bool)          # (action_horizon, action_dim)

            # 添加 window 维度: (1, action_horizon, action_dim)
            action_chunk = action_chunk[np.newaxis]  # (1, H, D)
            action_mask = action_mask[np.newaxis]     # (1, H, D)

            samples.append({
                "observation": obs_converted,
                "action": action_chunk,
                "action_pad_mask": action_mask,
            })

    print(f"已生成 {len(samples)} 个训练样本 "
          f"(model={model_type}, window={window_size}, horizon={action_horizon})")
    return samples


def batch_samples(samples: List[dict], batch_size: int,
                  shuffle: bool = True, rng: np.random.Generator = None,
                  ) -> List[dict]:
    """
    将样本列表拆分为 batch（每个 batch 是 stacked dict）。

    返回 list of batched dicts，可直接喂入 Octo/CrossFormer 训练。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(samples)
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)

    batches = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_indices = indices[start:end]
        batch_samples_list = [samples[i] for i in batch_indices]

        # 递归 stack
        batch = _stack_dicts(batch_samples_list)
        batches.append(batch)

    return batches


def _stack_dicts(dicts: List[dict]) -> dict:
    """递归地将 list of dicts 堆叠为 dict of batched arrays"""
    result = {}
    keys = dicts[0].keys()
    for k in keys:
        vals = [d[k] for d in dicts]
        if isinstance(vals[0], dict):
            result[k] = _stack_dicts(vals)
        elif isinstance(vals[0], np.ndarray):
            result[k] = np.stack(vals, axis=0)
        else:
            result[k] = vals
    return result


# ============================================================
# 5. 实时推理时的观测转换 (serve.py 用)
# ============================================================

def live_obs_to_octo(obs: dict) -> dict:
    """
    将机器人实时观测（来自 robot_client /query 请求）转为 Octo 推理格式。

    输入: obs = {
        "state": (2, 19) float32,  # ChunkingWrapper 堆叠
        "side_policy_256": (2, 256, 256, 3) uint8,
        "wrist_1": (2, 128, 128, 3) uint8,
        "side_classifier": (2, 128, 128, 3) uint8,
    }

    输出: Octo sample_actions 格式（带 batch 维度）
    {
        "image_primary": (1, window_size, 256, 256, 3) uint8,
        "image_wrist":   (1, window_size, 128, 128, 3) uint8,
        "proprio":       (1, window_size, 19) float32,
        "timestep_pad_mask": (1, window_size) bool,
        "pad_mask_dict": { ... }
    }
    """
    # 只用最新 1 帧（window_size=1 是微调时的设定）
    result = {
        "image_primary": obs["side_policy_256"][-1:].astype(np.uint8),     # (1, H, W, 3)
        "timestep_pad_mask": np.ones(1, dtype=bool),
        "pad_mask_dict": {
            "image_primary": np.ones(1, dtype=bool),
        },
    }

    if "wrist_1" in obs:
        result["image_wrist"] = obs["wrist_1"][-1:].astype(np.uint8)
        result["pad_mask_dict"]["image_wrist"] = np.ones(1, dtype=bool)

    if "state" in obs:
        result["proprio"] = obs["state"][-1:].astype(np.float32)
        result["pad_mask_dict"]["proprio"] = np.ones(1, dtype=bool)

    # 添加 batch 维度 (1, ...)
    def _add_batch(x):
        if isinstance(x, np.ndarray):
            return x[np.newaxis]
        elif isinstance(x, dict):
            return {k: _add_batch(v) for k, v in x.items()}
        return x

    return _add_batch(result)


def live_obs_to_crossformer(obs: dict) -> dict:
    """
    将机器人实时观测转为 CrossFormer 推理格式。

    与 Octo 类似，但 key 名不同:
      image_primary, image_left_wrist, proprio_single_arm
    """
    result = {
        "image_primary": obs["side_policy_256"][-1:].astype(np.uint8),
        "timestep_pad_mask": np.ones(1, dtype=bool),
        "pad_mask_dict": {
            "image_primary": np.ones(1, dtype=bool),
        },
    }

    if "wrist_1" in obs:
        result["image_left_wrist"] = obs["wrist_1"][-1:].astype(np.uint8)
        result["pad_mask_dict"]["image_left_wrist"] = np.ones(1, dtype=bool)

    if "state" in obs:
        result["proprio_single_arm"] = obs["state"][-1:].astype(np.float32)
        result["pad_mask_dict"]["proprio_single_arm"] = np.ones(1, dtype=bool)

    def _add_batch(x):
        if isinstance(x, np.ndarray):
            return x[np.newaxis]
        elif isinstance(x, dict):
            return {k: _add_batch(v) for k, v in x.items()}
        return x

    return _add_batch(result)
