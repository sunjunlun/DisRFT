"""
模型无关的 PKL demo 数据加载器，用于监督微调 (SFT)。
可被 train_octo_sft.py 及未来其他模型的微调脚本复用。

PKL 文件格式（由 record_demos.py / record_demos_octo.py 产生）：
  - list of transitions，所有 episode 混合存放
  - 每个 transition: {observations, actions, next_observations,
                       rewards, masks, dones, infos, mc_returns,
                       embeddings, next_embeddings}
  - observations 已经过 ChunkingWrapper(obs_horizon=2) 处理：
      side_policy_256 : (2, 256, 256, 3)  uint8
      wrist_1         : (2, 128, 128, 3)  uint8
      state           : (2, 19)           float32
  - actions          : (7,)  float32，仿真动作，范围大致 [-1, 1]
  - dones            : bool  True = episode 结束（可连续多步）
"""

import pickle
import numpy as np
from typing import Dict, List, Optional, Tuple


class PKLDemoLoader:
    """
    从 ConRFT 格式的 PKL demo 文件中加载数据，构建适合 SFT 训练的 batch。

    Episode 边界检测规则
    --------------------
    data[i-1]['dones'] == True  AND  data[i]['dones'] == False
    → i 是新 episode 的第一步。

    Window 有效性规则
    ------------------
    窗口 [start, start+action_horizon) 中不能包含新 episode 的起始步
    （即不能跨越 episode 边界）。单步窗口 (action_horizon=1) 则无额外限制。
    """

    def __init__(self, pkl_path: str, action_horizon: int = 1):
        """
        Args:
            pkl_path      : PKL demo 文件绝对或相对路径。
            action_horizon: 动作序列长度，应与目标模型的 action_horizon 一致。
                            设为 1 表示单步预测（最简单情形）。
        """
        self.action_horizon = action_horizon
        self.data = self._load(pkl_path)

        # 找到每个 episode 的起始 index
        self._episode_starts: List[int] = self._find_episode_starts()
        self._boundary_set: set = set(self._episode_starts)

        # 构建有效训练窗口
        self.windows: List[int] = self._build_windows()

        # 计算动作统计（全量 transitions）
        self.action_mean, self.action_std = self._compute_action_stats()

        print(
            f"[PKLDemoLoader] 加载 {len(self.data)} 条 transition，"
            f"共 {len(self._episode_starts)} 个 episode，"
            f"构建 {len(self.windows)} 个有效训练窗口。"
        )
        print(f"  action_horizon = {action_horizon}")
        print(f"  动作均值: {np.round(self.action_mean, 4)}")
        print(f"  动作标准差: {np.round(self.action_std, 4)}")

    # ── 内部初始化方法 ────────────────────────────────────────────────────────

    def _load(self, pkl_path: str) -> list:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    def _find_episode_starts(self) -> List[int]:
        """
        返回每个 episode 第一步的 index 列表（含 index 0）。

        边界判断：data[i-1].dones == True  AND  data[i].dones == False
        """
        starts = [0]
        for i in range(1, len(self.data)):
            if self.data[i - 1]["dones"] and not self.data[i]["dones"]:
                starts.append(i)
        return starts

    def _build_windows(self) -> List[int]:
        """
        返回所有合法 window 起始 index 的列表。

        合法条件：window [start, start+action_horizon) 内不包含新 episode 起始步。
        即：对所有 j in [1, action_horizon)，(start + j) 不在 _boundary_set 中。
        """
        windows = []
        max_start = len(self.data) - self.action_horizon
        for i in range(max_start + 1):
            valid = all(
                (i + j) not in self._boundary_set
                for j in range(1, self.action_horizon)
            )
            if valid:
                windows.append(i)
        return windows

    def _compute_action_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """计算所有 transition 的动作均值和标准差（防止 std=0）。"""
        actions = np.stack(
            [t["actions"] for t in self.data], axis=0
        )  # (N, action_dim)
        mean = actions.mean(axis=0).astype(np.float32)
        std  = actions.std(axis=0).astype(np.float32)
        std  = np.where(std < 1e-6, 1.0, std)   # 避免除零
        return mean, std

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        """将仿真动作归一化到 (mean=0, std=1)。"""
        return ((action - self.action_mean) / self.action_std).astype(np.float32)

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        """将归一化动作反归一化回仿真空间。"""
        return (action * self.action_std + self.action_mean).astype(np.float32)

    def get_dataset_statistics(self) -> Dict:
        """
        返回 Octo 格式的动作统计字典。
        微调完成后保存到 checkpoint，评估时用于反归一化。

        Octo sample_actions 的 unnormalization_statistics 需要：
            {"mean": np.ndarray, "std": np.ndarray, "mask": np.ndarray}
        """
        action_dim = len(self.action_mean)
        return {
            "action": {
                "mean": self.action_mean,
                "std":  self.action_std,
                # mask=True 表示该维度需要做反归一化
                "mask": np.ones(action_dim, dtype=bool),
            }
        }

    def sample_batch(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """
        随机采样一个 batch，返回符合 Octo 训练接口的 dict。

        返回格式
        ---------
        {
          "observation": {
              "image_primary"    : (B, 1, 256, 256, 3)  uint8
              "image_wrist"      : (B, 1, 128, 128, 3)  uint8
              "timestep_pad_mask": (B, 1)                bool
          },
          "action"         : (B, 1, action_horizon, 7)  float32，已归一化
          "action_pad_mask": (B, action_horizon)         bool
        }

        Notes
        -----
        - 微调时使用 window_size=1（只取当前帧），与 Octo 官方 head_only 微调一致。
          推理时 ChunkingWrapper 仍然提供 window_size=2 的上下文，互不影响。
        - Octo action head 的 loss 要求 action 为 4 维 (B, W, H, A)，
          W=1 表示单步监督。
        - action 已归一化（mean=0, std=1）
        """
        if rng is None:
            rng = np.random.default_rng()
        if len(self.windows) == 0:
            raise RuntimeError("没有有效的训练窗口，请检查 demo 文件。")

        chosen = rng.choice(len(self.windows), size=batch_size, replace=True)
        starts = [self.windows[idx] for idx in chosen]

        imgs_primary = []
        imgs_wrist   = []
        act_seqs     = []

        for s in starts:
            obs = self.data[s]["observations"]

            # 只取最后一帧（当前帧），使 window_size=1
            # obs["side_policy_256"] shape: (T, 256, 256, 3)，取 [-1:] 保留维度
            imgs_primary.append(obs["side_policy_256"][-1:])   # (1, 256, 256, 3)
            imgs_wrist.append(obs["wrist_1"][-1:])             # (1, 128, 128, 3)

            # 取 action_horizon 步的动作序列，并加 window 维度 → (1, action_horizon, 7)
            act_seq = np.stack(
                [self.normalize_action(self.data[s + j]["actions"])
                 for j in range(self.action_horizon)],
                axis=0,
            )  # (action_horizon, 7)
            act_seqs.append(act_seq[None])  # (1, action_horizon, 7)

        imgs_primary = np.stack(imgs_primary, axis=0)   # (B, 1, 256, 256, 3)
        imgs_wrist   = np.stack(imgs_wrist,   axis=0)   # (B, 1, 128, 128, 3)
        actions      = np.stack(act_seqs,     axis=0)   # (B, 1, action_horizon, 7)

        return {
            "observation": {
                "image_primary":     imgs_primary,
                "image_wrist":       imgs_wrist,
                "timestep_pad_mask": np.ones((batch_size, 1), dtype=bool),  # (B, 1)
            },
            "action":          actions,
            "action_pad_mask": np.ones_like(actions, dtype=bool),  # 必须与 action 同形状 (B,1,H,A)
        }
