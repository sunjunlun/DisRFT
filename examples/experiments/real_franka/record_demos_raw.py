"""
record_demos_raw.py -- 采集原始示教数据（不含 Octo 编码）
========================================================
在 Ubuntu PC 上运行，无需安装 octo / tensorflow。
采集完成后将 demo_raw/ 目录传到 GPU 服务器，
用 encode_demos.py 统一编码。

用法 (在 examples/ 目录下运行):
    python experiments/real_franka/record_demos_raw.py \
        --object_type=can --successes_needed=30

数据保存到 experiments/real_franka/data/<object_type>/demo_raw/
每个成功 episode 单独一个 pkl 文件。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import copy
import datetime
import pickle as pkl
import time

import numpy as np
from absl import app, flags
from tqdm import tqdm

from experiments.real_franka.config import TrainConfig, get_data_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "can", "目标物体名称")
flags.DEFINE_integer("successes_needed", 30, "需要采集的成功 episode 数量")
flags.DEFINE_float("reward_scale", 1.0, "奖励缩放")
flags.DEFINE_float("reward_bias", 0.0, "奖励偏置")


def main(_):
    config = TrainConfig(object_type=FLAGS.object_type)
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=True, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )

    obs, info = env.reset()
    print(f"环境已初始化，目标物体: {FLAGS.object_type}")
    print(f"任务描述: {config.task_desc}")
    print(f"obs keys: {obs.keys()}")
    print("[INFO] 原始采集模式：不加载 Octo，每个 episode 零等待")

    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc=f"录制 raw demo [{FLAGS.object_type}]")
    trajectory = []
    returns = 0
    prev_action = np.zeros(env.action_space.shape, dtype=np.float32)

    save_dir = get_data_dir(FLAGS.object_type, "demo_raw")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    while success_count < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        next_obs, rew, done, truncated, info = env.step(actions)
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]
        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                prev_action=prev_action.copy(),
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)
        prev_action = actions.copy()
        pbar.set_description(f"Return: {returns:.2f}")

        obs = next_obs
        if done:
            if info["succeed"]:
                # 保存单条成功轨迹（不编码，不计算 mc_returns）
                ep_idx = success_count + 1
                file_name = os.path.join(
                    save_dir,
                    f"{FLAGS.object_type}_ep{ep_idx:04d}_{uuid}.pkl",
                )
                with open(file_name, "wb") as f:
                    pkl.dump(trajectory, f)
                print(f"\n  [OK] episode {ep_idx} 保存到 {file_name}"
                      f" ({len(trajectory)} steps)")
                success_count += 1
                pbar.update(1)
            else:
                print(f"\n  [FAIL] episode 失败，丢弃 ({len(trajectory)} steps)")
            trajectory = []
            returns = 0
            prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, info = env.reset()
            time.sleep(2.0)

    print(f"\n采集完成! 共 {success_needed} 条成功 demo")
    print(f"保存目录: {save_dir}")
    print(f"下一步: 将 demo_raw/ 目录传到 GPU 服务器，运行 encode_demos.py 编码")


if __name__ == "__main__":
    app.run(main)
