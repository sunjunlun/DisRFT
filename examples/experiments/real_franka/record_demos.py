"""
录制人工示教数据
========================
用法 (在 examples/ 目录下运行):
    python experiments/real_franka/record_demos.py \
        --object_type=can --successes_needed=30

操作说明:
    - 用 SpaceMouse 操控机器人完成任务
    - 奖励分类器自动判断是否成功
    - 成功的 episode 自动保存，失败的丢弃
    - 采集够指定数量后自动结束
    - 数据保存到 experiments/real_franka/data/<object_type>/demo_data/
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
from data_util import (
    add_mc_returns_to_trajectory,
    add_embeddings_to_trajectory,
    add_next_embeddings_to_trajectory,
)
from octo.model.octo_model import OctoModel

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

    model = OctoModel.load_pretrained(config.octo_path)
    tasks = model.create_tasks(texts=[config.task_desc])

    obs, info = env.reset()
    print(f"环境已初始化，目标物体: {FLAGS.object_type}")
    print(f"任务描述: {config.task_desc}")
    print(f"obs keys: {obs.keys()}")

    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc=f"录制 demo [{FLAGS.object_type}]")
    trajectory = []
    returns = 0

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
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)
        pbar.set_description(f"Return: {returns:.2f}")

        obs = next_obs
        if done:
            if info["succeed"]:
                trajectory = add_mc_returns_to_trajectory(
                    trajectory, config.discount, FLAGS.reward_scale,
                    FLAGS.reward_bias, config.reward_neg, is_sparse_reward=True,
                )
                trajectory = add_embeddings_to_trajectory(
                    trajectory, model, tasks=tasks,
                )
                trajectory = add_next_embeddings_to_trajectory(trajectory)
                for t in trajectory:
                    transitions.append(copy.deepcopy(t))
                success_count += 1
                pbar.update(1)
            trajectory = []
            returns = 0
            obs, info = env.reset()
            time.sleep(2.0)

    # 保存到按 object_type 隔离的目录
    save_dir = get_data_dir(FLAGS.object_type, "demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = os.path.join(
        save_dir, f"{FLAGS.object_type}_{success_needed}_demos_{uuid}.pkl"
    )
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"保存 {success_needed} 条 demo 到 {file_name}")


if __name__ == "__main__":
    app.run(main)
