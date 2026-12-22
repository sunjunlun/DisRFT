"""
采集奖励分类器训练数据
========================
用法 (在 examples/ 目录下运行):
    python experiments/real_franka/record_classifier_data.py \
        --object_type=can --successes_needed=200

操作说明:
    - 机器人会持续运行，默认所有帧标记为"失败"
    - 按住空格键时的帧标记为"成功"
    - 采集够指定数量的成功帧后自动结束
    - 数据保存到 experiments/real_franka/data/<object_type>/classifier_data/
"""
import sys
import os

# 确保 examples/ 在 Python 路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import copy
import datetime
import pickle as pkl

import numpy as np
from absl import app, flags
from pynput import keyboard
from tqdm import tqdm

from experiments.real_franka.config import TrainConfig, get_data_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "can", "目标物体名称，对应 task_configs/<name>.yaml")
flags.DEFINE_integer("successes_needed", 200, "需要采集的成功帧数量")

success_key = False


def on_press(key):
    global success_key
    try:
        if str(key) == "Key.space":
            success_key = True
    except AttributeError:
        pass


def main(_):
    global success_key
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    config = TrainConfig(object_type=FLAGS.object_type)
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=False, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )

    obs, _ = env.reset()
    successes = []
    failures = []
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc=f"采集分类器数据 [{FLAGS.object_type}]")

    while len(successes) < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        next_obs, rew, done, truncated, info = env.step(actions)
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
            )
        )
        obs = next_obs
        if success_key:
            successes.append(transition)
            pbar.update(1)
            success_key = False
        else:
            failures.append(transition)

        if done or truncated:
            obs, _ = env.reset()

    # 保存到按 object_type 隔离的目录
    save_dir = get_data_dir(FLAGS.object_type, "classifier_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    success_file = os.path.join(
        save_dir, f"{FLAGS.object_type}_{success_needed}_success_images_{uuid}.pkl"
    )
    with open(success_file, "wb") as f:
        pkl.dump(successes, f)
        print(f"保存 {success_needed} 条成功数据到 {success_file}")

    failure_file = os.path.join(
        save_dir, f"{FLAGS.object_type}_failure_images_{uuid}.pkl"
    )
    with open(failure_file, "wb") as f:
        pkl.dump(failures, f)
        print(f"保存 {len(failures)} 条失败数据到 {failure_file}")


if __name__ == "__main__":
    app.run(main)
