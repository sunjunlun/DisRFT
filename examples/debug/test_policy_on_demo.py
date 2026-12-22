#!/usr/bin/env python3
"""测试：用训练好的策略预测 demo 观测的动作，对比 demo 真实动作"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pickle as pkl
import numpy as np
import jax
import jax.numpy as jnp
from flax.training import checkpoints
from octo.model.octo_model import OctoModel
from serl_launcher.utils.launcher import make_conrft_octo_cp_pixel_agent_single_arm
from experiments.real_franka.config import TrainConfig, get_data_dir, get_checkpoint_dir

object_type = "tomato"
config = TrainConfig(object_type=object_type)
#checkpoint_path = get_checkpoint_dir(object_type)
checkpoint_path = '/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/checkpoints/tomato-35-q0'

# 1. 创建 agent
octo_model = OctoModel.load_pretrained(config.octo_path)
tasks = octo_model.create_tasks(texts=[config.task_desc])

env = config.get_environment(fake_env=True, save_video=False, classifier=False, stack_obs_num=2, object_type=object_type)

agent = make_conrft_octo_cp_pixel_agent_single_arm(
    seed=36,
    sample_obs=env.observation_space.sample(),
    sample_action=env.action_space.sample(),
    sample_tasks=tasks,
    octo_model=octo_model,
    image_keys=config.image_keys,
    encoder_type=config.encoder_type,
    discount=config.discount,
    q_weight=0.1, bc_weight=1.0, smooth_weight=0.01,
    use_divl=True, v_min=0,
)

devices = jax.local_devices()
sharding = jax.sharding.PositionalSharding(devices)
agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())

# 2. 加载 checkpoint
ckpt = checkpoints.restore_checkpoint(checkpoint_path, agent.state, step=80000)
agent = agent.replace(state=ckpt)
print("checkpoint 加载完成")

# 3. 加载 demo 数据
# ------------------------------------------------------------------ #
# demo_dir = get_data_dir(object_type, "demo_data")
# import glob
# demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
# print(f"demo 文件数: {len(demo_files)}")
# 改为自己测试的demo路径
demo_dir = "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/tomato/demo_data_test"
import glob
demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))
print(f"demo 文件数: {len(demo_files)}")
# ------------------------------------------------------------------ #

with open(demo_files[0], "rb") as f:
    transitions = pkl.load(f)

# 4. 用预计算 embedding 测试（模拟训练时的路径）
print("\n===== 对比：策略输出 vs demo 真实动作 =====")
rng = jax.random.PRNGKey(0)
for idx in [0, 50, 100, 150, len(transitions)-1]:
    if idx >= len(transitions):
        continue
    t = transitions[idx]
    obs = jax.tree_map(lambda x: jnp.asarray(x), t["observations"])
    demo_action = t["actions"]

    rng, key = jax.random.split(rng)
    pred_actions, _ = agent.sample_actions(
        observations=jax.device_put(obs),
        tasks=jax.device_put(tasks),
        seed=key,
    )
    pred_actions = np.asarray(jax.device_get(pred_actions))

    diff = np.abs(pred_actions - demo_action)
    print(f"\n--- transition[{idx}] ---")
    print(f"  demo action:   {np.round(demo_action, 4)}")
    print(f"  policy output: {np.round(pred_actions, 4)}")
    print(f"  abs diff:      {np.round(diff, 4)}")
    print(f"  max diff:      {diff.max():.4f}")