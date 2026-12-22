#!/usr/bin/env python3
"""检查策略在抓取/释放时刻的夹爪输出"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pickle as pkl, glob
import numpy as np
import jax, jax.numpy as jnp
from flax.training import checkpoints
from octo.model.octo_model import OctoModel
from serl_launcher.utils.launcher import make_conrft_octo_cp_pixel_agent_single_arm
from experiments.real_franka.config import TrainConfig, get_data_dir, get_checkpoint_dir

object_type = "tomato"
config = TrainConfig(object_type=object_type)
ckpt_path = get_checkpoint_dir(object_type)

octo_model = OctoModel.load_pretrained(config.octo_path)
tasks = octo_model.create_tasks(texts=[config.task_desc])
env = config.get_environment(fake_env=True, save_video=False, classifier=False,
                             stack_obs_num=2, object_type=object_type)
agent = make_conrft_octo_cp_pixel_agent_single_arm(
    seed=36, sample_obs=env.observation_space.sample(),
    sample_action=env.action_space.sample(), sample_tasks=tasks,
    octo_model=octo_model, image_keys=config.image_keys,
    encoder_type=config.encoder_type, discount=config.discount,
    fix_gripper=(config.setup_mode == "single-arm-fixed-gripper"),
    q_weight=0.1, bc_weight=1.0, smooth_weight=0.01, use_divl=True, v_min=0,
)
devices = jax.local_devices()
sharding = jax.sharding.PositionalSharding(devices)
agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())
ckpt = checkpoints.restore_checkpoint(ckpt_path, agent.state, step=80000)
agent = agent.replace(state=ckpt)
print("checkpoint 加载完成\n")

demo_files = sorted(glob.glob(os.path.join(get_data_dir(object_type, "demo_data"), "*.pkl")))
rng = jax.random.PRNGKey(0)
for f in demo_files:
    with open(f, "rb") as fp:
        traj = pkl.load(fp)
    g = np.array([t["actions"][6] for t in traj])
    grasp_idx = np.where(g <= -0.5)[0]
    release_idx = np.where(g >= 0.5)[0]
    print(f"=== {os.path.basename(f)[:38]} n={len(traj)} "
          f"抓取步={grasp_idx[:8]} 释放步={release_idx[:8]} ===")
    for label, idx_list in [("抓取", grasp_idx[:3]), ("释放", release_idx[:3])]:
        for idx in idx_list:
            t = traj[idx]
            obs = jax.tree_map(lambda x: jnp.asarray(x), t["observations"])
            rng, key = jax.random.split(rng)
            pred, _ = agent.sample_actions(
                observations=jax.device_put(obs), tasks=jax.device_put(tasks), seed=key)
            pred = np.asarray(jax.device_get(pred))
            print(f"  [{label}] idx={idx:3d} demo_g={t['actions'][6]:+.2f} "
                  f"policy_g={pred[6]:+.4f}  完整={np.round(pred,3)}")