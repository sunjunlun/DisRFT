import pickle as pkl
import numpy as np
import jax
import jax.numpy as jnp
from octo.model.octo_model import OctoModel

# 1. 加载 demo
demo_path = "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/tomato/demo_data/tomato_ep0001_2026-11-21_18-51-13.pkl"
with open(demo_path, "rb") as f:
    transitions = pkl.load(f)

t = transitions[100]  # 取中间某个 transition
precomputed_emb = t["embeddings"]  # (384,)
print(f"预计算 embedding 前5个值: {precomputed_emb[:5]}")

# 2. 用 encode_demos 的方式重新计算
model = OctoModel.load_pretrained(
    "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/octo-small")
tasks = model.create_tasks(texts=["Pick up the tomato and place it in the plate."])

obs = t["observations"]
image_primary = obs["side_policy_256"][np.newaxis, ...]  # (1, 2, 256, 256, 3)
image_wrist = obs["wrist_1"][np.newaxis, ...]
observation = {
    "image_primary": image_primary,
    "image_wrist": image_wrist,
    "timestep_pad_mask": np.ones((1, 2), dtype=bool),
}
emb_path1 = model.sample_transformer(observation, tasks)
emb_path1 = np.asarray(emb_path1[:, -1, :]).flatten()
print(f"Path1 (sample_transformer) 前5个值: {emb_path1[:5]}")
print(f"Path1 vs 预计算 差异: {np.abs(precomputed_emb - emb_path1).max():.6f}")
print('-'*100)
# 3. 用 encoding.py 的方式计算（模拟评估时的路径）
outputs = model.run_transformer(observation, tasks, np.ones((1, 2), dtype=bool), train=False)
token_group = outputs["readout_action"]
emb_path2 = token_group.tokens.mean(axis=-2)
emb_path2 = np.asarray(emb_path2[:, -1, :]).flatten()
print(f"Path2 (run_transformer) 前5个值: {emb_path2[:5]}")
print(f"Path2 vs 预计算 差异: {np.abs(precomputed_emb - emb_path2).max():.6f}")
print(f"Path1 vs Path2 差异: {np.abs(emb_path1 - emb_path2).max():.6f}")