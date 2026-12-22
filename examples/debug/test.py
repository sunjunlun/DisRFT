import pickle as pkl, numpy as np
demo_path = "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/tomato/demo_data/tomato_ep0001_2026-11-21_18-51-13.pkl"
with open(demo_path, "rb") as f:
    transitions = pkl.load(f)
obs = transitions[0]["observations"]
print("===== Demo 观测信息 =====")
for k, v in obs.items():
    if isinstance(v, np.ndarray):
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}, min={v.min():.4f}, max={v.max():.4f}")

# ---- 加这两行 ----
print(f"\ndemo state[-1] = {obs['state'][-1]}")
print(f"demo state[0]  = {obs['state'][0]}")