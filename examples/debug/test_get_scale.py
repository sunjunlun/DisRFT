import pickle as pkl, numpy as np

file_path = "/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/tomato/demo_data/tomato_ep0009_2026-11-23_16-32-58.pkl"


with open(file_path, "rb") as f:
    traj = pkl.load(f)
for i in range(5, 15):  # 看接近阶段几步
    s_now = traj[i]["observations"]["state"][1, :3]    # 当前 xyz
    s_next = traj[i]["next_observations"]["state"][1, :3]  # 下一步 xyz
    a = traj[i]["actions"][:3]
    delta = s_next - s_now
    # effective_scale = delta / action，对非零 action 维度有效
    nz = np.abs(a) > 0.05
    if nz.any():
        print(f"step {i}: delta={np.round(delta,5)} action={np.round(a,3)} "
              f"ratio={np.round(delta[nz]/a[nz], 5)}")