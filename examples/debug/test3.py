# python test3.py --pkl /remote-home/iot_sunjunlun/my_project/conrft/conrft-main/examples/demo_data/task2_pick_place_sim_50_demos.pkl

import pickle as pkl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse

def split_trajectories(transitions):
    """按 dones=True 把拼接的 transition 列表切成一条条轨迹。"""
    trajs, cur = [], []
    for t in transitions:
        cur.append(t)
        if bool(t.get("dones", False)):
            trajs.append(cur); cur = []
    if cur:                      # 处理最后一条没有 done 结尾的(截断)轨迹
        trajs.append(cur)
    return trajs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True, help="离线数据 pkl 路径")
    ap.add_argument("--out", default="mc_curves.png")
    ap.add_argument("--align_end", action="store_true",
                    help="横轴改为'距离结束的步数'(负数), 让成功时刻对齐到 0")
    args = ap.parse_args()

    with open(args.pkl, "rb") as f:
        transitions = pkl.load(f)
    print(f"总 transition 数: {len(transitions)}")

    trajs = split_trajectories(transitions)
    print(f"切分出的轨迹数: {len(trajs)}")

    # 判定每条是否成功: 末步 reward>0 (稀疏奖励下成功=1)
    fig, ax = plt.subplots(figsize=(12, 6))
    lens, finals = [], []
    for tr in trajs:
        mc = np.array([float(t["mc_returns"]) for t in tr])
        succeed = float(tr[-1]["rewards"]) > 0
        lens.append(len(mc)); finals.append(mc[-1])

        if args.align_end:
            x = np.arange(-len(mc) + 1, 1)   # ..., -2, -1, 0
        else:
            x = np.arange(len(mc))

        ax.plot(x, mc, lw=1.0, alpha=0.6,
                color="C0" if succeed else "C3")

    ax.set_xlabel("distance to end (step)" if args.align_end else "step in trajectory")
    ax.set_ylabel("mc_return")
    ax.set_title(f"每条轨迹的 mc_return 曲线  (蓝=成功, 红=失败)  N={len(trajs)}")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(args.out, dpi=150)
    print(f"已保存: {args.out}")

    # 顺带打印一些统计, 帮你判断支撑集/多样性
    finals = np.array(finals); lens = np.array(lens)
    all_mc = np.array([float(t["mc_returns"]) for t in transitions])
    print(f"轨迹长度: min={lens.min()} max={lens.max()} mean={lens.mean():.1f}")
    print(f"mc_return 全体: min={all_mc.min():.3f} max={all_mc.max():.3f} "
          f"mean={all_mc.mean():.3f}")
    print(f"低于 0.2 的 mc 占比(会被 V 支撑集裁掉): {(all_mc < 0.2).mean()*100:.1f}%")
    print(f"高于 1.1 的 mc 占比: {(all_mc > 1.1).mean()*100:.1f}%")

if __name__ == "__main__":
    main()