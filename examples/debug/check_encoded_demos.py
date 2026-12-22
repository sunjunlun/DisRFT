#!/usr/bin/env python3
"""验证编码后的 demo_data：夹爪锁存 + 字段完整性 + mc_returns + embeddings"""
import os, sys, glob, pickle as pkl
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

REQUIRED_KEYS = [
    "observations", "actions", "prev_action", "next_observations",
    "rewards", "masks", "dones", "mc_returns", "embeddings", "next_embeddings",
]


def runs(seq):
    out = []
    for v in seq:
        if out and abs(out[-1][0] - v) < 1e-6:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((float(v), 1))
    return out


def check_one(f):
    with open(f, "rb") as fp:
        traj = pkl.load(fp)
    n = len(traj)
    problems = []

    if not isinstance(traj, list) or n == 0:
        return None, ["轨迹为空或格式错误"]

    # 字段完整性
    for k in REQUIRED_KEYS:
        if k not in traj[0]:
            problems.append(f"缺少字段 {k}")
    if problems:
        return traj, problems

    # actions / embeddings 形状
    a0 = np.asarray(traj[0]["actions"])
    if a0.shape != (7,):
        problems.append(f"actions shape={a0.shape}, 期望 (7,)")
    e0 = traj[0]["embeddings"]
    if not isinstance(e0, np.ndarray) or e0.shape != (384,):
        problems.append(f"embeddings 形状={getattr(e0, 'shape', None)}, 期望 (384,)")
    ne0 = traj[0]["next_embeddings"]
    if not isinstance(ne0, np.ndarray) or ne0.shape != (384,):
        problems.append(f"next_embeddings 形状={getattr(ne0, 'shape', None)}, 期望 (384,)")

    # 夹爪序列
    g = np.array([float(np.asarray(t["actions"])[6]) for t in traj])
    r = runs(g)
    has_grasp = bool((g <= -0.5).any())
    has_release = bool((g >= 0.5).any())
    fnz = next((i for i, v in enumerate(g) if abs(v) > 0.1), None)
    n_zero_after = int((np.abs(g[fnz:]) < 0.1).sum()) if fnz is not None else 0

    if not has_grasp:
        problems.append("无闭合动作(action[6]<=-0.5)")
    if not has_release:
        problems.append("无张开动作(action[6]>=0.5)")
    if n_zero_after > 0:
        problems.append(f"首个非零后仍有 {n_zero_after} 步为 0")
    if len(r) > 5:
        problems.append(f"夹爪切换 {len(r)} 次，异常")

    # mc_returns
    mc = np.array([float(np.asarray(t["mc_returns"])) for t in traj])
    if not np.all(np.isfinite(mc)):
        problems.append("mc_returns 含 NaN/inf")
    if abs(mc[-1] - 1.0) > 1e-4:
        problems.append(f"mc_returns 末值={mc[-1]:.4f}, 期望 1.0")
    if not (mc > 0).all():
        problems.append(f"mc_returns 有非正值, min={mc.min():.4f}")
    if not (np.diff(mc) >= -1e-6).all():
        problems.append("mc_returns 非单调递增")

    # masks / rewards / dones
    masks = np.array([float(np.asarray(t["masks"])) for t in traj])
    if abs(masks[-1]) > 1e-6:
        problems.append(f"末步 mask={masks[-1]:.3f}, 期望 0.0")
    if not (masks[:-1] > 0.5).all():
        problems.append("中间步存在 mask=0")

    last = traj[-1]
    rw = float(np.asarray(last["rewards"]))
    dn = bool(np.asarray(last["dones"]))
    if abs(rw - 1.0) > 1e-6:
        problems.append(f"末步 reward={rw:.3f}, 期望 1.0")
    if not dn:
        problems.append("末步 done=False, 期望 True")

    # NaN/inf 全字段
    for i, t in enumerate(traj):
        for k in ["actions", "embeddings", "next_embeddings", "mc_returns"]:
            arr = np.asarray(t[k])
            if not np.all(np.isfinite(arr)):
                problems.append(f"transition[{i}] {k} 含 NaN/inf")
                break
        if problems and "NaN" in problems[-1]:
            break

    info = dict(n=n, runs=r, mc0=mc[0], mc_last=mc[-1],
                grasp=has_grasp, release=has_release)
    return info, problems


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--object_type", default="tomato")
    ap.add_argument("--data_dir", default=None)
    args = ap.parse_args()

    if args.data_dir:
        data_dir = args.data_dir
    else:
        try:
            from experiments.real_franka.config import get_data_dir
            data_dir = get_data_dir(args.object_type, "demo_data")
        except Exception:
            data_dir = os.path.normpath(os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..",
                "experiments", "real_franka", "data", args.object_type, "demo_data"))

    files = sorted(glob.glob(os.path.join(data_dir, "*.pkl")))
    print(f"编码数据目录: {data_dir}")
    print(f"文件数: {len(files)}\n")
    if not files:
        print("[ERROR] 没有找到 pkl 文件")
        return

    all_ok = True
    total_steps = 0
    for f in files:
        name = os.path.basename(f)
        info, problems = check_one(f)
        status = "OK " if not problems else "BAD"
        if info is None:
            print(f"[{status}] {name}")
            for p in problems:
                print(f"      [!] {p}")
            all_ok = False
            continue
        total_steps += info["n"]
        print(f"[{status}] {name}")
        print(f"      n={info['n']}  mc[0]={info['mc0']:.4f} mc[-1]={info['mc_last']:.4f}")
        print(f"      夹爪序列: {info['runs']}")
        if problems:
            all_ok = False
            for p in problems:
                print(f"      [!] {p}")
        print()

    print(f"总计: {len(files)} 条, {total_steps} transitions")
    print(f"总体: {'全部通过' if all_ok else '存在问题，见上方 [!]'}")
    print("\n判读标准:")
    print("  夹爪序列应类似 [(0.0, 78), (-1.0, 81), (1.0, 42)]")
    print("  若为 [(0.0,78),(-1.0,1),(0.0,80),(1.0,1)...] → raw 未修复，需重采/补丁")
    print("  mc[-1] 应=1.0，且单调递增；末步 mask=0.0 reward=1.0 done=True")


if __name__ == "__main__":
    main()