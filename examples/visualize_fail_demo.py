#!/usr/bin/env python3
"""可视化失败 demo 为视频（按 episode 分段）"""
import os
import pickle
import numpy as np

FAILED_PKL = "./demo_data/task2_pick_place_sim_50_demos.pkl"
OUTPUT_DIR = "./demo_data/succes_videos"

def put_text(frame, text, y=20, color=(255, 255, 0)):
    """在 numpy frame 上叠加文字（用 PIL 避免 cv2 依赖）"""
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(frame.astype(np.uint8))
        draw = ImageDraw.Draw(img)
        draw.text((5, y), text, fill=color)
        return np.array(img)
    except Exception:
        return frame  # 无法写字则直接返回原帧

def make_episode_video(ep, ep_idx, out_dir):
    """将单个 episode 的轨迹渲染成视频"""
    import imageio

    traj = ep["trajectory"]
    last_phase = ep.get("last_phase", "unknown")
    fail_idx = ep.get("fail_idx", ep_idx)

    # 探测图像 key
    sample_obs = traj[0]["observations"]
    img_keys = [k for k, v in sample_obs.items()
                if isinstance(v, np.ndarray) and v.ndim >= 3]
    print(f"  Episode {ep_idx}: last_phase={last_phase}, 步数={len(traj)}, "
          f"图像keys={img_keys}")

    if not img_keys:
        print("  [WARN] 无图像数据，跳过")
        return

    frames = []
    for step_i, t in enumerate(traj):
        obs = t["observations"]
        reward = t["rewards"]

        # 取所有图像 key，拼一行
        imgs = []
        for k in img_keys:
            arr = obs[k]
            # ChunkingWrapper 会堆叠 obs_horizon，取最后一帧
            if arr.ndim == 4:
                arr = arr[-1]
            elif arr.ndim == 3:
                arr = arr

            # 统一缩放到 256x256
            if arr.shape[:2] != (256, 256):
                from PIL import Image
                arr = np.array(Image.fromarray(arr.astype(np.uint8))
                               .resize((256, 256), Image.BILINEAR))
            imgs.append(arr.astype(np.uint8))

        frame = np.concatenate(imgs, axis=1)  # 横向拼接

        # 叠加文字信息
        info = f"step={step_i} r={reward:.2f} phase={last_phase}"
        frame = put_text(frame, info, y=5)

        frames.append(frame)

    out_path = os.path.join(out_dir, f"fail_{fail_idx:03d}_phase_{last_phase}.mp4")
    imageio.mimwrite(out_path, frames, fps=10, quality=8)
    print(f"  -> 视频已保存: {out_path}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(FAILED_PKL, "rb") as f:
        data = pickle.load(f)

    # 判断格式
    if not data:
        print("[ERROR] pkl 文件为空")
        return

    first = data[0]

    # 格式 A: 嵌套 episode dict（失败 demo 格式）
    if isinstance(first, dict) and "trajectory" in first:
        print(f"格式: 嵌套 episode, 共 {len(data)} 个 episode")
        for i, ep in enumerate(data):
            make_episode_video(ep, i, OUTPUT_DIR)

    # 格式 B: 扁平 transition 列表（成功 demo 格式）
    elif isinstance(first, dict) and "observations" in first:
        print(f"格式: 扁平 transitions, 共 {len(data)} 条")
        make_episode_video({"trajectory": data, "last_phase": "all", "fail_idx": 0},
                           0, OUTPUT_DIR)
    else:
        print(f"[ERROR] 未知格式, first keys={list(first.keys())}")
        return

    print(f"\n完成! 视频保存在 {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()