"""
可视化分类器数据 pkl
======================
把 record_classifier_data_smooth.py（或 record_classifier_data.py）保存的 pkl
转成图片或视频，方便查看采集的数据。

用法（在 examples/ 目录下运行）:
    # 合成视频（用默认 pkl 路径，无需指定）
    python3 experiments/real_franka/visualize_classifier_data.py

    # 保存逐帧图片（用默认 pkl 路径）
    python3 experiments/real_franka/visualize_classifier_data.py \
        --mode=images \
        --pkl_path='/home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/data/mangosteen/classifier_data/mangosteen_failure_images_2026-12-03_11-18-29.pkl'  

    # 指定其他 pkl 文件
    python3 experiments/real_franka/visualize_classifier_data.py \
        --pkl_path=.../xxx.pkl --mode=images

    # 指定相机（默认 side_classifier，即分类器用的相机）
    python3 experiments/real_franka/visualize_classifier_data.py --camera=wrist_1

    # 三个相机拼接成一张大图
    python3 experiments/real_franka/visualize_classifier_data.py --camera=all

参数:
    --pkl_path:  pkl 文件路径（有默认值，不指定则用 main 里写死的默认路径；
                 如果要看新采集的数据，改 --pkl_path 或改 main 里的 default）
    --camera:    side_classifier / wrist_1 / side_policy_256 / all（默认 side_classifier）
    --mode:      video（合成 mp4）/ images（保存逐帧 jpg），默认 video
    --output_dir: 输出目录（默认自动生成在 pkl 同目录下）
    --fps:       视频帧率（默认 10，和采集频率一致）
"""
import os
import glob
import pickle as pkl
import argparse

import numpy as np
import cv2


def load_transitions(pkl_path):
    try:
        with open(pkl_path, "rb") as f:
            data = pkl.load(f)
    except (EOFError, pkl.UnpicklingError) as e:
        print(f"[ERROR] pkl 文件损坏或为空: {pkl_path}")
        print(f"        原因: {e}")
        print(f"        提示: 这通常是因为采集脚本被强制中断（如机械臂卡死后直接关终端）导致没保存完整。")
        print(f"              重新采集时脚本会定期保存 checkpoint，中断后可用 *_checkpoint.pkl 恢复。")
        return None
    print(f"加载 {pkl_path}")
    print(f"  共 {len(data)} 帧")
    if len(data) > 0:
        obs = data[0]["observations"]
        print(f"  相机: {[k for k in obs.keys() if k != 'state']}")
        print(f"  state 维度: {obs['state'].shape}")
    return data


def get_image(obs, camera):
    """从 obs 里取指定相机的图像（RGB -> BGR 供 cv2 用）。"""
    if camera == "all":
        # 三个相机横向拼接（side_classifier 复用 side_policy_256，只取两个物理相机）
        cams = [k for k in obs.keys() if k != "state" and k != "side_classifier"]
        if "side_classifier" in obs and "side_policy_256" not in obs:
            cams.append("side_classifier")
        imgs = []
        for k in cams:
            if k in obs:
                imgs.append(obs[k])
        if not imgs:
            return None
        # 统一高度后横向拼接
        h = min(img.shape[0] for img in imgs)
        resized = [cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h)) for img in imgs]
        return np.ascontiguousarray(np.concatenate(resized, axis=1)[..., ::-1])  # RGB -> BGR
    else:
        if camera not in obs:
            print(f"[WARN] 相机 {camera} 不在数据中，可用: {[k for k in obs.keys() if k != 'state']}")
            return None
        return np.ascontiguousarray(obs[camera][..., ::-1])  # RGB -> BGR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_path", default='/home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/data/cabbage/classifier_data/cabbage_100_success_images_2026-12-03_10-52-27.pkl',
                        help="pkl 文件路径（不指定则自动找 data/<object_type>/classifier_data/ 下最新的 pkl）")
    parser.add_argument("--object_type", default="cabbage",
                        help="目标物体名称（自动找 pkl 时用）")
    parser.add_argument("--camera", default="side_classifier",
                        help="相机 key: side_classifier / wrist_1 / side_policy_256 / all")
    parser.add_argument("--mode", default="video", choices=["video", "images"],
                        help="video=合成视频, images=保存逐帧图片")
    parser.add_argument("--output_dir", default=None, help="输出目录（默认自动生成）")
    parser.add_argument("--fps", type=int, default=10, help="视频帧率")
    args = parser.parse_args()

    # 未指定 pkl 时，自动找最新的
    if args.pkl_path is None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "data", args.object_type, "classifier_data")
        pkls = glob.glob(os.path.join(data_dir, "*.pkl"))
        if not pkls:
            print(f"未找到 pkl 文件: {data_dir}")
            return
        args.pkl_path = max(pkls, key=os.path.getmtime)
        print(f"自动选择最新 pkl: {os.path.basename(args.pkl_path)}")

    transitions = load_transitions(args.pkl_path)
    if transitions is None:
        return
    if len(transitions) == 0:
        print("数据为空，退出。")
        return

    # 输出目录
    if args.output_dir is None:
        base = os.path.splitext(os.path.basename(args.pkl_path))[0]
        args.output_dir = os.path.join(os.path.dirname(args.pkl_path), f"viz_{base}")
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"输出目录: {args.output_dir}")

    # 提取图像
    images = []
    for i, trans in enumerate(transitions):
        img = get_image(trans["observations"], args.camera)
        if img is None:
            continue
        # 左上角画帧号
        cv2.putText(img, f"#{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        images.append(img)

    print(f"有效图像 {len(images)} 帧")

    if args.mode == "video":
        h, w = images[0].shape[:2]
        out_path = os.path.join(args.output_dir, f"{os.path.basename(base)}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        for img in images:
            writer.write(img)
        writer.release()
        print(f"视频已保存: {out_path}")
    else:
        for i, img in enumerate(images):
            out_path = os.path.join(args.output_dir, f"frame_{i:05d}.jpg")
            cv2.imwrite(out_path, img)
        print(f"图片已保存到 {args.output_dir}，共 {len(images)} 张")


if __name__ == "__main__":
    main()