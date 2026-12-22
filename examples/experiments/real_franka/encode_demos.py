#!/usr/bin/env python3
"""
encode_demos.py -- GPU 服务器端批量 Octo 编码
=============================================
读取 demo_raw/ 中的原始轨迹 pkl，用 Octo 模型批量编码，
添加 embeddings / next_embeddings / mc_returns，
输出到 demo_data/ 供 inference_server.py 离线训练使用。

用法 (在 examples/ 目录下运行):
    python experiments/real_franka/encode_demos.py \
        --object_type=mangosteen \
        --batch_size=32 \
        --octo_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/octo-small' \
        --input_dir='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/mangosteen/demo_raw' \
        --output_dir='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/mangosteen/demo_data'


可选参数:
    --input_dir   覆盖默认的 demo_raw/ 路径
    --output_dir  覆盖默认的 demo_data/ 路径
    --octo_path   覆盖 config 中的 Octo 模型路径
    --skip_existing  跳过已编码的文件（增量编码）
    --validate_only  只验证 demo_data/ 中已编码文件，不执行编码

依赖: jax[cuda], octo, serl_launcher
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import glob
import pickle as pkl
import time

import numpy as np
from absl import app, flags

from data_util import add_mc_returns_to_trajectory, add_next_embeddings_to_trajectory
from experiments.real_franka.config import TrainConfig, get_data_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "can", "目标物体名称")
flags.DEFINE_string("input_dir", None, "原始轨迹目录（默认 demo_raw/）")
flags.DEFINE_string("output_dir", None, "编码后输出目录（默认 demo_data/）")
flags.DEFINE_string("octo_path", None, "Octo 模型路径（覆盖 config）")
flags.DEFINE_integer("batch_size", 32, "Octo 编码 batch size")
flags.DEFINE_float("reward_scale", 1.0, "奖励缩放")
flags.DEFINE_float("reward_bias", 0.0, "奖励偏置")
flags.DEFINE_boolean("skip_existing", True, "跳过已编码的文件")
flags.DEFINE_boolean("validate_only", False, "只验证已编码文件，不执行编码")


# ============================================================
# 批量编码
# ============================================================
def add_embeddings_batched(trajectory, model, tasks, batch_size=32):
    """批量编码整条轨迹的 embeddings。

    和 data_util.add_embeddings_to_trajectory 功能相同，
    但将多个 transition 打包成 batch 送入模型，大幅提速。

    Args:
        trajectory: list of transition dicts
        model: OctoModel 实例
        tasks: model.create_tasks(...) 的输出
        batch_size: 每批送入模型的 transition 数量
    """
    n = len(trajectory)
    all_embeddings = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bs = end - start

        # 收集当前 batch 的图像
        primary_list = []
        wrist_list = []
        for i in range(start, end):
            obs = trajectory[i]["observations"]
            primary_list.append(obs["side_policy_256"][np.newaxis, ...])  # (1, 2, H, W, 3)
            wrist_list.append(obs["wrist_1"][np.newaxis, ...])           # (1, 2, h, w, 3)

        # 拼接为 (batch_size, 2, H, W, 3)
        image_primary = np.concatenate(primary_list, axis=0)
        image_wrist = np.concatenate(wrist_list, axis=0)
        timestep_pad_mask = np.ones((bs, 2), dtype=bool)

        observation = {
            "image_primary": image_primary,
            "image_wrist": image_wrist,
            "timestep_pad_mask": timestep_pad_mask,
        }

        # 扩展 tasks 到当前 batch_size
        batch_tasks = {}
        for key, value in tasks.items():
            if isinstance(value, dict):
                batch_tasks[key] = {
                    k: np.tile(v, (bs, *([1] * (v.ndim - 1))))
                    for k, v in value.items()
                }
            else:
                batch_tasks[key] = np.tile(
                    value, (bs, *([1] * (value.ndim - 1)))
                )

        # 前向传播
        embeddings = model.sample_transformer(observation, batch_tasks)
        # embeddings: (batch_size, window_size, embedding_size)
        # 取最后一个 window 的 embedding
        embeddings = embeddings[:, -1, :]  # (batch_size, embedding_size)
        embeddings = np.asarray(embeddings)

        for j in range(bs):
            all_embeddings.append(embeddings[j])

    # 写入 trajectory
    for i in range(n):
        trajectory[i]["embeddings"] = all_embeddings[i]

    return trajectory


# ============================================================
# 验证
# ============================================================
def validate_encoded_file(file_path):
    """验证单个编码文件的完整性。

    Returns:
        (ok: bool, message: str)
    """
    try:
        with open(file_path, "rb") as f:
            data = pkl.load(f)
    except Exception as e:
        return False, f"无法加载: {e}"

    if not isinstance(data, list):
        return False, f"数据格式错误: 期望 list，得到 {type(data)}"

    if len(data) == 0:
        return False, "轨迹为空"

    required_keys = [
        "observations", "actions", "prev_action",
        "next_observations", "rewards", "masks", "dones",
        "mc_returns", "embeddings", "next_embeddings",
    ]

    for i, t in enumerate(data):
        for key in required_keys:
            if key not in t:
                return False, f"transition[{i}] 缺少字段: {key}"

        emb = t["embeddings"]
        if not isinstance(emb, np.ndarray):
            return False, f"transition[{i}] embeddings 不是 ndarray"
        if emb.shape != (384,):
            return False, f"transition[{i}] embeddings 形状错误: {emb.shape}，期望 (384,)"
        if not np.all(np.isfinite(emb)):
            return False, f"transition[{i}] embeddings 含 NaN/Inf"

        nemb = t["next_embeddings"]
        if not isinstance(nemb, np.ndarray):
            return False, f"transition[{i}] next_embeddings 不是 ndarray"
        if nemb.shape != (384,):
            return False, f"transition[{i}] next_embeddings 形状错误: {nemb.shape}"
        if not np.all(np.isfinite(nemb)):
            return False, f"transition[{i}] next_embeddings 含 NaN/Inf"

    return True, f"OK ({len(data)} transitions)"


def run_validate(output_dir):
    """验证 output_dir 中所有 pkl 文件"""
    files = sorted(glob.glob(os.path.join(output_dir, "*.pkl")))
    if not files:
        print(f"[WARN] {output_dir} 中没有 pkl 文件")
        return

    print(f"\n验证 {len(files)} 个编码文件:")
    ok_count = 0
    for f in files:
        ok, msg = validate_encoded_file(f)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {os.path.basename(f)}: {msg}")
        if ok:
            ok_count += 1

    print(f"\n验证结果: {ok_count}/{len(files)} 通过")
    if ok_count < len(files):
        print("[WARN] 有文件验证失败，请检查后重新编码")


# ============================================================
# 主流程
# ============================================================
def main(_):
    config = TrainConfig(object_type=FLAGS.object_type)

    input_dir = FLAGS.input_dir or get_data_dir(FLAGS.object_type, "demo_raw")
    output_dir = FLAGS.output_dir or get_data_dir(FLAGS.object_type, "demo_data")

    # 验证模式
    if FLAGS.validate_only:
        run_validate(output_dir)
        return

    # 查找原始轨迹文件
    raw_files = sorted(glob.glob(os.path.join(input_dir, "*.pkl")))
    if not raw_files:
        print(f"[ERROR] 在 {input_dir} 中没有找到 pkl 文件")
        print(f"请先在 Ubuntu PC 上用 record_demos_raw.py 采集数据，")
        print(f"然后将 demo_raw/ 目录传到 GPU 服务器。")
        return

    # 检查哪些需要编码
    if FLAGS.skip_existing:
        to_encode = []
        for f in raw_files:
            out_path = os.path.join(output_dir, os.path.basename(f))
            if os.path.exists(out_path):
                print(f"  [SKIP] {os.path.basename(f)} 已存在")
            else:
                to_encode.append(f)
        if not to_encode:
            print("所有文件已编码完成，无需重新编码。")
            print("如需强制重新编码，请加 --noskip_existing")
            run_validate(output_dir)
            return
    else:
        to_encode = raw_files

    print(f"待编码文件: {len(to_encode)} / {len(raw_files)}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"batch_size: {FLAGS.batch_size}")

    # 加载 Octo 模型
    octo_path = FLAGS.octo_path or config.octo_path
    print(f"\n加载 Octo 模型: {octo_path}")
    from octo.model.octo_model import OctoModel
    model = OctoModel.load_pretrained(octo_path)
    tasks = model.create_tasks(texts=[config.task_desc])
    print(f"任务描述: {config.task_desc}")

    # JIT 预热
    print("预热 JIT 编译（首次前向）...")
    dummy_primary = np.zeros((1, 2, 256, 256, 3), dtype=np.uint8)
    dummy_wrist = np.zeros((1, 2, 128, 128, 3), dtype=np.uint8)
    dummy_obs = {
        "image_primary": dummy_primary,
        "image_wrist": dummy_wrist,
        "timestep_pad_mask": np.ones((1, 2), dtype=bool),
    }
    _ = model.sample_transformer(dummy_obs, tasks)
    print("JIT 预热完成\n")

    # 逐文件编码
    total_transitions = 0
    total_time = 0

    for file_idx, raw_path in enumerate(to_encode):
        basename = os.path.basename(raw_path)
        print(f"[{file_idx+1}/{len(to_encode)}] 编码 {basename} ...", end=" ", flush=True)

        with open(raw_path, "rb") as f:
            trajectory = pkl.load(f)

        t0 = time.time()

        # ------------------------------------------------------- #
        # 0) 兜底修复：demo_raw 里的轨迹都是分类器判定成功才保存的，
        #    但采集时 rewards/dones 未标注，这里补最后一步的成功标记
        # trajectory[-1]["rewards"] = 1.0
        # trajectory[-1]["dones"] = True
        # trajectory[-1]["masks"] = 0.0
        # ------------------------------------------------------- #

        # 1) 计算 mc_returns
        trajectory = add_mc_returns_to_trajectory(
            trajectory, config.discount, FLAGS.reward_scale,
            FLAGS.reward_bias, config.reward_neg, is_sparse_reward=True,
        )

        # 2) 补 prev_action（如果原始数据中没有）
        for i, t in enumerate(trajectory):
            if "prev_action" not in t:
                if i > 0:
                    t["prev_action"] = trajectory[i - 1]["actions"].copy()
                else:
                    t["prev_action"] = np.zeros_like(t["actions"])

        # 3) 补 grasp_penalty
        for t in trajectory:
            if "grasp_penalty" not in t:
                if "infos" in t and "grasp_penalty" in t["infos"]:
                    t["grasp_penalty"] = t["infos"]["grasp_penalty"]
                else:
                    t["grasp_penalty"] = 0.0

        # 4) 批量 Octo 编码
        trajectory = add_embeddings_batched(
            trajectory, model, tasks, batch_size=FLAGS.batch_size,
        )

        # 5) 补 next_embeddings
        trajectory = add_next_embeddings_to_trajectory(trajectory)

        elapsed = time.time() - t0
        total_transitions += len(trajectory)
        total_time += elapsed

        # 6) 保存到 output_dir
        out_path = os.path.join(output_dir, basename)
        with open(out_path, "wb") as f:
            pkl.dump(trajectory, f)

        print(f"{len(trajectory)} steps, {elapsed:.1f}s")

    print(f"\n编码完成!")
    print(f"  总 transitions: {total_transitions}")
    print(f"  总耗时: {total_time:.1f}s")
    if total_transitions > 0:
        print(f"  平均速度: {total_transitions / total_time:.1f} transitions/s")

    # 自动验证
    print("\n自动验证编码结果...")
    run_validate(output_dir)


if __name__ == "__main__":
    app.run(main)
