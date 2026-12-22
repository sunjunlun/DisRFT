"""
CrossFormer SFT 微调模型评估脚本。
加载 train_crossformer_sft.py 保存的 checkpoint，在仿真环境中测试成功率。

与 eval_octo_sft.py 的区别
--------------------------
- 使用 CrossFormerModel 而非 OctoModel
- sample_actions 指定 head_name="single_arm"
- 观测 key: image_left_wrist（CrossFormer）vs image_wrist（Octo）

用法（在 examples/ 目录下运行）
---------------------------------
# task1: 红色方块
python eval_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --sft_checkpoint=crossformer_sft_ckpt/task1_cube \
    --task_desc="Pick up the red cube" \
    --object_type=cube \
    --n_episodes=100

# task1: bread
python eval_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --sft_checkpoint=crossformer_sft_ckpt/task1_bread \
    --task_desc="Pick up the bread" \
    --object_type=bread \
    --n_episodes=100

# task1: cereal
python eval_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --sft_checkpoint=crossformer_sft_ckpt/task1_cereal \
    --task_desc="Pick up the cereal" \
    --object_type=cereal \
    --n_episodes=100

# task2: can
python eval_crossformer_sft.py \
    --exp_name=task2_pick_place_sim \
    --sft_checkpoint=crossformer_sft_ckpt/task2_can \
    --task_desc="Pick up the can and place it in the bin" \
    --object_type=can \
    --n_episodes=100

# task2: milk
python eval_crossformer_sft.py \
    --exp_name=task2_pick_place_sim \
    --sft_checkpoint=crossformer_sft_ckpt/task2_milk \
    --task_desc="Pick up the milk and place it in the bin" \
    --object_type=milk \
    --n_episodes=100
"""


import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 在 TensorFlow 加载之前强制 JAX 初始化 CUDA，避免 cuSOLVER 版本冲突
import jax
jax.devices()

import numpy as np
from absl import app, flags, logging
import jax.numpy as jnp
import imageio
from PIL import Image
from tqdm import tqdm

from crossformer.model.crossformer_model import CrossFormerModel
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS

# CrossFormer 使用 single_arm head
HEAD_NAME = "single_arm"

# ── 必填参数 ────────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "exp_name", None,
    "实验名称，对应 experiments/mappings.py 中的 key。"
)
flags.DEFINE_string(
    "sft_checkpoint", None,
    "微调后 checkpoint 目录（由 train_crossformer_sft.py --save_dir 指定的路径）。"
)

# ── 可选参数 ────────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "task_desc", None,
    "任务文字描述（若不填则使用 config.task_desc）。"
)
flags.DEFINE_integer("n_episodes",  100, "评估 episode 数量。")
flags.DEFINE_integer("seed",         42, "JAX 随机种子。")
flags.DEFINE_boolean("save_video", False, "是否保存评估视频。")
flags.DEFINE_string(
    "object_type", "cube",
    "目标物体类型（cube / can / milk / bread / cereal）。"
)


def make_crossformer_obs(obs: dict) -> dict:
    img_p = np.array(obs["side_policy_256"])       # (T, 256, 256, 3)
    img_w = np.array(obs["wrist_1"])               # (T, 128, 128, 3)
    T = img_p.shape[0]

    from PIL import Image as PILImage
    # 主相机 256→224
    img_p_224 = np.stack([
        np.array(PILImage.fromarray(img_p[t]).resize((224, 224)))
        for t in range(T)
    ])
    # 手腕相机 128→224
    img_w_224 = np.stack([
        np.array(PILImage.fromarray(img_w[t]).resize((224, 224)))
        for t in range(T)
    ])
    return {
        "image_primary":     img_p_224[None],
        "image_left_wrist":  img_w_224[None],
        "timestep_pad_mask": np.ones((1, T), dtype=bool),
    }


def main(_):
    # ── 0. 参数校验 ─────────────────────────────────────────────────────────
    assert FLAGS.exp_name is not None,      "请指定 --exp_name。"
    assert FLAGS.sft_checkpoint is not None, "请指定 --sft_checkpoint。"
    assert FLAGS.exp_name in CONFIG_MAPPING, (
        f"exp_name='{FLAGS.exp_name}' 不在 CONFIG_MAPPING 中，"
        f"可用：{list(CONFIG_MAPPING.keys())}"
    )

    config    = CONFIG_MAPPING[FLAGS.exp_name]()
    task_desc = FLAGS.task_desc or config.task_desc

    logging.info("=" * 60)
    logging.info(f"exp_name       : {FLAGS.exp_name}")
    logging.info(f"sft_checkpoint : {FLAGS.sft_checkpoint}")
    logging.info(f"task_desc      : {task_desc}")
    logging.info(f"n_episodes     : {FLAGS.n_episodes}")
    logging.info(f"action head    : {HEAD_NAME}")
    logging.info("=" * 60)

    # ── 1. 加载 SFT checkpoint ──────────────────────────────────────────────
    logging.info("正在加载 CrossFormer SFT checkpoint...")
    model = CrossFormerModel.load_pretrained(FLAGS.sft_checkpoint)

    # 确认 checkpoint 内嵌了我们的动作统计
    if "sim_demos" not in model.dataset_statistics:
        raise RuntimeError(
            "checkpoint 中未找到 'sim_demos' 动作统计。\n"
            "请确认使用的是 train_crossformer_sft.py 保存的微调 checkpoint，"
            "而非预训练的 CrossFormer。"
        )

    unnorm_stats = model.dataset_statistics["sim_demos"]["action"]
    logging.info(
        f"动作统计已加载 — "
        f"mean={np.round(unnorm_stats['mean'], 3)}, "
        f"std={np.round(unnorm_stats['std'], 3)}"
    )

    # ── 2. 创建任务描述 ──────────────────────────────────────────────────────
    tasks = model.create_tasks(texts=[task_desc])   # batch_size=1

    # ── 3. 创建仿真环境 ──────────────────────────────────────────────────────
    logging.info("正在创建仿真环境...")
    env_kwargs = dict(fake_env=False, save_video=FLAGS.save_video,
                      classifier=False, stack_obs_num=2,
                      object_type=FLAGS.object_type)

    env = config.get_environment(**env_kwargs)
    logging.info("环境创建完成。")

    # ── 4. 评估循环 ──────────────────────────────────────────────────────────
    sft_dir = os.path.abspath(FLAGS.sft_checkpoint)
    video_dir = os.path.join(sft_dir, "eval_videos")
    os.makedirs(video_dir, exist_ok=True)

    rng = jax.random.PRNGKey(FLAGS.seed)
    success_count = 0
    step_counts   = []

    pbar = tqdm(range(FLAGS.n_episodes), desc="CrossFormer SFT 评估", ncols=100)
    for ep in pbar:
        obs, info = env.reset()
        done      = False
        ep_steps  = 0
        frames    = []

        while not done:
            # 收集当前帧（side + wrist 拼接，与 Octo 评估一致）
            side  = obs["side_policy_256"][-1]           # (256, 256, 3)
            wrist = obs["wrist_1"][-1]                   # (128, 128, 3)
            wrist_resized = np.array(
                Image.fromarray(wrist).resize((256, 256), Image.BILINEAR)
            )
            frames.append(np.concatenate([side, wrist_resized], axis=1))

            # 构造 CrossFormer 输入
            cf_obs = make_crossformer_obs(obs)

            # 采样动作（使用 single_arm head）
            rng, sample_rng = jax.random.split(rng)
            raw_actions = model.sample_actions(
                cf_obs,
                tasks,
                unnormalization_statistics=unnorm_stats,
                head_name=HEAD_NAME,
                rng=sample_rng,
            )
            # raw_actions shape: (1, action_horizon, action_dim)
            # 取 action_horizon 的第一步
            action = np.clip(np.array(raw_actions[0, 0]), -1.0, 1.0)

            obs, reward, done, truncated, info = env.step(action)
            done = done or truncated
            ep_steps += 1

        success = info.get("succeed", False)
        if success:
            success_count += 1
        step_counts.append(ep_steps)

        # 保存当前 episode 视频
        tag = "success" if success else "fail"
        video_path = os.path.join(video_dir, f"ep{ep}_{tag}.mp4")
        imageio.mimwrite(video_path, frames, fps=20, quality=8)

        pbar.set_postfix(
            succ=f"{success_count}/{ep + 1}",
            rate=f"{success_count / (ep + 1) * 100:.0f}%",
        )

    # ── 5. 汇总结果 ──────────────────────────────────────────────────────────
    success_rate = success_count / FLAGS.n_episodes * 100
    avg_steps    = np.mean(step_counts)

    logging.info("=" * 60)
    logging.info(
        f"评估完成：{success_count}/{FLAGS.n_episodes} "
        f"= {success_rate:.1f}%  "
        f"（平均步数 {avg_steps:.1f}）"
    )
    logging.info(f"评估视频保存在: {video_dir}")
    logging.info("=" * 60)

    env.close()


if __name__ == "__main__":
    app.run(main)
