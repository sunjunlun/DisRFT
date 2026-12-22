"""
Octo BC 微调训练脚本（真机版，图像 + proprio）
===============================================
对预训练 Octo 做行为克隆（BC）微调，用于和 ConRFT 做公平 baseline 对比。

与 ConRFT 对齐的关键点:
  - 输入 = 图像（side_policy_256 + wrist_1）+ 本体状态 state（19 维）
    （ConRFT 的 use_proprio=True，所以 baseline 也加 proprio tokenizer）
  - 只做 BC，无 RL（ConRFT 才做 RL）

实现要点（参考 examples/train_octo_sft.py 的写法 + 官方 octo finetune 例子）:
  - 从 demo 目录加载（每 episode 一个 pkl，无需合并）
  - 给预训练 Octo 增加 proprio tokenizer（LowdimObsTokenizer）
  - 复用预训练 diffusion 动作头（不做动作头手术）
  - 冻结主干（*hf_model* + BlockTransformer_0），只训图像编码器 + proprio + 动作头
  - tqdm 进度条

运行方式（GPU 服务器）:
--------------------------
  export PYTHONPATH=/path/to/conrft_my_work_to_linux:/path/to/conrft_my_work_to_linux/octo:$PYTHONPATH

  python examples/experiments/real_franka/baselines/octo_bc/train.py \
      --demo_path=/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/mangosteen/demo_data \
      --octo_path=octo-small \
      --save_dir=examples/experiments/real_franka/baselines/octo_bc/checkpoints/mangosteen \
      --object_type=mangosteen \
      --num_steps=80000 \
      --batch_size=64

参数说明:
  --demo_path       demo pkl 目录路径（每 episode 一个 pkl）
  --octo_path       预训练 Octo 权重路径
  --save_dir        checkpoint 保存目录
  --object_type     任务物体类型
  --task_desc       覆盖任务描述（默认读 yaml）
  --num_steps       训练步数
  --batch_size      batch 大小
  --learning_rate   学习率
  --warmup_steps    学习率 warmup 步数
  --save_interval   保存间隔
  --log_interval    loss 刷新间隔
"""

import os
import sys

import numpy as np
from absl import app, flags, logging
from tqdm import tqdm

import jax
jax.devices()  # 在 TensorFlow 加载之前强制初始化 CUDA，避免 cuSOLVER 版本冲突

import jax.numpy as jnp
import optax

from octo.model.octo_model import OctoModel
from octo.model.components.tokenizers import LowdimObsTokenizer
from octo.utils.spec import ModuleSpec
from octo.utils.train_utils import freeze_weights, merge_params, TrainState

# 项目公共工具（读 demo 目录 + 任务 yaml）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import load_demos_from_dir, load_task_config

# ============================================================
# Flags
# ============================================================
FLAGS = flags.FLAGS

flags.DEFINE_string("demo_path", None, "demo pkl 目录路径（每 episode 一个 pkl）")
flags.DEFINE_string("octo_path", None, "预训练 Octo 权重路径")
flags.DEFINE_string("save_dir", None, "checkpoint 保存目录")
flags.DEFINE_string("object_type", "tomato", "任务物体类型")
flags.DEFINE_string("task_desc", None, "覆盖任务描述（默认读 task_configs/<type>.yaml）")
flags.DEFINE_integer("num_steps", 10000, "训练步数")
flags.DEFINE_integer("batch_size", 32, "batch 大小")
flags.DEFINE_float("learning_rate", 3e-5, "峰值学习率")
flags.DEFINE_integer("warmup_steps", 200, "学习率 warmup 步数")
flags.DEFINE_integer("save_interval", 2000, "每多少步保存 checkpoint")
flags.DEFINE_integer("log_interval", 100, "每多少步刷新 loss")
flags.DEFINE_integer("seed", 42, "随机种子")

flags.mark_flags_as_required(["demo_path", "octo_path", "save_dir"])


# ============================================================
# 数据工具：从目录加载（每 pkl 一条 episode），构建训练窗口
# ============================================================

def compute_action_stats(episodes):
    """计算所有 transition 的动作均值/标准差（全维度归一化）"""
    all_actions = np.concatenate(
        [np.stack([t["actions"] for t in ep], axis=0) for ep in episodes],
        axis=0,
    )
    mean = all_actions.mean(axis=0).astype(np.float32)
    std = all_actions.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def build_windows(episodes, action_horizon):
    """返回所有合法训练窗口 (ep_idx, start_idx)，不跨 episode 边界"""
    windows = []
    for ep_idx, ep in enumerate(episodes):
        for start in range(len(ep) - action_horizon + 1):
            windows.append((ep_idx, start))
    return windows


def sample_batch(episodes, windows, mean, std, batch_size,
                 action_horizon, action_dim, rng):
    """
    随机采样一个 batch（图像 + proprio，window=1）。

    返回:
        observation.image_primary     (B, 1, 256, 256, 3) uint8
        observation.image_wrist       (B, 1, 128, 128, 3) uint8
        observation.proprio           (B, 1, 19) float32
        observation.timestep_pad_mask (B, 1) bool
        action                        (B, 1, action_horizon, action_dim) float32
        action_pad_mask               (B, 1, action_horizon, action_dim) bool
    """
    if len(windows) == 0:
        raise RuntimeError("没有有效的训练窗口，请检查 demo 数据长度是否 >= action_horizon")

    chosen = rng.choice(len(windows), size=batch_size, replace=True)

    imgs_p, imgs_w, props, act_seqs = [], [], [], []
    for idx in chosen:
        ep_idx, start = windows[idx]
        ep = episodes[ep_idx]
        obs = ep[start]["observations"]

        imgs_p.append(obs["side_policy_256"][-1:])   # (1, 256, 256, 3)
        imgs_w.append(obs["wrist_1"][-1:])           # (1, 128, 128, 3)
        props.append(obs["state"][-1:])              # (1, 19) 本体状态

        act_seq = np.stack(
            [(ep[start + j]["actions"] - mean) / std
             for j in range(action_horizon)],
            axis=0,
        )  # (action_horizon, action_dim)
        act_seqs.append(act_seq[None])

    batch = {
        "observation": {
            "image_primary":     np.stack(imgs_p, axis=0).astype(np.uint8),
            "image_wrist":       np.stack(imgs_w, axis=0).astype(np.uint8),
            "proprio":           np.stack(props, axis=0).astype(np.float32),
            "timestep_pad_mask": np.ones((batch_size, 1), dtype=bool),
        },
        "action":          np.stack(act_seqs, axis=0).astype(np.float32),
        "action_pad_mask": np.ones((batch_size, 1, action_horizon, action_dim),
                                   dtype=bool),
    }
    return batch


# ============================================================
# Main
# ============================================================
def main(_):
    logging.info("=" * 60)
    logging.info("Octo BC 微调训练（图像 + proprio）")
    logging.info("=" * 60)

    # ---- 0. GPU 诊断 ----
    logging.info(f"JAX devices: {jax.devices()}")
    logging.info(f"JAX default backend: {jax.default_backend()}")

    # ---- 1. 加载预训练 Octo ----
    logging.info(f"加载预训练 Octo: {FLAGS.octo_path}")
    pretrained_model = OctoModel.load_pretrained(FLAGS.octo_path)

    action_head_kwargs = pretrained_model.config["model"]["heads"]["action"]["kwargs"]
    action_horizon = int(action_head_kwargs["action_horizon"])
    action_dim = int(action_head_kwargs.get("action_dim", 7))
    logging.info(f"Octo action_horizon={action_horizon}, action_dim={action_dim}")

    # ---- 2. 从目录加载 demo ----
    logging.info(f"加载 demo 目录: {FLAGS.demo_path}")
    episodes = load_demos_from_dir(FLAGS.demo_path)

    # ---- 3. 动作统计 ----
    mean, std = compute_action_stats(episodes)
    logging.info(f"动作均值: {np.round(mean, 4)}")
    logging.info(f"动作标准差: {np.round(std, 4)}")

    # ---- 4. 任务描述 ----
    if FLAGS.task_desc is not None:
        task_desc = FLAGS.task_desc
    else:
        task_desc = load_task_config(FLAGS.object_type).get(
            "task_desc", f"Pick up the {FLAGS.object_type}."
        )
    logging.info(f"任务描述: {task_desc}")

    # ---- 5. 给预训练配置增加 proprio tokenizer ----
    config = pretrained_model.config
    config["model"]["observation_tokenizers"]["proprio"] = ModuleSpec.create(
        LowdimObsTokenizer,
        n_bins=256,
        bin_type="normal",
        low=-2.0,
        high=2.0,
        obs_keys=["proprio"],
    )

    # ---- 6. 创建 example batch（含 proprio）并初始化新模型 ----
    windows = build_windows(episodes, action_horizon)
    rng_np = np.random.default_rng(FLAGS.seed)

    example_batch = sample_batch(
        episodes, windows, mean, std, FLAGS.batch_size,
        action_horizon, action_dim, rng_np,
    )
    # 注入 task
    task_one = pretrained_model.create_tasks(texts=[task_desc])
    bs = example_batch["action"].shape[0]
    example_batch["task"] = jax.tree_map(
        lambda x: np.broadcast_to(x, (bs, *x.shape[1:])).copy()
        if isinstance(x, np.ndarray) else x,
        task_one,
    )

    # 动作统计（推理时反归一化用）
    dataset_statistics = {
        "action": {
            "mean": mean,
            "std": std,
            "mask": np.ones(action_dim, dtype=bool),
        }
    }

    logging.info("初始化新模型（增加 proprio tokenizer）...")
    model = OctoModel.from_config(
        config,
        example_batch,
        pretrained_model.text_processor,
        verbose=True,
        dataset_statistics=dataset_statistics,
    )
    merged_params = merge_params(model.params, pretrained_model.params)
    model = model.replace(params=merged_params)
    text_processor = pretrained_model.text_processor
    del pretrained_model

    # ---- 7. 优化器（冻结主干 + 语言编码器，训练图像/proprio/动作头）----
    lr_schedule = optax.join_schedules(
        schedules=[
            optax.linear_schedule(0.0, FLAGS.learning_rate, FLAGS.warmup_steps),
            optax.constant_schedule(FLAGS.learning_rate),
        ],
        boundaries=[FLAGS.warmup_steps],
    )
    base_tx = optax.adamw(lr_schedule, weight_decay=0.01)

    frozen_keys = list(model.config["optimizer"].get("frozen_keys", ())) or []
    frozen_keys.append("BlockTransformer_0")   # 冻结 transformer 注意力块
    tx = freeze_weights(base_tx, model.params, tuple(frozen_keys))
    logging.info(f"冻结参数 keys: {frozen_keys}")

    train_state = TrainState.create(
        rng=jax.random.PRNGKey(FLAGS.seed),
        model=model,
        tx=tx,
    )

    # ---- 8. 损失函数 & 训练步（复用预训练 diffusion 动作头）----
    tasks = model.create_tasks(texts=[task_desc] * FLAGS.batch_size)

    def loss_fn(params, batch, dropout_rng, train=True):
        bound = model.module.bind({"params": params}, rngs={"dropout": dropout_rng})
        transformer_outputs = bound.octo_transformer(
            batch["observation"],
            batch["task"],
            batch["observation"]["timestep_pad_mask"],
            train=train,
        )
        action_loss, action_metrics = bound.heads["action"].loss(
            transformer_outputs,
            batch["action"],
            batch["observation"]["timestep_pad_mask"],
            batch["action_pad_mask"],
            train=train,
        )
        return action_loss, action_metrics

    @jax.jit
    def train_step(state, batch):
        rng, dropout_rng = jax.random.split(state.rng)
        (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state.model.params, batch, dropout_rng, train=True
        )
        new_state = state.apply_gradients(grads=grads, rng=rng)
        return new_state, loss, info

    # ---- 9. 训练循环 ----
    save_dir = os.path.abspath(FLAGS.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    logging.info(
        f"共 {len(episodes)} 条 episode，构建 {len(windows)} 个有效训练窗口。"
    )
    logging.info(f"开始训练: {FLAGS.num_steps} 步, batch_size={FLAGS.batch_size}")
    logging.info("首次 train_step 会触发 JIT 编译（batch 小则快）...")

    pbar = tqdm(range(1, FLAGS.num_steps + 1), desc="Octo BC 训练", ncols=100)
    for step in pbar:
        batch = sample_batch(
            episodes, windows, mean, std, FLAGS.batch_size,
            action_horizon, action_dim, rng_np,
        )
        batch["task"] = tasks  # 复用同一个任务 embedding

        train_state, loss, info = train_step(train_state, batch)

        if step % FLAGS.log_interval == 0:
            loss_val = float(jax.device_get(loss))
            pbar.set_postfix(loss=f"{loss_val:.5f}")

        if step % FLAGS.save_interval == 0 or step == FLAGS.num_steps:
            saved_model = train_state.model.replace(dataset_statistics=dataset_statistics)
            saved_model.save_pretrained(
                step=step,
                checkpoint_path=save_dir,
            )
            pbar.write(f"  checkpoint 已保存 → {save_dir} (step={step})")

    logging.info("微调完成！")
    logging.info(
        f"部署时使用:\n"
        f"  python examples/experiments/real_franka/baselines/octo_bc/serve.py "
        f"--checkpoint_path={FLAGS.save_dir} --object_type={FLAGS.object_type}"
    )


if __name__ == "__main__":
    app.run(main)