"""
Octo 监督微调 (SFT) 训练脚本
只微调 Action Head，冻结 Transformer 主干（head_only 模式）。

原理
----
- 加载预训练 Octo-small
- 从 PKL demo 文件读取专家数据（images + actions）
- 用行为克隆 (BC) loss 更新 action head 权重
- 主干 (octo_transformer.*) 完全冻结，不更新
- 保存微调后的 checkpoint，内嵌我们自己的动作统计

用法（在 examples/ 目录下运行，每个任务单独执行一次）
------------------------------------------------------
cd /remote-home/iot_sunjunlun/my_project/conrft/conrft-main/examples
export OCTO_PATH=/remote-home/iot_sunjunlun/my_project/conrft/conrft-main/examples/experiments/task1_lift_cube_sim/octo-small

# task1 - 红色方块
python train_octo_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_lift_cube_sim_50_demos.pkl \
    --save_dir=octo_sft_ckpt/task1_cube \
    --num_steps=20000

# task1 - bread
python train_octo_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_bread_lift_50_demos.pkl \
    --save_dir=octo_sft_ckpt/task1_bread \
    --task_desc="Pick up the bread" \
    --num_steps=20000

# task1 - cereal
python train_octo_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_cereal_lift_50_demos.pkl \
    --save_dir=octo_sft_ckpt/task1_cereal \
    --task_desc="Pick up the cereal" \
    --num_steps=10000

# task2 - can（使用 100 demos 版本）
python train_octo_sft.py \
    --exp_name=task2_pick_place_sim \
    --demo_path=demo_data/task2_pick_place_sim_100_demos.pkl \
    --save_dir=octo_sft_ckpt/task2_can \
    --task_desc="Pick up the can and place it in the bin" \
    --num_steps=20000

# task2 - milk
python train_octo_sft.py \
    --exp_name=task2_pick_place_sim \
    --demo_path=demo_data/task2_milk_100_demos.pkl \
    --save_dir=octo_sft_ckpt/task2_milk \
    --task_desc="Pick up the milk and place it in the bin" \
    --num_steps=20000
"""


import os
import sys
# 确保在 examples/ 目录下可以 import experiments.*
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 在 TensorFlow 加载之前强制 JAX 初始化 CUDA，避免 cuSOLVER 版本冲突
import jax
jax.devices()

from absl import app, flags, logging
import flax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from octo.model.octo_model import OctoModel
from octo.utils.train_utils import freeze_weights, TrainState

from experiments.mappings import CONFIG_MAPPING
from data_util_sft import PKLDemoLoader

FLAGS = flags.FLAGS

# ── 必填参数 ────────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "exp_name", None,
    "实验名称，对应 experiments/mappings.py 中的 key，"
    "用于读取 octo_path 和默认 task_desc。"
)
flags.DEFINE_string(
    "demo_path", None,
    "PKL demo 文件路径，例如 demo_data/task1_cube_lift_50_demos.pkl。"
)
flags.DEFINE_string(
    "save_dir", None,
    "微调后 checkpoint 的保存目录，例如 octo_sft_ckpt/task1_cube。"
)

# ── 可选覆盖参数 ────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "task_desc", None,
    "任务文字描述（若不填则使用 config.task_desc）。"
)
flags.DEFINE_string(
    "pretrained_path", None,
    "预训练 Octo checkpoint 路径（若不填则使用 config.octo_path）。"
)

# ── 训练超参 ────────────────────────────────────────────────────────────────
flags.DEFINE_integer("num_steps",    10000, "训练总步数。")
flags.DEFINE_integer("batch_size",   32,    "batch 大小。")
flags.DEFINE_float(  "learning_rate", 3e-5, "峰值学习率。")
flags.DEFINE_integer("warmup_steps", 200,   "学习率 warmup 步数。")
flags.DEFINE_integer("save_interval", 2000, "每隔多少步保存一次 checkpoint。")
flags.DEFINE_integer("log_interval",  100,  "每隔多少步打印一次 loss。")
flags.DEFINE_integer("seed", 42, "随机种子。")


def main(_):
    # ── 0. 参数校验 ─────────────────────────────────────────────────────────
    assert FLAGS.exp_name is not None,  "请指定 --exp_name。"
    assert FLAGS.demo_path is not None, "请指定 --demo_path。"
    assert FLAGS.save_dir is not None,  "请指定 --save_dir。"
    assert FLAGS.exp_name in CONFIG_MAPPING, (
        f"exp_name='{FLAGS.exp_name}' 不在 CONFIG_MAPPING 中，"
        f"可用：{list(CONFIG_MAPPING.keys())}"
    )

    config     = CONFIG_MAPPING[FLAGS.exp_name]()
    task_desc  = FLAGS.task_desc     or config.task_desc
    octo_path  = FLAGS.pretrained_path or config.octo_path

    logging.info("=" * 60)
    logging.info(f"exp_name     : {FLAGS.exp_name}")
    logging.info(f"task_desc    : {task_desc}")
    logging.info(f"demo_path    : {FLAGS.demo_path}")
    logging.info(f"octo_path    : {octo_path}")
    logging.info(f"save_dir     : {FLAGS.save_dir}")
    logging.info(f"num_steps    : {FLAGS.num_steps}")
    logging.info(f"batch_size   : {FLAGS.batch_size}")
    logging.info(f"learning_rate: {FLAGS.learning_rate}")
    logging.info("=" * 60)

    # ── 1. 加载预训练 Octo 模型 ──────────────────────────────────────────────
    logging.info("正在加载预训练 Octo 模型...")
    model = OctoModel.load_pretrained(octo_path)

    # 从模型配置读取 action_horizon（不能从 example_batch 推断，维度含义不同）
    action_head_kwargs = model.config["model"]["heads"]["action"]["kwargs"]
    action_horizon = int(action_head_kwargs["action_horizon"])
    action_dim     = int(action_head_kwargs.get("action_dim", 7))
    logging.info(f"Octo action_horizon={action_horizon}, action_dim={action_dim}")

    # ── 2. 加载 PKL demo 数据 ────────────────────────────────────────────────
    logging.info(f"正在加载 demo 数据: {FLAGS.demo_path}")
    rng_np = np.random.default_rng(FLAGS.seed)
    loader = PKLDemoLoader(FLAGS.demo_path, action_horizon=action_horizon)

    # 取一个样本 batch 来确认数据格式
    _sample = loader.sample_batch(2, rng_np)
    logging.info(
        f"样本 batch 确认 — "
        f"image_primary: {_sample['observation']['image_primary'].shape}, "
        f"action: {_sample['action'].shape}"
    )

    # ── 3. 构建任务描述 (tasks) ──────────────────────────────────────────────
    # 整个微调过程只使用同一个任务描述，预先计算文字 embedding
    logging.info(f"正在编码任务描述: '{task_desc}'")
    tasks = model.create_tasks(texts=[task_desc] * FLAGS.batch_size)

    # ── 4. 创建优化器（冻结主干，只训练 action head）────────────────────────
    #
    # 官方 head_only 模式的 frozen_keys：("octo_transformer.*",)
    # 这会冻结 transformer、视觉 tokenizer、语言 tokenizer 等所有主干参数。
    # 只有 "heads.*"（含 "heads.action.*"）会被更新。
    #
    lr_schedule = optax.join_schedules(
        schedules=[
            optax.linear_schedule(0.0, FLAGS.learning_rate, FLAGS.warmup_steps),
            optax.constant_schedule(FLAGS.learning_rate),
        ],
        boundaries=[FLAGS.warmup_steps],
    )
    base_tx = optax.adamw(lr_schedule, weight_decay=0.01)

    frozen_keys = ("octo_transformer.*",)
    tx = freeze_weights(base_tx, model.params, frozen_keys)

    train_state = TrainState.create(
        rng=jax.random.PRNGKey(FLAGS.seed),
        model=model,
        tx=tx,
    )
    logging.info("优化器创建完成，action head 设为可训练，主干已冻结。")

    # ── 5. 损失函数 & 训练步 ────────────────────────────────────────────────
    def loss_fn(params, batch, dropout_rng, train=True):
        """行为克隆损失：让 action head 预测 demo 中的归一化动作。"""
        bound = model.module.bind({"params": params}, rngs={"dropout": dropout_rng})

        # 用冻结的主干计算 transformer 输出（梯度不会传到冻结参数）
        transformer_outputs = bound.octo_transformer(
            batch["observation"],
            batch["task"],
            batch["observation"]["timestep_pad_mask"],
            train=train,
        )

        # action head 的内置 loss（MSE / diffusion ELBO，取决于预训练配置）
        action_loss, action_metrics = bound.heads["action"].loss(
            transformer_outputs,
            batch["action"],               # (B, action_horizon, action_dim)，已归一化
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

    # ── 6. 训练循环 ──────────────────────────────────────────────────────────
    save_dir = os.path.abspath(FLAGS.save_dir)   # orbax 要求绝对路径
    os.makedirs(save_dir, exist_ok=True)
    logging.info(f"开始微调，共 {FLAGS.num_steps} 步...")

    pbar = tqdm(range(1, FLAGS.num_steps + 1), desc="SFT 训练", ncols=100)
    for step in pbar:
        # 采样 batch 并注入任务描述
        batch = loader.sample_batch(FLAGS.batch_size, rng_np)
        batch["task"] = tasks   # 每个 batch 复用同一个任务 embedding

        train_state, loss, info = train_step(train_state, batch)

        if step % FLAGS.log_interval == 0:
            loss_val = float(jax.device_get(loss))
            pbar.set_postfix(loss=f"{loss_val:.5f}")

        if step % FLAGS.save_interval == 0 or step == FLAGS.num_steps:
            # 将我们的动作统计写入模型，评估时用于反归一化到仿真动作空间
            ds_stats = {"sim_demos": loader.get_dataset_statistics()}
            saved_model = train_state.model.replace(dataset_statistics=ds_stats)
            saved_model.save_pretrained(
                step=step,
                checkpoint_path=save_dir,
            )
            logging.info(f"  checkpoint 已保存 → {save_dir}  (step={step})")

    logging.info("微调完成！")
    logging.info(
        f"评估时使用:\n"
        f"  python eval_octo_sft.py "
        f"--exp_name={FLAGS.exp_name} "
        f"--sft_checkpoint={FLAGS.save_dir} "
        f'--task_desc="{task_desc}"'
    )


if __name__ == "__main__":
    app.run(main)
