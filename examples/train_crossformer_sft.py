"""
CrossFormer 监督微调 (SFT) 训练脚本
只微调 single_arm Action Head，冻结 Transformer 主干。

原理
----
- 加载预训练 CrossFormer (130M 参数, CoRL 2024)
- CrossFormer 基于 Octo 代码库构建，API 几乎一致
- Action Head 使用 L1 回归 loss（非 Octo 的 diffusion loss）
- 主干 (crossformer_transformer.*) 完全冻结，不更新
- 只训练 single_arm head（action_dim=7, action_horizon=4）

Checkpoint 下载
--------------
请确保 CrossFormer checkpoint 已完整下载到本地（包含 300000/default/ 子目录）。
如果只有 config.json 等元数据文件，需要在服务器上执行：

    pip install huggingface_hub
    huggingface-cli download rail-berkeley/crossformer \
        --local-dir examples/experiments/crossformer

或者在代码中使用 hf:// 自动下载（需要服务器能联网）：
    --pretrained_path="hf://rail-berkeley/crossformer"


export PYTHONPATH=/remote-home/iot_sunjunlun/my_project/conrft/conrft-main/crossformer:$PYTHONPATH
pip install "setuptools<70" --trusted-host mirrors.zju.edu.cn

用法（在 examples/ 目录下运行，每个任务单独执行一次）
------------------------------------------------------
# task1: 抓取红色方块（50 demos）
python train_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_lift_cube_sim_50_demos.pkl \
    --save_dir=crossformer_sft_ckpt/task1_cube \
    --num_steps=20000

# task1: 抓取 bread（50 demos）
python train_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_bread_lift_50_demos.pkl \
    --save_dir=crossformer_sft_ckpt/task1_bread \
    --task_desc="Pick up the bread" \
    --num_steps=20000

# task1: 抓取 cereal（50 demos）
python train_crossformer_sft.py \
    --exp_name=task1_lift_cube_sim \
    --demo_path=demo_data/task1_cereal_lift_50_demos.pkl \
    --save_dir=crossformer_sft_ckpt/task1_cereal \
    --task_desc="Pick up the cereal" \
    --num_steps=20000

# task2: 放置 can（100 demos）
python train_crossformer_sft.py \
    --exp_name=task2_pick_place_sim \
    --demo_path=demo_data/task2_pick_place_sim_100_demos.pkl \
    --save_dir=crossformer_sft_ckpt/task2_can \
    --task_desc="Pick up the can and place it in the bin" \
    --num_steps=20000


# task2: 放置 milk（100 demos）
python train_crossformer_sft.py \
    --exp_name=task2_pick_place_sim \
    --demo_path=demo_data/task2_milk_100_demos.pkl \
    --save_dir=crossformer_sft_ckpt/task2_milk \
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
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from crossformer.model.crossformer_model import CrossFormerModel
from crossformer.utils.train_utils import freeze_weights, TrainState

from experiments.mappings import CONFIG_MAPPING
from data_util_sft import PKLDemoLoader

FLAGS = flags.FLAGS

# ── 必填参数 ────────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "exp_name", None,
    "实验名称，对应 experiments/mappings.py 中的 key，"
    "用于读取默认 task_desc。"
)
flags.DEFINE_string(
    "demo_path", None,
    "PKL demo 文件路径，例如 demo_data/task1_cube_lift_50_demos.pkl。"
)
flags.DEFINE_string(
    "save_dir", None,
    "微调后 checkpoint 的保存目录，例如 crossformer_sft_ckpt/task1_cube。"
)

# ── 可选覆盖参数 ────────────────────────────────────────────────────────────
flags.DEFINE_string(
    "task_desc", None,
    "任务文字描述（若不填则使用 config.task_desc）。"
)
flags.DEFINE_string(
    "pretrained_path", None,
    "预训练 CrossFormer checkpoint 路径。"
    "若不填则使用 experiments/crossformer 目录。"
    "也可用 hf://rail-berkeley/crossformer 自动下载。"
)

# ── 训练超参 ────────────────────────────────────────────────────────────────
flags.DEFINE_integer("num_steps", 10000, "训练总步数。")
flags.DEFINE_integer("batch_size", 64, "batch 大小。")
flags.DEFINE_float("learning_rate", 3e-5, "峰值学习率。")
flags.DEFINE_integer("warmup_steps", 200, "学习率 warmup 步数。")
flags.DEFINE_integer("save_interval", 2000, "每隔多少步保存一次 checkpoint。")
flags.DEFINE_integer("log_interval", 100, "每隔多少步打印一次 loss。")
flags.DEFINE_integer("seed", 42, "随机种子。")

# ── CrossFormer action head ─────────────────────────────────────────────────
# CrossFormer 有多个 head: bimanual / nav / quadruped / single_arm
# 我们的 7 自由度单臂操控使用 single_arm head (action_dim=7, horizon=4)
HEAD_NAME = "single_arm"


def adapt_batch_for_crossformer(batch):
    obs = batch["observation"]

    import jax.image as jimage

    # 主相机 256→224
    img_p = obs["image_primary"]                  # (B, 1, 256, 256, 3)
    B, T = img_p.shape[0], img_p.shape[1]
    img_p_224 = jimage.resize(img_p.reshape(B*T, 256, 256, 3),
                              (B*T, 224, 224, 3), method="linear").reshape(B, T, 224, 224, 3)

    # 手腕相机 128→224
    img_w = obs["image_wrist"]                    # (B, 1, 128, 128, 3)
    img_w_224 = jimage.resize(img_w.reshape(B*T, 128, 128, 3),
                              (B*T, 224, 224, 3), method="linear").reshape(B, T, 224, 224, 3)

    batch["observation"] = {
        "image_primary":     img_p_224,
        "image_left_wrist":  img_w_224,
        "timestep_pad_mask": obs["timestep_pad_mask"],
    }
    return batch


def main(_):
    # ── 0. 参数校验 ─────────────────────────────────────────────────────────
    assert FLAGS.exp_name is not None, "请指定 --exp_name。"
    assert FLAGS.demo_path is not None, "请指定 --demo_path。"
    assert FLAGS.save_dir is not None, "请指定 --save_dir。"
    assert FLAGS.exp_name in CONFIG_MAPPING, (
        f"exp_name='{FLAGS.exp_name}' 不在 CONFIG_MAPPING 中，"
        f"可用：{list(CONFIG_MAPPING.keys())}"
    )

    config = CONFIG_MAPPING[FLAGS.exp_name]()
    task_desc = FLAGS.task_desc or config.task_desc

    # CrossFormer checkpoint 默认路径
    default_cf_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "experiments", "crossformer"
    )
    crossformer_path = FLAGS.pretrained_path or default_cf_path

    logging.info("=" * 60)
    logging.info(f"exp_name          : {FLAGS.exp_name}")
    logging.info(f"task_desc         : {task_desc}")
    logging.info(f"demo_path         : {FLAGS.demo_path}")
    logging.info(f"crossformer_path  : {crossformer_path}")
    logging.info(f"save_dir          : {FLAGS.save_dir}")
    logging.info(f"num_steps         : {FLAGS.num_steps}")
    logging.info(f"batch_size        : {FLAGS.batch_size}")
    logging.info(f"learning_rate     : {FLAGS.learning_rate}")
    logging.info(f"action head       : {HEAD_NAME}")
    logging.info("=" * 60)

    # ── 1. 加载预训练 CrossFormer 模型 ────────────────────────────────────────
    logging.info("正在加载预训练 CrossFormer 模型...")
    model = CrossFormerModel.load_pretrained(crossformer_path)

    # 从模型配置读取 action head 参数
    action_head_kwargs = model.config["model"]["heads"][HEAD_NAME]["kwargs"]
    action_horizon = int(action_head_kwargs["action_horizon"])
    action_dim = int(action_head_kwargs["action_dim"])
    logging.info(f"CrossFormer {HEAD_NAME} head: action_horizon={action_horizon}, action_dim={action_dim}")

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
    logging.info(f"正在编码任务描述: '{task_desc}'")
    tasks = model.create_tasks(texts=[task_desc] * FLAGS.batch_size)

    # ── 4. 创建优化器（冻结主干，只训练 action head）────────────────────────
    lr_schedule = optax.join_schedules(
        schedules=[
            optax.linear_schedule(0.0, FLAGS.learning_rate, FLAGS.warmup_steps),
            optax.constant_schedule(FLAGS.learning_rate),
        ],
        boundaries=[FLAGS.warmup_steps],
    )
    base_tx = optax.adamw(lr_schedule, weight_decay=0.01)

    # 冻结 CrossFormer transformer 主干，只更新 heads.*
    frozen_keys = ("crossformer_transformer.*",)
    tx = freeze_weights(base_tx, model.params, frozen_keys)

    train_state = TrainState.create(
        rng=jax.random.PRNGKey(FLAGS.seed),
        model=model,
        tx=tx,
    )
    logging.info("优化器创建完成，single_arm action head 设为可训练，主干已冻结。")

    # ── 5. 损失函数 & 训练步 ────────────────────────────────────────────────
    def loss_fn(params, batch, dropout_rng, train=True):
        """行为克隆损失：L1 回归让 single_arm head 预测 demo 中的归一化动作。"""
        bound = model.module.bind({"params": params}, rngs={"dropout": dropout_rng})

        # 用冻结的主干计算 transformer 输出
        transformer_outputs = bound.crossformer_transformer(
            batch["observation"],
            batch["task"],
            batch["observation"]["timestep_pad_mask"],
            train=train,
        )

        # single_arm head 的 L1 loss
        action_loss, action_metrics = bound.heads[HEAD_NAME].loss(
            transformer_outputs,
            batch["action"],  # (B, 1, action_horizon, action_dim)，已归一化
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
    save_dir = os.path.abspath(FLAGS.save_dir)  # orbax 要求绝对路径
    os.makedirs(save_dir, exist_ok=True)
    logging.info(f"开始微调，共 {FLAGS.num_steps} 步...")

    pbar = tqdm(range(1, FLAGS.num_steps + 1), desc="CrossFormer SFT", ncols=100)
    for step in pbar:
        # 采样 batch → 转换为 CrossFormer 格式 → 注入任务描述
        batch = loader.sample_batch(FLAGS.batch_size, rng_np)
        batch = adapt_batch_for_crossformer(batch)
        batch["task"] = tasks

        train_state, loss, info = train_step(train_state, batch)

        if step % FLAGS.log_interval == 0:
            loss_val = float(jax.device_get(loss))
            pbar.set_postfix(loss=f"{loss_val:.5f}")

        if step % FLAGS.save_interval == 0 or step == FLAGS.num_steps:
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
        f"  python eval_crossformer_sft.py "
        f"--exp_name={FLAGS.exp_name} "
        f"--sft_checkpoint={FLAGS.save_dir} "
        f'--task_desc="{task_desc}"'
    )


if __name__ == "__main__":
    app.run(main)
