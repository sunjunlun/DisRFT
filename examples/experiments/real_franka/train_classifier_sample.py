"""
训练奖励分类器（含离线数据下采样 + 保存最好权重 + 详细测试指标）
========================================================
用法 (在 examples/ 目录下运行):
    python experiments/real_franka/train_classifier_sample.py  --object_type=tomato --num_steps=2000

说明:
    - 读取 data/<object_type>/classifier_data/ 下的成功/失败数据（自动跳过损坏 pkl）
    - 【新增】自动进行离线数据下采样，强行限制失败样本数量，解决严重的样本不平衡
    - 按比例划分训练集 / 验证集 / 测试集（成功和失败分别分层划分，保证比例一致）
    - 训练集：完整训练
    - 验证集：每 eval_every 步验证一次，只保存验证准确率最高的权重
    - 测试集：训练结束后加载最好权重评估，输出 overall acc / 每类 precision,recall,F1 / 混淆矩阵
    - 最好权重保存到 data/<object_type>/classifier_ckpt/
"""
import os
print("[DEBUG] before jax: LD_LIBRARY_PATH =", os.environ.get("LD_LIBRARY_PATH"))
import jax
print("[DEBUG] jax devices early:", jax.devices())
import sys
import os
import glob
import pickle as pkl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import jax
from jax import numpy as jnp
import flax.linen as nn
from flax.training import checkpoints
import numpy as np
import optax
from tqdm import tqdm
from absl import app, flags

from serl_launcher.vision.data_augmentations import batched_random_crop
from serl_launcher.networks.reward_classifier import create_classifier

from experiments.real_franka.config import TrainConfig, get_data_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "tomato", "目标物体名称")
flags.DEFINE_integer("num_steps", 2000, "训练步数")
flags.DEFINE_integer("batch_size", 256, "Batch size")
flags.DEFINE_float("val_ratio", 0.15, "验证集比例")
flags.DEFINE_float("test_ratio", 0.15, "测试集比例")
flags.DEFINE_integer("eval_every", 50, "每多少步验证一次")
flags.DEFINE_integer("seed", 0, "随机种子")
# 新增一个参数，方便命令行直接调正负样本比例上限
flags.DEFINE_float("max_neg_ratio", 2.0, "失败样本最多是成功样本的几倍 (默认1:2)")


def load_data(object_type):
    """加载所有 success/failure 数据，返回 list of {observations, labels}，跳过损坏 pkl。"""
    classifier_data_dir = get_data_dir(object_type, "classifier_data")
    all_data = []
    for path in sorted(glob.glob(os.path.join(classifier_data_dir, "*.pkl"))):
        is_success = "success" in os.path.basename(path)
        try:
            trans_list = pkl.load(open(path, "rb"))
        except (EOFError, pkl.UnpicklingError) as e:
            print(f"[WARN] 跳过损坏的 pkl: {os.path.basename(path)} ({e})")
            continue
        for trans in trans_list:
            obs = trans["observations"]
            if "images" in obs.keys():
                continue
            all_data.append({"observations": obs, "labels": 1 if is_success else 0})
    return all_data


def split_data(all_data, val_ratio, test_ratio, seed):
    """成功/失败分别分层划分，保证每个 split 的正负比例一致。"""
    rng = np.random.RandomState(seed)
    pos = [d for d in all_data if d["labels"] == 1]
    neg = [d for d in all_data if d["labels"] == 0]

    train, val, test = [], [], []
    for data in (pos, neg):
        rng.shuffle(data)
        n = len(data)
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        n_train = n - n_val - n_test
        train.extend(data[:n_train])
        val.extend(data[n_train:n_train + n_val])
        test.extend(data[n_train + n_val:])
    return train, val, test


def make_obs_batch(data_chunk):
    """把 list of transitions 转成 observations batch dict。"""
    keys = data_chunk[0]["observations"].keys()
    batch = {}
    for k in keys:
        arr = np.stack([d["observations"][k] for d in data_chunk])
        if k != "state":
            # 加 T=1 时间维度，匹配 create_classifier 的 enable_stacking=True
            arr = arr[:, None, ...]  # (B, H, W, C) -> (B, 1, H, W, C)
        batch[k] = arr
    return batch


def sample_batch(train_pos, train_neg, batch_size, rng):
    """随机采样一个 batch，正负各一半。"""
    half = batch_size // 2
    pos_idx = rng.choice(len(train_pos), half, replace=True)
    neg_idx = rng.choice(len(train_neg), batch_size - half, replace=True)
    chunk = [train_pos[i] for i in pos_idx] + [train_neg[i] for i in neg_idx]
    obs = make_obs_batch(chunk)
    labels = jnp.array([d["labels"] for d in chunk], dtype=jnp.float32)[..., None]
    return obs, labels


def evaluate(classifier, data, batch_size):
    """全量评估数据列表，返回准确率（轻量版，供训练中验证使用）。"""
    if len(data) == 0:
        return 0.0
    total = 0
    correct = 0
    for i in range(0, len(data), batch_size):
        chunk = data[i:i + batch_size]
        obs = make_obs_batch(chunk)
        labels = jnp.array([d["labels"] for d in chunk], dtype=jnp.float32)[..., None]
        logits = classifier.apply_fn({"params": classifier.params}, obs, train=False)
        pred = (nn.sigmoid(logits) >= 0.5)
        correct += int(jnp.sum(pred == labels))
        total += len(chunk)
    return correct / total


def evaluate_detailed(classifier, data, batch_size):
    """全量评估，返回 overall_acc、每类 precision/recall/f1、混淆矩阵。

    正类 = 成功(label=1)，负类 = 失败(label=0)。
    """
    if len(data) == 0:
        return {
            "acc": 0.0, "n": 0,
            "pos": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
            "neg": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
            "confusion": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
        }

    all_pred, all_label = [], []
    for i in range(0, len(data), batch_size):
        chunk = data[i:i + batch_size]
        obs = make_obs_batch(chunk)
        labels = jnp.array([d["labels"] for d in chunk], dtype=jnp.float32)[..., None]
        logits = classifier.apply_fn({"params": classifier.params}, obs, train=False)
        pred = (nn.sigmoid(logits) >= 0.5).astype(jnp.float32)
        all_pred.append(np.asarray(pred).reshape(-1))
        all_label.append(np.asarray(labels).reshape(-1))

    pred = np.concatenate(all_pred)  # 0/1
    label = np.concatenate(all_label)  # 0/1

    # 混淆矩阵（正类=1=成功）
    tp = int(((pred == 1) & (label == 1)).sum())
    tn = int(((pred == 0) & (label == 0)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    fn = int(((pred == 0) & (label == 1)).sum())

    def _prf(tp_, fp_, fn_):
        precision = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        recall = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        return precision, recall, f1

    # 正类(成功)：tp / fp / fn
    pos_p, pos_r, pos_f1 = _prf(tp, fp, fn)
    # 负类(失败)：把负类当正类看，tp'=tn, fp'=fn, fn'=fp
    neg_p, neg_r, neg_f1 = _prf(tn, fn, fp)

    acc = float((pred == label).mean())
    return {
        "acc": acc,
        "n": len(data),
        "pos": {"precision": pos_p, "recall": pos_r, "f1": pos_f1,
                "support": int((label == 1).sum())},
        "neg": {"precision": neg_p, "recall": neg_r, "f1": neg_f1,
                "support": int((label == 0).sum())},
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def main(_):
    config = TrainConfig(object_type=FLAGS.object_type)
    env = config.get_environment(
        fake_env=True, save_video=False, classifier=False, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )

    # ==========================================
    # 1. 加载数据
    # ==========================================
    all_data = load_data(FLAGS.object_type)
    if len(all_data) == 0:
        raise FileNotFoundError(
            f"未找到有效分类器数据，请先运行 record_classifier_data_smooth.py "
            f"--object_type={FLAGS.object_type}"
        )

    # ==========================================
    # 2. 离线下采样，解决严重的样本不平衡
    # ==========================================
    pos_data = [d for d in all_data if d["labels"] == 1]
    neg_data = [d for d in all_data if d["labels"] == 0]

    num_pos = len(pos_data)
    max_neg = int(num_pos * FLAGS.max_neg_ratio)

    if len(neg_data) > max_neg:
        print(f"⚠️ 发现不平衡数据: 成功 {num_pos} 条, 失败 {len(neg_data)} 条")
        print(f"--> 按 1:{FLAGS.max_neg_ratio} 比例，随机抽取 {max_neg} 条失败样本参与训练...")
        rng = np.random.RandomState(FLAGS.seed)
        sampled_neg_indices = rng.choice(len(neg_data), max_neg, replace=False)
        neg_data = [neg_data[i] for i in sampled_neg_indices]

    all_data = pos_data + neg_data
    print(f"✅ 下采样后用于划分的数据: 成功 {len(pos_data)} 条, 失败 {len(neg_data)} 条")

    # ==========================================
    # 3. 划分数据集
    # ==========================================
    train, val, test = split_data(all_data, FLAGS.val_ratio, FLAGS.test_ratio, FLAGS.seed)
    print(f"数据量: 总 {len(all_data)} | 训练 {len(train)} | 验证 {len(val)} | 测试 {len(test)}")

    train_pos = [d for d in train if d["labels"] == 1]
    train_neg = [d for d in train if d["labels"] == 0]
    if len(train_pos) == 0 or len(train_neg) == 0:
        raise ValueError(f"训练集正负样本不平衡: 成功 {len(train_pos)}, 失败 {len(train_neg)}")

    # 初始化 classifier（用 train 的一个 batch 作为 sample）
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, key = jax.random.split(rng)
    sample_obs, _ = sample_batch(train_pos, train_neg, FLAGS.batch_size, np.random.RandomState(0))
    classifier = create_classifier(key, sample_obs, config.classifier_keys)

    def data_augmentation_fn(rng, observations):
        observations = dict(observations)
        for pixel_key in config.classifier_keys:
            observations[pixel_key] = batched_random_crop(
                observations[pixel_key], rng, padding=4, num_batch_dims=2
            )
        return observations

    @jax.jit
    def train_step(state, batch_obs, batch_labels, key):
        def loss_fn(params):
            logits = state.apply_fn(
                {"params": params}, batch_obs, rngs={"dropout": key}, train=True,
            )
            return optax.sigmoid_binary_cross_entropy(logits, batch_labels).mean()

        grad_fn = jax.value_and_grad(loss_fn)
        loss, grads = grad_fn(state.params)
        logits = state.apply_fn(
            {"params": state.params}, batch_obs, train=False, rngs={"dropout": key},
        )
        accuracy = jnp.mean((nn.sigmoid(logits) >= 0.5) == batch_labels)
        return state.apply_gradients(grads=grads), loss, accuracy

    # ==========================================
    # 4. 训练循环
    # ==========================================
    best_val_acc = 0.0
    ckpt_dir = get_data_dir(FLAGS.object_type, "classifier_ckpt")
    np_rng = np.random.RandomState(FLAGS.seed)

    for step in tqdm(range(FLAGS.num_steps), desc="训练分类器"):
        batch_obs, batch_labels = sample_batch(
            train_pos, train_neg, FLAGS.batch_size, np_rng
        )
        rng, key = jax.random.split(rng)
        batch_obs = data_augmentation_fn(key, batch_obs)
        rng, key = jax.random.split(rng)
        classifier, train_loss, train_acc = train_step(
            classifier, batch_obs, batch_labels, key
        )

        # 定期验证，保存最好权重
        if (step + 1) % FLAGS.eval_every == 0:
            val_acc = evaluate(classifier, val, FLAGS.batch_size)
            print(
                f"Step {step + 1}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_acc={val_acc:.4f} (best={best_val_acc:.4f})"
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                checkpoints.save_checkpoint(ckpt_dir, classifier, step=step + 1, overwrite=True)
                print(f"  -> 保存最好权重 (val_acc={val_acc:.4f})")

    # 训练结束时，若最后一步不是 eval_every 的倍数，补一次验证并可能保存
    if FLAGS.num_steps % FLAGS.eval_every != 0:
        val_acc = evaluate(classifier, val, FLAGS.batch_size)
        print(f"[补评估] Step {FLAGS.num_steps}: val_acc={val_acc:.4f} (best={best_val_acc:.4f})")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoints.save_checkpoint(ckpt_dir, classifier, step=FLAGS.num_steps, overwrite=True)
            print(f"  -> 保存最好权重 (val_acc={val_acc:.4f})")

    # ==========================================
    # 5. 测试集评估前，加载验证集最好的权重
    # ==========================================
    if os.path.exists(ckpt_dir) and os.listdir(ckpt_dir):
        classifier = checkpoints.restore_checkpoint(ckpt_dir, target=classifier)
        print("已加载验证集最好的权重用于测试集评估")
    else:
        print("[WARN] 未找到任何 checkpoint，将使用最后一步权重进行测试")

    # ==========================================
    # 6. 测试集详细指标评估
    # ==========================================
    m = evaluate_detailed(classifier, test, FLAGS.batch_size)
    print(f"\n训练完成。最好验证准确率: {best_val_acc:.4f}")
    print(f"最好权重已保存到: {ckpt_dir}")
    print("=" * 60)
    print(f"测试集样本数: {m['n']}  |  Overall Accuracy: {m['acc']:.4f}")
    print("-" * 60)
    print(f"{'类别':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    print(f"{'成功(1)':<10}{m['pos']['precision']:>10.4f}{m['pos']['recall']:>10.4f}"
          f"{m['pos']['f1']:>10.4f}{m['pos']['support']:>10d}")
    print(f"{'失败(0)':<10}{m['neg']['precision']:>10.4f}{m['neg']['recall']:>10.4f}"
          f"{m['neg']['f1']:>10.4f}{m['neg']['support']:>10d}")
    print("-" * 60)
    c = m["confusion"]
    print("混淆矩阵 (行=真实, 列=预测):")
    print(f"              预测成功  预测失败")
    print(f"  真实成功      {c['tp']:>6d}    {c['fn']:>6d}")
    print(f"  真实失败      {c['fp']:>6d}    {c['tn']:>6d}")
    print("=" * 60)


if __name__ == "__main__":
    app.run(main)