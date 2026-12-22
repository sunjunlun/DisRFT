#!/usr/bin/env python3
"""
inference_server.py -- GPU 服务器端脚本（4 种模式，每次用完自动退出）
====================================================================
运行在远程 GPU 服务器上，通过 --mode 切换功能:

  模式1: 离线训练（不需要 Ubuntu PC 参与，跑完自动退出）
    cd /remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples

    python experiments/real_franka/inference_server.py \
        --mode=pretrain \
        --object_type=mangosteen \
        --pretrain_steps=80000 \
        --q_weight=0.05 \
        --bc_weight=1.0 \
        --smooth_weight=0 \
        --v_min=0 \
        --use_divl=False \
        --gamma=0.99 \
        --reward_scale=1.0 \
        --reward_bias=0.0 \
        --seed=36 \
        --checkpoint_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/checkpoints/mangosteen-base' \
        --demo_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/mangosteen/demo_data'

  模式2: 离线评估（启动后等 Ubuntu PC 的 robot_client 连接，评估完自动退出）
    python experiments/real_franka/inference_server.py \
        --mode=eval \
        --object_type=tomato \
        --checkpoint_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/checkpoints/tomato-15-q005-base' \
        --checkpoint_step=80000 \
        --port=8000

  模式3: 在线训练（启动后等 robot_client 连接并发数据，Ctrl+C 停止后保存退出）
    python experiments/real_franka/inference_server.py \
        --mode=online \
        --object_type=pepper \
        --checkpoint_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/checkpoints/pepper' \
        --demo_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/pepper/demo_data' \
        --port=8000 \
        --pretrain_steps=80000 \
        --q_weight=0.1 \
        --bc_weight=1.0 \
        --smooth_weight=0.001 \
        --v_min=0 \
        --use_divl=True \
        --gamma=0.99 \
        --reward_scale=1.0 \
        --reward_bias=0.0 \
        --seed=36

  模式4: 在线评估（与模式2相同，只是加载的是在线阶段的 checkpoint）
    python experiments/real_franka/inference_server.py \
        --mode=eval \
        --object_type=tomato \
        --checkpoint_path='/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/checkpoints/tomato-15-q005' \
        --checkpoint_step=120455 \
        --port=8000

依赖: pip install fastapi uvicorn json-numpy
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import glob
import json
import threading
import time
import traceback
import pickle as pkl
import signal

import json_numpy
json_numpy.patch()

import jax
import jax.numpy as jnp
import numpy as np
from absl import app, flags
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
import uvicorn
from flax.training import checkpoints
from flax.core import frozen_dict
import tqdm

from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from serl_launcher.utils.launcher import make_conrft_octo_cp_pixel_agent_single_arm
from serl_launcher.utils.train_utils import concat_batches
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from data_util import add_mc_returns_to_trajectory, add_next_embeddings_to_trajectory
from octo.model.octo_model import OctoModel

from experiments.real_franka.config import TrainConfig, get_data_dir, get_checkpoint_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("mode", "pretrain",
                    "运行模式: pretrain(离线训练) / eval(评估) / online(在线训练)")
flags.DEFINE_string("object_type", "tomato", "目标物体名称")
flags.DEFINE_multi_string(
    "demo_path", None,
    "demo 数据路径（.pkl 文件或目录，可多个；不指定则自动搜索 demo_data）")
flags.DEFINE_string("checkpoint_path", None, "checkpoint 保存/加载路径（不指定则自动生成）")
flags.DEFINE_integer("checkpoint_step", 0, "加载指定步数的 checkpoint（0 表示加载最新）")
flags.DEFINE_integer("pretrain_steps", 20000, "离线预训练步数")
flags.DEFINE_float("q_weight", 0.1, "Q loss 权重（离线阶段）")
flags.DEFINE_float("bc_weight", 1.0, "BC loss 权重（离线阶段）")
flags.DEFINE_float("smooth_weight", 0.01, "动作平滑正则项权重")
flags.DEFINE_float("v_min", 0, "分布式 V 网络支撑集最小值")
flags.DEFINE_boolean("use_divl", True, "是否使用分布式 V 网络 (DIVL)")
flags.DEFINE_float("gamma", 0.99, "return discount")
flags.DEFINE_float("reward_scale", 1.0, "reward scale")
flags.DEFINE_float("reward_bias", 0.0, "reward bias")
flags.DEFINE_integer("seed", 36, "随机种子")
flags.DEFINE_string("host", "0.0.0.0", "服务器监听地址")
flags.DEFINE_integer("port", 8000, "服务器端口")
flags.DEFINE_boolean("debug", False, "调试模式")

# ============================================================
# 全局状态
# ===================================1=========================
agent = None
tasks = None
octo_model = None
config = None
sampling_rng = None
replay_buffer = None
demo_buffer = None
online_transitions = []  # 在线采集的原始 transition（用于周期落盘 buffer）
should_stop = False  # 用于通知在线训练停止

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)

webapp = FastAPI()


def json_response(obj):
    return Response(content=json_numpy.dumps(obj), media_type="application/json")


# ============================================================
# HTTP 接口（eval 和 online 模式使用）
# ============================================================
@webapp.post("/query")
async def query(payload: dict):
    """接收观测，返回动作"""
    global agent, tasks, sampling_rng
    try:
        obs = payload["observation"]

        # client 端把 ndarray 转成了 list（JSON 传输），这里递归恢复成 ndarray。
        # 不能用 jax.tree_map：它会把 list 当 pytree 递归展开，导致图像仍是 list。
        def _restore(x):
            if isinstance(x, dict):
                return {k: _restore(v) for k, v in x.items()}
            if isinstance(x, list):
                arr = np.array(x)
                if arr.ndim >= 3:        # 图像 → uint8
                    return arr.astype(np.uint8)
                elif arr.dtype.kind == 'f' or '.' in str(arr.flat[0]):
                    return arr.astype(np.float32)  # 浮点 state → float32
                else:
                    return arr
            return x

        obs = _restore(obs)

        # ---- 加这段调试打印（只打印第一次） ----
        if not hasattr(query, '_printed'):
            query._printed = True
            print("\n===== 实时观测调试信息 =====")
            for k, v in obs.items():
                if isinstance(v, np.ndarray):
                    print(f"  {k}: shape={v.shape}, dtype={v.dtype}, "
                          f"min={v.min():.4f}, max={v.max():.4f}")
                elif isinstance(v, dict):
                    for k2, v2 in v.items():
                        if isinstance(v2, np.ndarray):
                            print(f"  {k}.{k2}: shape={v2.shape}, dtype={v2.dtype}, "
                                  f"min={v2.min():.4f}, max={v2.max():.4f}")
            print("===========================\n")
        # ---- 调试打印结束 ----



        obs = jax.tree_map(lambda x: jnp.asarray(x), obs)

        sampling_rng, key = jax.random.split(sampling_rng)
        actions, action_embeddings = agent.sample_actions(
            observations=jax.device_put(obs, sharding.replicate()),
            tasks=jax.device_put(tasks, sharding.replicate()),
            seed=jax.device_put(key, sharding.replicate()),
            argmax=False,
        )
        actions_np = np.asarray(jax.device_get(actions))
        embeddings_np = jax.tree_map(
            lambda x: np.asarray(jax.device_get(x)), action_embeddings)

        return json_response({
            "actions": actions_np,
            "embeddings": embeddings_np,
        })
    except Exception:
        traceback.print_exc()
        return JSONResponse({"error": traceback.format_exc()}, status_code=500)


@webapp.post("/get_status")
async def get_status(payload: dict = None):
    """返回当前状态"""
    return {"status": "ok", "mode": FLAGS.mode}


@webapp.post("/send_trajectory")
async def send_trajectory(payload: dict):
    """接收一整条轨迹，写入 replay buffer（online 模式使用）"""
    global replay_buffer, online_transitions
    try:
        trajectory = payload["trajectory"]
        for transition in trajectory:
            transition = jax.tree_map(lambda x: np.array(x), transition)
            # 补缺失字段
            if "prev_action" not in transition:
                transition["prev_action"] = np.zeros_like(transition["actions"])
            if "embeddings" not in transition:
                transition["embeddings"] = np.zeros(384, dtype=np.float32)
            if "next_embeddings" not in transition:
                transition["next_embeddings"] = np.zeros(384, dtype=np.float32)
            if "mc_returns" not in transition:
                transition["mc_returns"] = 0.0
            if "grasp_penalty" not in transition:
                transition["grasp_penalty"] = 0.0
            replay_buffer.insert(transition)
            online_transitions.append(transition)
        return {"status": "ok", "buffer_size": len(replay_buffer)}
    except Exception:
        traceback.print_exc()
        return JSONResponse({"error": traceback.format_exc()}, status_code=500)


@webapp.post("/shutdown")
async def shutdown(payload: dict = None):
    """robot_client 通知服务器：任务完成，可以退出了"""
    global should_stop
    should_stop = True
    return {"status": "shutting_down"}


# ============================================================
# 工具函数
# ============================================================
def _create_batch_tasks(data_dict, batch_size):
    batch_dict = {}
    for key, value in data_dict.items():
        if isinstance(value, dict):
            batch_dict[key] = {
                k: np.tile(v, (batch_size, *([1] * (v.ndim - 1))))
                for k, v in value.items()
            }
        else:
            batch_dict[key] = np.tile(
                value, (batch_size, *([1] * (value.ndim - 1)))
            )
    return batch_dict


def _resolve_demo_files(demo_paths):
    """把 --demo_path 展开成具体的 .pkl 文件列表。

    每个 path 支持两种形式：
        - 单个 .pkl 文件 → 直接使用
        - 一个目录       → 自动加载该目录下所有 *.pkl
    这样既可以直接指定文件，也可以直接指定 demo_data 目录。
    """
    files = []
    for p in demo_paths:
        if os.path.isdir(p):
            matched = sorted(glob.glob(os.path.join(p, "*.pkl")))
            if not matched:
                print(f"[WARN] 目录下没有 .pkl 文件: {p}")
            files.extend(matched)
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"[WARN] demo 路径不存在（既不是文件也不是目录）: {p}")
    return files


# ============================================================
# 初始化
# ============================================================
def _init_agent(need_demo=True):
    """初始化 agent，可选加载 demo 数据"""
    global agent, tasks, octo_model, config, sampling_rng
    global replay_buffer, demo_buffer

    config = TrainConfig(object_type=FLAGS.object_type)
    checkpoint_path = FLAGS.checkpoint_path or get_checkpoint_dir(FLAGS.object_type)

    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    # 加载 Octo 模型
    print(f"加载 Octo 模型: {config.octo_path}")
    octo_model = OctoModel.load_pretrained(config.octo_path)
    tasks = octo_model.create_tasks(texts=[config.task_desc])

    # 创建 fake env 获取 observation/action space
    env = config.get_environment(
        fake_env=True, save_video=False, classifier=False, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )

    # 创建 agent
    print("创建 agent...")
    agent = make_conrft_octo_cp_pixel_agent_single_arm(
        seed=FLAGS.seed,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
        sample_tasks=tasks,
        octo_model=octo_model,
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
        discount=config.discount,
        fix_gripper=(config.setup_mode == "single-arm-fixed-gripper"),
        q_weight=FLAGS.q_weight,
        bc_weight=FLAGS.bc_weight,
        smooth_weight=FLAGS.smooth_weight,
        use_divl=FLAGS.use_divl,
        v_min=FLAGS.v_min,
    )

    # 加载 checkpoint
    if os.path.exists(checkpoint_path):
        if FLAGS.checkpoint_step > 0:
            ckpt = checkpoints.restore_checkpoint(
                checkpoint_path, agent.state, step=FLAGS.checkpoint_step)
            agent = agent.replace(state=ckpt)
            print(f"加载 checkpoint: step={FLAGS.checkpoint_step}")
        else:
            latest = checkpoints.latest_checkpoint(checkpoint_path)
            if latest:
                step_num = int(os.path.basename(latest)[11:])
                ckpt = checkpoints.restore_checkpoint(
                    checkpoint_path, agent.state, step=step_num)
                agent = agent.replace(state=ckpt)
                print(f"加载最新 checkpoint: step={step_num}")

    # 把 agent 复制到所有 GPU，与 get_iterator(device=sharding.replicate()) 的 batch 对齐。
    # 否则多卡机器上 update_calql 会报 "incompatible devices"（agent 在 [0]、batch 在 [0,1]）。
    agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())

    # 加载 demo 数据
    if need_demo:
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space, env.action_space,
            capacity=50000, image_keys=config.image_keys,
            include_octo_embeddings=True,
            include_mc_returns=True,
            include_grasp_penalty=True,
        )
        if FLAGS.demo_path:
            # --demo_path 可以是 .pkl 文件，也可以是目录（自动加载目录下所有 .pkl）
            demo_files = _resolve_demo_files(FLAGS.demo_path)
        else:
            demo_dir = get_data_dir(FLAGS.object_type, "demo_data")
            demo_files = sorted(glob.glob(os.path.join(demo_dir, "*.pkl")))

        for demo_path in demo_files:
            print(f"加载 demo: {demo_path}")
            with open(demo_path, "rb") as f:
                demo_data = pkl.load(f)
            for transition in demo_data:
                # 补缺失字段，避免 insert 时 KeyError
                if "prev_action" not in transition:
                    transition["prev_action"] = np.zeros_like(transition["actions"])
                if "embeddings" not in transition:
                    transition["embeddings"] = np.zeros(384, dtype=np.float32)
                if "next_embeddings" not in transition:
                    transition["next_embeddings"] = np.zeros(384, dtype=np.float32)
                if "mc_returns" not in transition:
                    transition["mc_returns"] = 0.0
                if "grasp_penalty" not in transition:
                    if "infos" in transition and "grasp_penalty" in transition["infos"]:
                        transition["grasp_penalty"] = transition["infos"]["grasp_penalty"]
                    else:
                        transition["grasp_penalty"] = 0.0
                demo_buffer.insert(transition)
        print(f"demo buffer 大小: {len(demo_buffer)}")

    # 创建 replay buffer（online 模式需要）
    replay_buffer = MemoryEfficientReplayBufferDataStore(
        env.observation_space, env.action_space,
        capacity=config.replay_buffer_capacity, image_keys=config.image_keys,
        include_octo_embeddings=True,
        include_mc_returns=True,
        include_grasp_penalty=True,
    )

    # 预热 JIT 编译（agent 已复制到所有 GPU，输入也要用同样的 sharding）
    print("预热 JIT 编译 (首次推理)...")
    dummy_obs = env.observation_space.sample()
    dummy_obs = jax.device_put(jax.tree_map(lambda x: jnp.array(x), dummy_obs), sharding.replicate())
    rng, key = jax.random.split(rng)
    _ = agent.sample_actions(
        observations=dummy_obs,
        tasks=jax.device_put(tasks, sharding.replicate()),
        seed=jax.device_put(key, sharding.replicate()), argmax=False,
    )
    print("初始化完成!\n")


# ============================================================
# 离线训练的 loss 记录与绘图
# ============================================================
_METRIC_KEYS = [
    "step",
    "actor_loss", "q_loss", "bc_loss", "mse",
    "critic_loss", "td_loss", "cql_loss",
    "value_loss", "value_expected_mean", "value_entropy",
    "value_bound_tau", "value_lower_bound", "calql_bound_rate",
]


def _load_metric_history(checkpoint_path, tag="pretrain"):
    """读取之前的 loss 记录（续训时让曲线连续）。没有则返回空。"""
    path = os.path.join(checkpoint_path, f"{tag}_metrics.json")
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            for k in _METRIC_KEYS:
                data.setdefault(k, [])
            print(f"已加载历史 loss 记录: {path}（{len(data['step'])} 个点）")
            return data
        except Exception as e:
            print(f"[WARN] 读取历史 loss 记录失败({e})，重新记录")
    return {k: [] for k in _METRIC_KEYS}


def _save_metric_history(checkpoint_path, metric_history, tag="pretrain"):
    path = os.path.join(checkpoint_path, f"{tag}_metrics.json")
    try:
        os.makedirs(checkpoint_path, exist_ok=True)
        with open(path, "w") as f:
            json.dump(metric_history, f)
    except Exception as e:
        print(f"[WARN] 保存 loss 记录失败: {e}")


def _record_metrics(metric_history, step, update_info, last_step):
    """记录一次 loss（只在 step > last_step 时追加，避免续训重复记录）。"""
    if step <= last_step:
        return
    actor_info = update_info.get("actor", update_info)
    critic_info = update_info.get("critic", {})
    value_info = update_info.get("value", {})
    metric_history["step"].append(int(step))
    for k in ("actor_loss", "q_loss", "bc_loss", "mse"):
        metric_history[k].append(float(actor_info.get(k, 0.0)))
    for k in ("critic_loss", "td_loss", "cql_loss"):
        metric_history[k].append(float(critic_info.get(k, 0.0)))
    for k in ("value_loss", "value_expected_mean", "value_entropy"):
        metric_history[k].append(float(value_info.get(k, 0.0)))
    for k in ("value_bound_tau", "value_lower_bound", "calql_bound_rate"):
        metric_history[k].append(float(critic_info.get(k, 0.0)))


def _plot_pretrain_curves(metric_history, out_dir, tag="pretrain"):
    """把 loss / value / tau 曲线画出来存到 out_dir（tag 区分 pretrain/online 文件名）。"""
    steps = metric_history.get("step", [])
    if not steps:
        print("[WARN] 没有 loss 记录，跳过绘图")
        return
    try:
        import csv
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)
        png_prefix = "" if tag == "pretrain" else tag + "_"

        def _get(k):
            v = metric_history.get(k, [])
            return v if len(v) == len(steps) else [0.0] * len(steps)

        # 图1: 主要 loss 曲线
        fig1, axes1 = plt.subplots(2, 4, figsize=(24, 8))
        panels = [
            ("bc_loss", "bc_loss (BC 一致性)"),
            ("q_loss", "q_loss (Q 值)"),
            ("actor_loss", "actor_loss (总)"),
            ("mse", "mse (动作预测误差, 看这条)"),
            ("critic_loss", "critic_loss (TD+CQL)"),
            ("td_loss", "td_loss (Bellman)"),
            ("cql_loss", "cql_loss (保守正则)"),
            ("value_loss", "value_loss (DIVL)"),
        ]
        for ax, (k, title) in zip(axes1.ravel(), panels):
            ax.plot(steps, _get(k), color="C0")
            ax.set_title(title)
            ax.set_xlabel("step")
            ax.grid(True, alpha=0.3)
        fig1.tight_layout()
        loss_png = os.path.join(out_dir, f"{png_prefix}loss_curve.png")
        fig1.savefig(loss_png, dpi=150)
        plt.close(fig1)
        print(f"[绘图] loss 曲线: {loss_png}")

        # 图2: DIVL value & tau
        if FLAGS.use_divl:
            fig2, axes2 = plt.subplots(2, 3, figsize=(18, 8))
            vpanels = [
                ("value_loss", "value_loss (C51 交叉熵)"),
                ("value_expected_mean", "value_expected_mean (V 期望)"),
                ("value_entropy", "value_entropy (归一化熵)"),
                ("value_bound_tau", "value_bound_tau (自适应 tau)"),
                ("value_lower_bound", "value_lower_bound (Cal-QL 下界)"),
                ("calql_bound_rate", "calql_bound_rate (被下界夹住比例)"),
            ]
            for ax, (k, title) in zip(axes2.ravel(), vpanels):
                ax.plot(steps, _get(k), color="C1")
                ax.set_title(title)
                ax.set_xlabel("step")
                ax.grid(True, alpha=0.3)
            fig2.tight_layout()
            value_png = os.path.join(out_dir, f"{png_prefix}value_tau_curve.png")
            fig2.savefig(value_png, dpi=150)
            plt.close(fig2)
            print(f"[绘图] value/tau 曲线: {value_png}")

        # 原始数据 CSV
        csv_path = os.path.join(out_dir, f"{tag}_metrics.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(_METRIC_KEYS)
            for row in zip(*[metric_history[k] for k in _METRIC_KEYS]):
                w.writerow(row)
        print(f"[绘图] 原始数据 CSV: {csv_path}")
    except Exception as e:
        print(f"[WARN] 绘制 loss 曲线失败: {e}")


# ============================================================
# 模式1: 离线训练（pretrain）
# ============================================================
def run_pretrain():
    """离线预训练：加载 demo → 训练 → 保存 checkpoint → 退出"""
    global agent

    _init_agent(need_demo=True)

    checkpoint_path = FLAGS.checkpoint_path or get_checkpoint_dir(FLAGS.object_type)

    # 判断起始步数
    start_step = 0
    if os.path.exists(checkpoint_path):
        latest = checkpoints.latest_checkpoint(checkpoint_path)
        if latest:
            step_num = int(os.path.basename(latest)[11:])
            if step_num >= FLAGS.pretrain_steps:
                print(f"预训练已完成（step={step_num}），无需重复训练")
                return
            start_step = step_num + 1

    # ---- loss 记录（续训时加载历史，让曲线连续）----
    metric_history = _load_metric_history(checkpoint_path)
    last_metric_step = metric_history["step"][-1] if metric_history["step"] else -1

    if FLAGS.use_divl:
        train_critic_networks = frozenset({"critic", "value"})
        train_all_networks = frozenset({"critic", "actor", "value"})
    else:
        train_critic_networks = frozenset({"critic"})
        train_all_networks = frozenset({"critic", "actor"})

    print(f"开始离线预训练: step {start_step} → {FLAGS.pretrain_steps}")
    print(f"use_divl={FLAGS.use_divl}, smooth_weight={FLAGS.smooth_weight}")

    pbar = tqdm.tqdm(range(start_step, FLAGS.pretrain_steps + 1), desc="预训练")
    for step in pbar:
        # critic-only 更新
        for _ in range(config.cta_ratio - 1):
            batch = next(demo_buffer.get_iterator(
                sample_args={"batch_size": config.batch_size, "pack_obs": True},
                device=sharding.replicate(),
            ))
            batch = {**batch, "tasks": _create_batch_tasks(tasks, config.batch_size)}
            batch = frozen_dict.freeze(batch)
            agent, _ = agent.update_calql(
                batch, networks_to_update=train_critic_networks)

        # 全网络更新
        batch = next(demo_buffer.get_iterator(
            sample_args={"batch_size": config.batch_size, "pack_obs": True},
            device=sharding.replicate(),
        ))
        batch = {**batch, "tasks": _create_batch_tasks(tasks, config.batch_size)}
        batch = frozen_dict.freeze(batch)
        agent, update_info = agent.update_calql(
            batch, networks_to_update=train_all_networks)

        # ---- 每 log_period 步记录一次 loss（续训时跳过已记录的步）----
        if step % config.log_period == 0:
            _record_metrics(metric_history, step, update_info, last_metric_step)
            actor_info = update_info.get("actor", update_info)
            pbar.set_description(
                f"预训练 mse={float(actor_info.get('mse', 0.0)):.4f} "
                f"bc={float(actor_info.get('bc_loss', 0.0)):.4f}")

        if step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0:
            checkpoints.save_checkpoint(
                checkpoint_path, agent.state, step=step, keep=100)
            _save_metric_history(checkpoint_path, metric_history)

    # 保存最终 checkpoint
    if FLAGS.pretrain_steps % config.checkpoint_period != 0:
        checkpoints.save_checkpoint(
            checkpoint_path, agent.state, step=FLAGS.pretrain_steps, keep=100)

    # 保存 loss 记录 + 绘图
    _save_metric_history(checkpoint_path, metric_history)
    _plot_pretrain_curves(metric_history, checkpoint_path)

    print(f"\n离线预训练完成! checkpoint 保存到: {checkpoint_path}")


# ============================================================
# 模式2: 评估（eval）
# ============================================================
def run_eval_server():
    """评估模式：启动 HTTP 服务器等待 robot_client 连接，评估完后退出"""
    _init_agent(need_demo=False)

    print(f"启动评估服务器: http://{FLAGS.host}:{FLAGS.port}")
    print(f"等待 Ubuntu PC 的 robot_client.py --mode=eval 连接...")
    print(f"(robot_client 评估完成后会自动通知本服务器退出)\n")

    # 启动 uvicorn，在后台线程运行
    server_config = uvicorn.Config(
        webapp, host=FLAGS.host, port=FLAGS.port, log_level="warning")
    server = uvicorn.Server(server_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    # 等待 robot_client 发送 /shutdown 或用户按 Ctrl+C
    try:
        while not should_stop:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在退出...")

    server.should_exit = True
    server_thread.join(timeout=3)
    print("评估服务器已退出")


# ============================================================
# 模式3: 在线训练（online）
# ============================================================
def _save_buffer_to_disk(transitions, out_dir, step):
    """把在线采集的原始 transition 列表保存成 pickle，并清空该列表。

    保存的是 insert 之前的原始格式（含堆叠观测），和 train_conrft_octo.py 一致，
    这样加载时可以直接 buffer.insert(transition) 恢复。
    """
    if not transitions:
        print("[buffer] 没有新 transition，跳过保存")
        return
    save_dir = os.path.join(out_dir, "buffer")
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"transitions_{step}.pkl")
    with open(path, "wb") as f:
        pkl.dump(transitions, f)
    print(f"[buffer] 已保存 {len(transitions)} 条 transition -> {path}")
    transitions.clear()


def _load_buffer_from_disk(buffer, checkpoint_path):
    """把 checkpoint_path/buffer/ 下保存的 transition 重新 insert 回 replay buffer。

    服务器重启后调用，让在线训练从上次采集的数据继续（不用重新采）。
    """
    save_dir = os.path.join(checkpoint_path, "buffer")
    if not os.path.exists(save_dir):
        return 0
    files = sorted(
        glob.glob(os.path.join(save_dir, "transitions_*.pkl")),
        key=lambda p: int(os.path.basename(p)[12:-4]),
    )
    total = 0
    for path in files:
        with open(path, "rb") as f:
            transitions = pkl.load(f)
        for t in transitions:
            buffer.insert(t)
        total += len(transitions)
    if total:
        print(f"[buffer] 已从 {len(files)} 个文件加载 {total} 条 transition 到 replay buffer")
    return total


def run_online_server():
    """在线训练：启动 HTTP 服务器 + 后台训练线程，robot_client 发数据过来"""
    global agent, should_stop

    _init_agent(need_demo=True)

    checkpoint_path = FLAGS.checkpoint_path or get_checkpoint_dir(FLAGS.object_type)

    # 服务器重启后，加载之前保存的 buffer，从上次采集的数据继续训练
    _load_buffer_from_disk(replay_buffer, checkpoint_path)

    # 在线阶段不更新 value 网络
    online_critic_networks = frozenset({"critic"})
    online_all_networks = frozenset({"critic", "actor"})

    print(f"启动在线训练服务器: http://{FLAGS.host}:{FLAGS.port}")
    print(f"等待 Ubuntu PC 的 robot_client.py --mode=online 连接并发送数据...")
    print(f"(训练会在收到足够数据后自动开始，按 Ctrl+C 停止并保存)\n")

    # 启动 uvicorn
    server_config = uvicorn.Config(
        webapp, host=FLAGS.host, port=FLAGS.port, log_level="warning")
    server = uvicorn.Server(server_config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    # 等待 replay buffer 有足够数据（进度条显示攒了多少条）
    print(f"等待 replay buffer 数据 (需要 {config.training_starts} 条)...")
    warmup_pbar = tqdm.tqdm(total=config.training_starts, desc="等待 replay buffer")
    try:
        while len(replay_buffer) < config.training_starts and not should_stop:
            warmup_pbar.n = min(len(replay_buffer), config.training_starts)
            warmup_pbar.refresh()
            time.sleep(1)
        warmup_pbar.n = config.training_starts
        warmup_pbar.refresh()
        warmup_pbar.close()
    except KeyboardInterrupt:
        warmup_pbar.close()
        print("\n收到 Ctrl+C，退出")
        server.should_exit = True
        server_thread.join(timeout=3)
        return

    if should_stop:
        server.should_exit = True
        server_thread.join(timeout=3)
        return

    print(f"replay buffer 已有 {len(replay_buffer)} 条数据，开始在线训练")

    # 在线 loss 记录（和离线分开存为 online_metrics.json / online_loss_curve.png）
    metric_history = _load_metric_history(checkpoint_path, tag="online")
    last_metric_step = metric_history["step"][-1] if metric_history["step"] else -1

    replay_iterator = replay_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True},
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True},
        device=sharding.replicate(),
    )

    train_pbar = tqdm.tqdm(range(FLAGS.pretrain_steps + 1, config.max_steps), desc="在线训练")
    step = FLAGS.pretrain_steps + 1
    try:
        for step in train_pbar:
            if should_stop:
                break

            # critic-only 更新
            for _ in range(config.cta_ratio - 1):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)
                batch = {**batch, "tasks": _create_batch_tasks(tasks, config.batch_size)}
                batch = frozen_dict.freeze(batch)
                agent, _ = agent.update_ql(
                    batch, networks_to_update=online_critic_networks)

            # 全网络更新
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            batch = {**batch, "tasks": _create_batch_tasks(tasks, config.batch_size)}
            batch = frozen_dict.freeze(batch)
            agent, update_info = agent.update_ql(
                batch, networks_to_update=online_all_networks)

            # 每 log_period 步记录一次 loss
            if step % config.log_period == 0:
                _record_metrics(metric_history, step, update_info, last_metric_step)
                actor_info = update_info.get("actor", update_info)
                train_pbar.set_description(
                    f"在线训练 mse={float(actor_info.get('mse', 0.0)):.4f} "
                    f"bc={float(actor_info.get('bc_loss', 0.0)):.4f}")

            # 保存 checkpoint + loss 记录
            if step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0:
                checkpoints.save_checkpoint(
                    checkpoint_path, agent.state, step=step, keep=100)
                _save_metric_history(checkpoint_path, metric_history, tag="online")

            # 周期保存 replay buffer（防止在线数据丢失）
            if step > 0 and config.buffer_period and step % config.buffer_period == 0:
                _save_buffer_to_disk(online_transitions, checkpoint_path, step)

    except KeyboardInterrupt:
        train_pbar.close()
        print(f"\n收到 Ctrl+C，保存 checkpoint (step={step})...")

    # 保存最终 checkpoint + loss 记录 + 绘图 + buffer
    checkpoints.save_checkpoint(
        checkpoint_path, agent.state, step=step, keep=100)
    _save_metric_history(checkpoint_path, metric_history, tag="online")
    _plot_pretrain_curves(metric_history, checkpoint_path, tag="online")
    _save_buffer_to_disk(online_transitions, checkpoint_path, step)
    print(f"在线训练 checkpoint 保存到: {checkpoint_path}")

    server.should_exit = True
    server_thread.join(timeout=3)
    print("在线训练服务器已退出")


# ============================================================
# 入口
# ============================================================
def main(_):
    if FLAGS.mode == "pretrain":
        run_pretrain()
    elif FLAGS.mode == "eval":
        run_eval_server()
    elif FLAGS.mode == "online":
        run_online_server()
    else:
        print(f"未知模式: {FLAGS.mode}")
        print("可用模式: pretrain / eval / online")


if __name__ == "__main__":
    app.run(main)
