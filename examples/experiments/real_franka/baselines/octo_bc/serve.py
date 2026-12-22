"""
Octo BC 推理服务脚本（配合 baselines/octo_bc/train.py 使用）
============================================================
加载 baselines/octo_bc/train.py 微调出的 checkpoint，提供 /query HTTP 接口，
供 PC 端 robot_client.py 调用（robot_client.py 不用改）。

与原 inference_server.py 接口兼容：/query、/get_status、/shutdown。

运行方式 (在 GPU 服务器上):
--------------------------
  # 确保 PYTHONPATH 包含项目根目录 和 octo 源码:
  export PYTHONPATH=/path/to/conrft_my_work_to_linux:/path/to/conrft_my_work_to_linux/octo:$PYTHONPATH

  python examples/experiments/real_franka/baselines/octo_bc/serve.py \
      --checkpoint_path=/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/baselines/octo_bc/checkpoints/tomato \
      --object_type=tomato \
      --port=8000

  该命令阻塞终端，启动 HTTP 服务器。

PC 端使用方式:
  # 1) 建 SSH 隧道（如果不能直连）:
  ssh -p 20066 -N -L 8000:127.0.0.1:8000 root@<GPU服务器IP>

  # 2) 正常用 robot_client.py 评估:
  python experiments/real_franka/robot_client.py \
      --object_type=tomato --server_url=http://127.0.0.1:8000 \
      --mode=eval --eval_n_trajs=20

参数说明:
  --checkpoint_path   baselines/octo_bc/train.py 保存的 checkpoint 目录
  --object_type       任务物体类型（读 task_configs/<type>.yaml 获取任务描述）
  --task_desc         覆盖任务描述（默认读 yaml，和训练时保持一致）
  --port              HTTP 服务端口（默认 8000）
  --checkpoint_step   加载哪一步的 checkpoint（None=最新）
"""

import json
import os
import sys
import threading
import traceback

import numpy as np
from absl import app, flags, logging

import jax
jax.devices()  # 在 TensorFlow 加载之前强制初始化 CUDA，避免 cuSOLVER 版本冲突

import jax.numpy as jnp

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
import uvicorn

# Octo
from octo.model.octo_model import OctoModel

# 项目公共工具（读 task yaml）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import load_task_config

# ============================================================
# Flags
# ============================================================
FLAGS = flags.FLAGS

flags.DEFINE_string("checkpoint_path", None, "train_octo_sft.py 保存的 checkpoint 目录")
flags.DEFINE_string("object_type", "tomato", "任务物体类型")
flags.DEFINE_string("task_desc", None, "覆盖任务描述（默认读 task_configs/<type>.yaml）")
flags.DEFINE_integer("port", 8000, "HTTP 服务端口")
flags.DEFINE_integer("checkpoint_step", None, "加载哪一步的 checkpoint（None=最新）")

flags.mark_flags_as_required(["checkpoint_path"])

# ============================================================
# 全局变量
# ============================================================
webapp = FastAPI()
model = None
tasks = None
unnorm_stats = None
sampling_rng = None

import json_numpy
json_numpy.patch()


def json_response(obj):
    """统一 JSON 响应（兼容 numpy array）—— 与原 inference_server.py 一致"""
    return Response(content=json_numpy.dumps(obj), media_type="application/json")


# ============================================================
# 观测转换：robot_client 发来的 obs → Octo 输入（图像-only，全 window）
# ============================================================

def make_octo_obs(obs: dict) -> dict:
    """
    robot_client 发来的 obs（ChunkingWrapper 堆叠 stack=2）:
        side_policy_256 : (T, 256, 256, 3) uint8
        wrist_1         : (T, 128, 128, 3) uint8
        state           : (T, 19) float32   （本体状态，和 ConRFT 的 use_proprio 对齐）
        side_classifier : 不使用

    Octo 期望:
        image_primary      : (batch=1, T, 256, 256, 3)
        image_wrist        : (batch=1, T, 128, 128, 3)
        proprio            : (batch=1, T, 19)
        timestep_pad_mask  : (batch=1, T)
    """
    img_p = np.asarray(obs["side_policy_256"], dtype=np.uint8)  # (T, 256, 256, 3)
    img_w = np.asarray(obs["wrist_1"], dtype=np.uint8)          # (T, 128, 128, 3)
    prop = np.asarray(obs["state"], dtype=np.float32)           # (T, 19)
    T = img_p.shape[0]
    return {
        "image_primary":     img_p[None],                        # (1, T, 256, 256, 3)
        "image_wrist":       img_w[None],                        # (1, T, 128, 128, 3)
        "proprio":           prop[None],                         # (1, T, 19)
        "timestep_pad_mask": np.ones((1, T), dtype=bool),
    }


# ============================================================
# HTTP 端点
# ============================================================

@webapp.post("/query")
async def query(payload: dict):
    """接收观测，返回动作 —— 与原 inference_server.py 兼容"""
    global model, tasks, unnorm_stats, sampling_rng
    try:
        obs = payload["observation"]

        # client 端把 ndarray 转成了 list，这里递归恢复。
        # 不能用 jax.tree_map：它会把 list 当 pytree 递归展开。
        def _restore(x):
            if isinstance(x, dict):
                return {k: _restore(v) for k, v in x.items()}
            if isinstance(x, list):
                arr = np.array(x)
                if arr.ndim >= 3:            # 图像 → uint8
                    return arr.astype(np.uint8)
                elif arr.dtype.kind == 'f' or '.' in str(arr.flat[0]):
                    return arr.astype(np.float32)  # 浮点 state → float32
                else:
                    return arr
            return x

        obs = _restore(obs)

        # 调试打印（只打一次）
        if not hasattr(query, '_printed'):
            query._printed = True
            print("\n===== [Octo BC] 实时观测 =====")
            for k, v in obs.items():
                if isinstance(v, np.ndarray):
                    print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            print("================================\n")

        # 转换观测格式（图像-only，全 window）
        octo_obs = make_octo_obs(obs)
        octo_obs = jax.tree_map(lambda x: jnp.asarray(x), octo_obs)

        # 采样动作
        sampling_rng, key = jax.random.split(sampling_rng)
        raw_actions = model.sample_actions(
            octo_obs,
            tasks,
            unnormalization_statistics=unnorm_stats,
            rng=key,
        )
        # raw_actions: (1, action_horizon, action_dim)
        # 取 action_horizon 的第一步，clip 到 [-1, 1]（与 eval_octo_sft.py 一致）
        action = np.clip(np.asarray(raw_actions[0, 0]), -1.0, 1.0)

        return json_response({
            "actions": action,
            "embeddings": {},
        })

    except Exception:
        traceback.print_exc()
        return JSONResponse({"error": traceback.format_exc()}, status_code=500)


@webapp.post("/get_status")
async def get_status(payload: dict = None):
    """返回当前状态"""
    return {"status": "ok", "mode": "eval", "model": "octo_bc"}


@webapp.post("/shutdown")
async def shutdown(payload: dict = None):
    """停止服务器"""
    logging.info("收到 /shutdown 请求，准备退出...")

    def _exit():
        import time
        time.sleep(1)
        os._exit(0)

    threading.Thread(target=_exit, daemon=True).start()
    return {"status": "shutting_down"}


# ============================================================
# Main
# ============================================================
def main(_):
    global model, tasks, unnorm_stats, sampling_rng

    logging.info("=" * 60)
    logging.info("Octo BC 推理服务（baselines/octo_bc/train.py checkpoint）")
    logging.info("=" * 60)

    # ---- 1. 加载微调模型 ----
    logging.info(f"加载微调 Octo: {FLAGS.checkpoint_path}")
    model = OctoModel.load_pretrained(
        FLAGS.checkpoint_path,
        step=FLAGS.checkpoint_step,
    )
    logging.info("模型加载完成")

    # ---- 2. 读取内嵌的动作统计（train.py 保存为 action）----
    if "action" not in model.dataset_statistics:
        logging.error(
            "checkpoint 中未找到 'action' 动作统计。\n"
            "请确认用的是 baselines/octo_bc/train.py 保存的微调 checkpoint。"
        )
        sys.exit(1)

    unnorm_stats = model.dataset_statistics["action"]
    logging.info(
        f"动作统计已加载 — mean={np.round(unnorm_stats['mean'], 3)}, "
        f"std={np.round(unnorm_stats['std'], 3)}"
    )

    # ---- 3. 创建任务描述 ----
    if FLAGS.task_desc is not None:
        task_desc = FLAGS.task_desc
    else:
        task_config = load_task_config(FLAGS.object_type)
        task_desc = task_config.get("task_desc", f"Pick up the {FLAGS.object_type}.")
    tasks = model.create_tasks(texts=[task_desc])
    logging.info(f"任务: {task_desc}")

    # ---- 4. 初始化采样 RNG ----
    sampling_rng = jax.random.PRNGKey(0)

    # ---- 5. JIT 预热（避免第一次 /query 卡几分钟）----
    logging.info("JIT 预热中（首次编译需要几分钟）...")
    # window=2 与 stack_obs_num=2 对齐
    dummy_obs = {
        "image_primary":     jnp.zeros((1, 2, 256, 256, 3), dtype=jnp.uint8),
        "image_wrist":       jnp.zeros((1, 2, 128, 128, 3), dtype=jnp.uint8),
        "proprio":           jnp.zeros((1, 2, 19), dtype=jnp.float32),
        "timestep_pad_mask": jnp.ones((1, 2), dtype=bool),
    }
    sampling_rng, key = jax.random.split(sampling_rng)
    _ = model.sample_actions(
        dummy_obs,
        tasks,
        unnormalization_statistics=unnorm_stats,
        rng=key,
    )
    logging.info("JIT 预热完成")

    # ---- 6. 启动 HTTP 服务器 ----
    logging.info(f"启动 HTTP 服务器: 0.0.0.0:{FLAGS.port}")
    logging.info("等待 robot_client 连接...")

    config = uvicorn.Config(
        webapp,
        host="0.0.0.0",
        port=FLAGS.port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    app.run(main)