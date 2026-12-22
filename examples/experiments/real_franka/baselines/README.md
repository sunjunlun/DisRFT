# Baselines — Octo BC / CrossFormer BC

与 ConRFT 做公平对比的 baseline 策略，均为**行为克隆（BC）微调**，不含强化学习。

## 目录结构

```
baselines/
├── common.py               # 公共工具：加载 demo、观测映射、动作归一化
├── README.md               # 本文件
├── octo_bc/
│   ├── train.py            # Octo BC 微调训练（head_only + tqdm，GPU 服务器运行）
│   └── serve.py            # Octo BC 推理服务（加载 train.py 的 checkpoint）
└── crossformer_bc/
    ├── train.py            # CrossFormer BC 微调训练（GPU 服务器运行）
    └── serve.py            # CrossFormer BC 推理服务（GPU 服务器运行）
```

> Octo BC 训练用 `baselines/octo_bc/train.py`（参考 `examples/train_octo_sft.py` 的
> head_only 冻结 + tqdm 进度条写法，直接从 demo 目录加载，**无需合并 pkl**）。

## 公平对比要点

| 维度 | 要求 |
|------|------|
| 训练数据 | 和 ConRFT 使用**完全相同的 demo** |
| 观测输入 | 相同的相机图像 + 本体感知 |
| 动作输出 | 相同的 7 维速度 + 夹爪 |
| 评估方式 | 相同的真机任务 + 成功率 |
| 数据路径 | 通过 `--demo_path` 参数指定，可随时更换 |

---

## 一、环境准备

### 1. PYTHONPATH 设置（GPU 服务器）

```bash
# 项目根目录
export PROJECT_ROOT=/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux

# Octo baseline 需要:
export PYTHONPATH=$PROJECT_ROOT:$PROJECT_ROOT/octo:$PYTHONPATH

# CrossFormer baseline 需要:
export PYTHONPATH=$PROJECT_ROOT:$PROJECT_ROOT/crossformer:$PYTHONPATH
```

### 2. 依赖检查

```bash
# Octo 依赖（通常已在 conrft 环境中）
python -c "from octo.model.octo_model import OctoModel; print('Octo OK')"

# CrossFormer 依赖（可能需要额外安装 dlimp）
python -c "from crossformer.model.crossformer_model import CrossFormerModel; print('CrossFormer OK')"

# 如果 CrossFormer 报 "No module named 'dlimp'"，需要安装:
pip install dlimp@git+https://github.com/kvablack/dlimp@5edaa46
```

---

## 二、Octo BC

### 第 1 步：训练（GPU 服务器，直接读 demo 目录，无需合并）

```bash
cd $PROJECT_ROOT

python examples/experiments/real_franka/baselines/octo_bc/train.py \
    --demo_path=examples/experiments/real_franka/data/tomato/demo_raw_15 \
    --octo_path=octo-small \
    --save_dir=examples/experiments/real_franka/baselines/octo_bc/checkpoints/tomato \
    --object_type=tomato \
    --num_steps=20000 \
    --batch_size=32
```

> 该命令**阻塞终端**直到训练结束。有 `tqdm` 进度条 + 实时 loss 显示。
> `--demo_path` 直接指向每-episode pkl 的目录（如 `demo_raw_15/`），**不用合并**。
> head_only 模式只训 action head，编译/训练都很快。动作统计内嵌在 checkpoint 里（`sim_demos`）。

### 第 2 步：部署测试（GPU 服务器 + PC）

**终端 1：GPU 服务器启动推理服务**

```bash
cd $PROJECT_ROOT

python examples/experiments/real_franka/baselines/octo_bc/serve.py \
    --checkpoint_path=examples/experiments/real_franka/baselines/octo_bc/checkpoints/tomato \
    --object_type=tomato \
    --port=8000
```

> 该命令**阻塞终端**，等待 PC 端连接。

**终端 2：PC 端建 SSH 隧道**（如果不能直连 GPU 服务器）

```bash
ssh -p 20066 -N -L 8000:127.0.0.1:8000 root@<GPU服务器IP>
```

**终端 3：PC 端启动评估**

```bash
cd /home/robot/my_work/conrft_my_work_to_linux

python experiments/real_franka/robot_client.py \
    --object_type=tomato \
    --server_url=http://127.0.0.1:8000 \
    --mode=eval \
    --eval_n_trajs=20
```

> `robot_client.py` **不用修改**。它发送的 `/query` 请求格式和原来一样，
> Octo BC 的 `serve.py` 会自动做观测转换和动作反归一化。

---

## 三、CrossFormer BC

### 训练（GPU 服务器）

```bash
cd $PROJECT_ROOT

python examples/experiments/real_franka/baselines/crossformer_bc/train.py \
    --demo_path=examples/experiments/real_franka/data/tomato/demo_raw_15 \
    --crossformer_path=hf://rail-berkeley/crossformer \
    --save_dir=examples/experiments/real_franka/baselines/crossformer_bc/checkpoints/tomato \
    --object_type=tomato \
    --num_steps=5000 \
    --batch_size=64 \
    --action_horizon=4 \
    --learning_rate=3e-5 \
    --freeze_transformer
```

### 部署测试

```bash
# GPU 服务器:
python examples/experiments/real_franka/baselines/crossformer_bc/serve.py \
    --checkpoint_path=examples/experiments/real_franka/baselines/crossformer_bc/checkpoints/tomato \
    --object_type=tomato \
    --port=8000

# PC 端: 和 Octo 一样用 robot_client.py --mode=eval
```

---

## 四、更换任务/物体

只需更换 `--demo_path` 和 `--object_type` 参数：

```bash
# 训练 can 任务
python .../train.py \
    --demo_path=examples/experiments/real_franka/data/can/demo_raw_15 \
    --object_type=can \
    --save_dir=.../checkpoints/can \
    ...

# 部署 can 任务
python .../serve.py \
    --checkpoint_path=.../checkpoints/can \
    --object_type=can
```

前提：在 `task_configs/` 下有对应的 `can.yaml`（已存在）。

---

## 五、关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--demo_path` | 必填 | demo pkl 目录路径 |
| `--octo_path` / `--crossformer_path` | 必填/默认HF | 预训练权重路径 |
| `--save_dir` | 必填 | checkpoint 保存目录 |
| `--object_type` | tomato | 物体类型（读取 task_configs/\<type\>.yaml） |
| `--num_steps` | 5000 | 训练步数 |
| `--batch_size` | 64 | batch 大小 |
| `--action_horizon` | 4 | 动作预测 chunk 长度 |
| `--learning_rate` | 3e-5 | 学习率 |
| `--freeze_transformer` | False | 是否冻结主干（只训动作头） |
| `--save_interval` | 1000 | 每多少步保存 checkpoint |
| `--port` | 8000 | 推理服务 HTTP 端口 |

---

## 六、文件同步清单

### 需要同步到 GPU 服务器的文件

```
examples/experiments/real_franka/baselines/
├── __init__.py
├── common.py
├── README.md
├── octo_bc/
│   ├── __init__.py
│   ├── train.py            # Octo BC 训练（head_only + tqdm，直接读目录）
│   └── serve.py            # Octo BC 推理服务（加载 train.py 的 checkpoint）
└── crossformer_bc/
    ├── __init__.py
    ├── train.py            # CrossFormer BC 训练
    └── serve.py            # CrossFormer BC 推理服务
```

### PC 端（Ubuntu 机器人 PC）

**不需要修改任何文件。** `robot_client.py` 完全兼容——baseline 服务器实现了相同的 `/query`、`/get_status`、`/shutdown` 接口。

---

## 七、技术细节

### 观测映射

| 你的数据 key | Octo key | CrossFormer key |
|-------------|----------|----------------|
| `side_policy_256` (256×256) | `image_primary` | `image_primary` |
| `wrist_1` (128×128) | `image_wrist` | `image_left_wrist` |
| `state` (19 维) | **不使用**（Octo 是图像-only） | `proprio_single_arm` |

### 动作归一化

- **Octo**: 7 维全部 `(action - mean) / std` 归一化（含夹爪），
  推理时用 checkpoint 内嵌的 `sim_demos` 统计反归一化，再 clip 到 `[-1, 1]`。
- **CrossFormer**: 前 6 维（速度）归一化，第 7 维（夹爪）不归一化
  （`mask=[True]*6 + [False]`），推理时自动反归一化。

### 训练数据格式

- 直接从 `.pkl` demo **目录**加载，**不需要转 RLDS/TFDS 格式，也不需要合并 pkl**
- **Octo**: 每条 pkl 就是一个 episode，直接按 episode 边界构建训练窗口
  （`baselines/octo_bc/train.py` 内部处理，无合并步骤）
- **CrossFormer**: 同样直接从 pkl 目录加载

### 模型配置

- **Octo BC**: 复用预训练动作头，`head_only` 冻结 `octo_transformer.*`，
  只训 action head，无需配置手术
- **CrossFormer BC**: 添加 `new_single_arm` 动作头 + 对应 readout，合并预训练权重
