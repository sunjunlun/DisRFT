# Real Franka 通用真机实验框架

## 文件说明

```
real_franka/
├── config.py                    # 通用环境配置（自动读取 yaml）
├── wrapper.py                   # 通用真机环境 Wrapper
├── __init__.py
├── task_configs/                # 目标物体配置文件（每个目标一个 yaml）
│   └── can.yaml                 # 示例：抓取罐头
├── record_classifier_data.py    # 步骤2: 采集奖励分类器数据（Ubuntu PC）
├── train_classifier.py          # 步骤3: 训练奖励分类器（GPU 服务器）
├── record_demos_raw.py          # 步骤4a: 录制原始示教（Ubuntu PC，无需 Octo）[推荐]
├── encode_demos.py              # 步骤4b: GPU 批量 Octo 编码（GPU 服务器）
├── record_demos.py              # 步骤4旧: 录制示教+即时编码（Ubuntu PC，需 Octo）[备选]
├── inference_server.py          # GPU 服务器端（4种模式，每次用完自动退出）
├── robot_client.py              # Ubuntu PC 端（评估/在线训练，用完自动退出）
├── data/                        # 自动创建，按 object_type 隔离
│   └── <object_type>/
│       ├── classifier_data/
│       ├── classifier_ckpt/
│       ├── demo_raw/            # 原始轨迹（无编码）
│       └── demo_data/           # 编码后轨迹（含 embeddings）
└── checkpoints/                 # 自动创建，按 object_type 隔离
    └── <object_type>/
```

## 前置条件

### Ubuntu PC（连接 Franka 的实时内核电脑）

使用 `record_demos_raw.py`（推荐），**不需要安装 octo / tensorflow**：

```bash
pip install requests json-numpy numpy gymnasium opencv-python pyrealsense2 pynput scipy
cd serl_robot_infra && pip install -e .
```

如果要使用旧版 `record_demos.py`（即时编码），还需要：

```bash
pip install "jax[cpu]==0.4.20"
pip install -r octo/requirements.txt
cd octo && pip install -e .
cd serl_launcher && pip install -e .
```

### GPU 远程服务器
```bash
pip install jax[cuda12]  # 或 jax[cuda11]
pip install fastapi uvicorn json-numpy
cd serl_robot_infra && pip install -e .
cd serl_launcher && pip install -e .
cd octo && pip install -e .
```

---

## 使用流程（每个步骤独立启动，用完自动退出）

### 第0步：创建目标物体配置

复制 `task_configs/can.yaml`，根据你的目标物体修改参数：

```bash
cp task_configs/can.yaml task_configs/milk.yaml
# 编辑 milk.yaml，修改 target_pose, reset_pose, 安全边界等
```

**必须修改的参数：**
- `target_pose`: 目标位姿 -- 把机器人移到目标位置，运行 `curl -X POST http://127.0.0.2:5000/getpos_euler`
- `reset_pose`: 复位位姿 -- 同上
- `abs_pose_limit_high/low`: 安全边界框 -- 比工作范围稍大一点

### 第0.5步：修改硬件配置（只需做一次）

编辑 `config.py`，搜索 `需要你根据自己的硬件修改的部分`：

1. **`SERVER_URL`**: Franka 控制服务器地址（默认 `http://127.0.0.2:5000/`）
2. **`REALSENSE_CAMERAS`**: 把 `000000000000` 改成你实际的相机序列号
3. **`IMAGE_CROP`**: 根据实际画面调整裁剪（可先不裁剪，后续优化）
4. **`octo_path`**: Octo 模型路径（GPU 服务器上的路径）

### 第1步：启动 Franka 控制服务器（Ubuntu PC，一直开着）

**ROS2 版本（FR3 推荐）：**

```bash
cd serl_robot_infra/robot_servers
# 先修改 launch_ros2_server.sh 中的 ROBOT_IP
# 终端A: 启动硬件
bash launch_ros2_server.sh
# 终端B: 启动 HTTP 服务器
bash launch_ros2_server.sh server
```

验证：`curl -X POST http://127.0.0.2:5000/getpos_euler`

### 第2步：采集分类器数据（Ubuntu PC 终端C）

```bash
cd examples
python3 experiments/real_franka/record_classifier_data.py \
    --object_type=tomato --successes_needed=3
# -> 采集完毕，脚本自动退出
# -> 数据保存到 data/can/classifier_data/
```

### 第3步：训练分类器（GPU 服务器）

```bash
# 先把数据拷贝到 GPU 服务器
scp -r experiments/real_franka/data/can/classifier_data/ \
    user@gpu_server:/.../experiments/real_franka/data/can/

# GPU 服务器上运行
cd examples
python experiments/real_franka/train_classifier.py \
    --object_type=can --num_epochs=150
# -> 训练完毕，脚本自动退出
# -> 模型保存到 data/can/classifier_ckpt/

# 把分类器拷回 Ubuntu PC（record_demos 需要）
scp -r data/can/classifier_ckpt/ user@ubuntu_pc:/.../data/can/
```

### 第4步：录制人工示教 + Octo 编码（推荐：分离模式）

#### 4a. Ubuntu PC 上采集原始数据（无需 Octo，零等待）

```bash
cd examples
python experiments/real_franka/record_demos_raw.py \
    --object_type=can --successes_needed=30
# -> 每个成功 episode 立即保存，不等待编码
# -> 数据保存到 data/can/demo_raw/
```

#### 4b. 将原始数据传到 GPU 服务器并编码

```bash
# 传输
rsync -avz --partial experiments/real_franka/data/can/demo_raw/ \
    user@gpu_server:/.../experiments/real_franka/data/can/demo_raw/

rsync -avP "/home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/data/pepper/demo_raw/" "root@10.13.21.34:/remote-home/iot_sunjunlun/my_project/conrft/conrft_my_work_to_linux/examples/experiments/real_franka/data/pepper/demo_raw"


# GPU 服务器上编码
cd examples
python experiments/real_franka/encode_demos.py \
    --object_type=can --batch_size=32
# -> 读取 demo_raw/*.pkl，批量 Octo 编码
# -> 自动添加 embeddings, next_embeddings, mc_returns
# -> 输出到 demo_data/*.pkl
# -> 自动验证编码结果
```

#### 4旧. 备选：即时编码模式（需要 Ubuntu 安装 Octo）

```bash
cd examples
python experiments/real_franka/record_demos.py \
    --object_type=can --successes_needed=30
# -> 每个成功 episode 后等待 1-7 分钟做 Octo 编码
# -> 数据直接保存到 data/can/demo_data/
```

### 第5步：离线预训练（GPU 服务器，跑完自动退出）

```bash
cd examples
python experiments/real_franka/inference_server.py \
    --mode=pretrain \
    --object_type=can \
    --pretrain_steps=20000 \
    --use_divl=True \
    --smooth_weight=0.01
# -> 训练完毕，脚本自动退出
# -> checkpoint 保存到 checkpoints/can/
```

### 第6步：离线评估（需要同时启动两端，评估完两边都自动退出）

```bash
# GPU 服务器上先启动（等待连接）
cd examples
python experiments/real_franka/inference_server.py \
    --mode=eval \
    --object_type=can \
    --port=8000

# Ubuntu PC 终端C上启动
cd examples
python experiments/real_franka/robot_client.py \
    --mode=eval \
    --object_type=can \
    --server_url=http://<GPU服务器IP>:8000 \
    --eval_n_trajs=20
# -> 评估完毕，两边脚本都自动退出
```

### 第7步：在线训练（需要同时启动两端，Ctrl+C 停止后两边都自动退出）

```bash
# GPU 服务器上先启动（等待连接 + 后台训练）
cd examples
python experiments/real_franka/inference_server.py \
    --mode=online \
    --object_type=can \
    --port=8000 \
    --gamma=0.98

# Ubuntu PC 终端C上启动
cd examples
python experiments/real_franka/robot_client.py \
    --mode=online \
    --object_type=can \
    --server_url=http://<GPU服务器IP>:8000 \
    --gamma=0.98 \
    --max_steps=100000
# -> 按 Ctrl+C 停止，两边脚本都自动保存并退出
```

### 第8步：在线评估（与第6步相同操作）

```bash
# GPU 服务器上（加载在线训练后的 checkpoint）
python experiments/real_franka/inference_server.py \
    --mode=eval --object_type=can --port=8000

# Ubuntu PC 上
python experiments/real_franka/robot_client.py \
    --mode=eval --object_type=can \
    --server_url=http://<GPU服务器IP>:8000 --eval_n_trajs=20
# -> 评估完毕，两边都自动退出
```

---

## 验证编码数据

```bash
# 只验证，不编码
cd examples
python experiments/real_franka/encode_demos.py \
    --object_type=can --validate_only
```

验证内容：pkl 可加载、每条 transition 含 embeddings/next_embeddings、
形状为 (384,)、无 NaN/Inf、含 mc_returns 和 prev_action。

---

## 切换目标物体

```bash
# 1. 创建新配置
cp task_configs/can.yaml task_configs/milk.yaml
# 2. 编辑 milk.yaml 中的位姿和安全边界
# 3. 所有命令中把 --object_type=can 换成 --object_type=milk
# 4. 数据自动隔离，不会和 can 冲突
```

---

## 基线 vs 改进模型对比

```bash
# 基线 ConRFT（不用 DIVL，不用动作正则）
python experiments/real_franka/inference_server.py \
    --mode=pretrain --object_type=can \
    --use_divl=False --smooth_weight=0.0 \
    --checkpoint_path=experiments/real_franka/checkpoints/can_baseline

# 改进 ConRFT（DIVL + 动作正则）
python experiments/real_franka/inference_server.py \
    --mode=pretrain --object_type=can \
    --use_divl=True --smooth_weight=0.01 \
    --checkpoint_path=experiments/real_franka/checkpoints/can_improved
```
