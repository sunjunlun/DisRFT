#!/usr/bin/env python3
"""
robot_client.py -- Ubuntu PC 薄客户端
=======================================
运行在连接 Franka 的 Ubuntu PC 上，不需要 JAX/GPU。

# 终端 A：硬件
cd ~/my_work/conrft_my_work_to_linux/serl_robot_infra/robot_servers && bash launch_ros2_server.sh
 
# 终端 B：HTTP server
cd ~/my_work/conrft_my_work_to_linux/serl_robot_infra/robot_servers && bash launch_ros2_server.sh server
 
# 终端 D：速度→位姿 积分节点（eval/在线训练时使用，替代 demo 采集时的 mouse_to_pose.py）
source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
python3 /home/robot/my_work/conrft_my_work_to_linux/examples/experiments/real_franka/policy_to_pose.py \
    --server_url=http://127.0.0.2:5000 --port=5001

# 终端 E：启动夹爪节点（前台运行，会占住这个终端，保持不关）
source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
ros2 run franka_gripper franka_gripper_node --ros-args -p robot_ip:="172.16.0.2" \
    -p joint_names:="[fr3_finger_joint1, fr3_finger_joint2]"

# 终端 F：夹爪 homing 初始化标定（必须单独开一个新终端！因为终端 E 被上面的 ros2 run 占住了）
#         等终端 E 的夹爪节点启动完成后，再在终端 F 执行下面两条命令（同样要先 source）：
source /opt/ros/humble/setup.bash && source ~/franka_ros2_ws/install/setup.bash
ros2 action send_goal -f /franka_gripper_node/homing franka_msgs/action/Homing "{}"
#         这条命令会阻塞直到 homing 完成（夹爪手指闭合到底再张开，属正常现象）

# 终端G1：
ssh -p 20066 -N -L 8000:127.0.0.1:8000 root@10.13.21.34
ssh -p 20331 -N -L 8000:127.0.0.1:8000 root@10.13.21.34

# 终端G2：
用法 (在 examples/ 目录下运行):

  评估模式（跑完自动退出，同时通知服务器退出）:
    python experiments/real_franka/robot_client.py \
        --object_type=tomato \
        --server_url=http://127.0.0.1:8000 \
        --mode=eval \
        --eval_n_trajs=15




  在线训练模式（配合服务器端 --mode=online，Ctrl+C 停止）:
    python experiments/real_franka/robot_client.py \
        --object_type=pepper \
        --server_url=http://127.0.0.1:8000 \
        --mode=online \
        --max_steps=100000

说明：
如果运行这个脚本出现busy错误，说明之前的进程有残留：pkill -9 -f robot_client.py杀死即可

速度控制（重要）：
    本客户端的 eval/在线训练 走"速度控制"路径——策略输出的 6 维动作会被当作速度，
    发给 policy_to_pose.py（终端 D），由它 100Hz 积分成位置控制机械臂。
    这与 demo 采集时 mouse_to_pose.py 的控制方式完全一致，因此动作语义对齐。
    因此 eval 前务必先启动终端 D 的 policy_to_pose.py，并确保没有运行 mouse_to_pose.py
    （否则两个进程抢同一个参考位姿话题，机械臂会被钉住不动）。

鼠标干预（安全机制，保留）：
    eval 时仍可同时用 SpaceMouse 干预：只要动一下鼠标（位移 > 阈值），
    鼠标动作就会覆盖策略动作，用于在策略输出危险动作时及时接管，保护机械臂。

依赖 (Ubuntu PC 上只需安装):
    pip install requests json-numpy numpy gymnasium opencv-python pyrealsense2 pynput scipy
    pip install -e serl_robot_infra/
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import copy
import time
import datetime
import pickle as pkl
import cv2

import json_numpy
json_numpy.patch()

import numpy as np
import requests
from json_numpy import loads as json_loads
from tqdm import tqdm
from absl import app, flags

from experiments.real_franka.config import TrainConfig, get_data_dir

FLAGS = flags.FLAGS
flags.DEFINE_string("object_type", "can", "目标物体名称")
flags.DEFINE_string("server_url", "http://10.13.21.34:8000", "远程 GPU 服务器地址")
flags.DEFINE_string("mode", "eval", "运行模式: eval(评估) / online(在线训练)")
flags.DEFINE_integer("eval_n_trajs", 20, "评估模式下执行的 episode 数量")
flags.DEFINE_integer("max_steps", 100000, "在线训练模式下最大步数")
flags.DEFINE_float("gamma", 0.99, "return discount (用于计算 mc_returns)")
flags.DEFINE_float("reward_scale", 1.0, "reward scale")
flags.DEFINE_float("reward_bias", 0.0, "reward bias")
flags.DEFINE_integer("request_timeout", 120, "HTTP 请求超时秒数")
flags.DEFINE_integer("video_fps", 10, "保存视频的帧率（eval 循环慢时会是快放，默认10）")
flags.DEFINE_boolean("stop_server", False,
                     "在线训练退出时是否通知服务器也停止（默认 False，服务器继续训练）")

# 视频保存根目录：real_franka/videos（与 data、checkpoints 平级）
_VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")


def _save_episode_video(env, out_path, fps=10):
    """把 env 里收集的全分辨率帧，拼成 side+wrist 并排的一个视频，保存到 out_path。

    帧来自 FrankaEnv.get_im() 收集的 env.unwrapped.recording_frames（全分辨率，非观测的256/128）。
    保存后清空 recording_frames，避免跨 episode 累积/内存泄漏。
    """
    frames = getattr(env.unwrapped, "recording_frames", None)
    if not frames:
        print("[视频] 没有录到帧，跳过")
        return
    keys = list(frames[0].keys())
    side_key = "side_policy_256" if "side_policy_256" in keys else keys[0]
    wrist_key = "wrist_1" if "wrist_1" in keys else None

    combined = []
    for fd in frames:
        side = fd[side_key]
        if wrist_key is not None and wrist_key in fd:
            wrist = fd[wrist_key]
            h = side.shape[0]
            w = max(1, int(wrist.shape[1] * h / wrist.shape[0]))
            wrist_r = cv2.resize(wrist, (w, h))
            combined.append(np.concatenate([side, wrist_r], axis=1))
        else:
            combined.append(side)
    if not combined:
        return

    h, w = combined[0].shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in combined:
        writer.write(f)
    writer.release()
    frames.clear()
    print(f"[视频] 已保存 {out_path} ({len(combined)} 帧, {w}x{h})")


def _post(url, json_data, timeout=5):
    """发送 HTTP POST 请求并返回结果"""
    try:
        resp = requests.post(url, json=json_data, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout:
        print(f"[WARN] 请求超时: {url}")
        return None
    except requests.exceptions.ConnectionError:
        print(f"[ERROR] 无法连接服务器: {url}")
        return None
    except Exception as e:
        print(f"[ERROR] 请求失败: {e}")
        return None


def _serialize_obs(obs):
    """将观测转为可 JSON 序列化的格式"""
    def _convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        elif isinstance(x, dict):
            return {k: _convert(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            return [_convert(v) for v in x]
        return x
    return _convert(obs)


def _add_mc_returns_simple(trajectory, gamma, reward_scale, reward_bias,
                           reward_neg, is_sparse_reward=False):
    """为轨迹添加 mc_returns（不依赖 JAX）"""
    mc_return = 0.0
    for i in reversed(range(len(trajectory))):
        r = trajectory[i]["rewards"]
        if is_sparse_reward:
            r = r * reward_scale + reward_bias if r > 0 else reward_neg
        else:
            r = r * reward_scale + reward_bias
        mc_return = r + gamma * mc_return
        trajectory[i]["mc_returns"] = mc_return
    return trajectory


def query_action(server_url, obs, timeout=5):
    """向服务器请求动作"""
    # ---- 加调试打印（只打印一次） ----
    if not hasattr(query_action, '_printed'):
        query_action._printed = True
        if "state" in obs:
            s = obs["state"]
            if hasattr(s, 'shape'):
                print(f"[DEBUG] state shape={s.shape} dtype={s.dtype}")
                print(f"[DEBUG] state[-1] = {s[-1]}")  # 最新一帧的 state
    # ---- 结束 ----
    
    payload = {"observation": _serialize_obs(obs)}
    result = _post(f"{server_url}/query", payload, timeout=timeout)
    if result is None or "error" in (result or {}):
        return None, None
    actions = np.array(result["actions"])
    embeddings = result.get("embeddings")
    if embeddings is not None:
        def to_np(x):
            if isinstance(x, list):
                return np.array(x)
            elif isinstance(x, dict):
                return {k: to_np(v) for k, v in x.items()}
            return x
        embeddings = to_np(embeddings)
    return actions, embeddings


def send_trajectory_to_server(server_url, trajectory, timeout=30, chunk_size=15):
    """将一整条轨迹分块发送到服务器（避免超大请求超时）。

    每条轨迹 ~200 步，图像序列化后可达几百 MB~GB，一次性 POST 会超时/被重置。
    这里按 chunk_size 步切成小块，逐块发送；服务器端 /send_trajectory 本来就是
    逐条 insert 的，分块发送完全兼容。
    """
    url = f"{server_url}/send_trajectory"
    total = len(trajectory)
    n_chunks = (total + chunk_size - 1) // chunk_size
    for i, start in enumerate(range(0, total, chunk_size)):
        chunk = trajectory[start:start + chunk_size]
        payload = json_numpy.dumps({"trajectory": chunk})
        try:
            resp = requests.post(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                timeout=timeout,
            )
            resp.raise_for_status()
            print(f"  已发送 chunk {i + 1}/{n_chunks} ({start + len(chunk)}/{total} 步)")
        except requests.exceptions.Timeout:
            print(f"[WARN] 请求超时: {url}")
            return False
        except requests.exceptions.ConnectionError:
            print(f"[ERROR] 无法连接服务器: {url}")
            return False
        except Exception as e:
            print(f"[ERROR] 请求失败: {e}")
            return False
    print(f"轨迹已发送（{total} 步，{n_chunks} 个 chunk）")
    return True


def notify_server_shutdown(server_url):
    """通知服务器：任务完成，可以退出"""
    _post(f"{server_url}/shutdown", {}, timeout=3)


# ============================================================
# 评估模式
# ============================================================
def run_eval():
    """评估模式：跑完指定 episode 数后自动退出，同时通知服务器退出"""
    config = TrainConfig(object_type=FLAGS.object_type)
    env = config.get_environment(
        fake_env=False, save_video=True, classifier=True, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )

    print(f"\n===== 评估模式 =====")
    print(f"目标物体: {FLAGS.object_type}")
    print(f"服务器地址: {FLAGS.server_url}")
    print(f"评估 episode 数: {FLAGS.eval_n_trajs}")

    # 检查服务器连接
    status = _post(f"{FLAGS.server_url}/get_status", {}, timeout=3)
    if status is None:
        print("[ERROR] 无法连接到服务器，请先在 GPU 服务器上启动:")
        print(f"  python experiments/real_franka/inference_server.py "
              f"--mode=eval --object_type={FLAGS.object_type}")
        return
    print(f"服务器已连接: {status}\n")

    successes = 0
    total = 0
    returns_list = []

    # 视频保存目录：videos/<会话时间戳>/ep<序号>_<成功/失败>.mp4
    session_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = os.path.join(_VIDEO_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    print(f"视频将保存到: {session_dir}")

    for ep in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        ep_return = 0.0
        step_count = 0

        while not done:
            actions, _ = query_action(
                FLAGS.server_url, obs, timeout=FLAGS.request_timeout)
            if actions is None:
                print(f"[WARN] 推理失败，发送零动作")
                actions = np.zeros(env.action_space.shape)

            print(f"[policy] step={step_count} actions={np.round(actions, 4)}")

            next_obs, reward, done, truncated, info = env.step(actions)
            ep_return += reward
            step_count += 1
            obs = next_obs
            if done or truncated:
                break

        success = info.get("succeed", False)
        successes += int(success)
        total += 1
        returns_list.append(ep_return)
        print(f"Episode {ep+1}/{FLAGS.eval_n_trajs}: "
              f"return={ep_return:.2f}, steps={step_count}, "
              f"success={success}, "
              f"success_rate={successes}/{total}={successes/total:.2%}")

        # 保存这条 episode 的视频（side+wrist 并排，全分辨率）
        tag = "success" if success else "fail"
        _save_episode_video(
            env, os.path.join(session_dir, f"ep{ep:03d}_{tag}.mp4"),
            fps=FLAGS.video_fps)

    # 最后一条结束后再复位一次，方便下一轮直接开始（不用手动复位）
    print("评估结束，复位机械臂到 reset pose...")
    env.reset()

    print(f"\n===== 评估结果 =====")
    print(f"成功率: {successes}/{total} = {successes/total:.2%}")
    print(f"平均 return: {np.mean(returns_list):.3f}")

    # 通知服务器退出
    print("通知服务器退出...")
    notify_server_shutdown(FLAGS.server_url)
    print("评估完成，客户端退出")


# ============================================================
# 在线训练模式
# ============================================================
def run_online():
    """在线训练 actor 端：Ctrl+C 停止后通知服务器退出"""
    config = TrainConfig(object_type=FLAGS.object_type)
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=True, stack_obs_num=2,
        object_type=FLAGS.object_type,
    )
    env.unwrapped.collect_video_frames = False   # ← 加这行，在线不攒视频帧，防 OOM

    print(f"\n===== 在线训练模式 (actor) =====")
    print(f"目标物体: {FLAGS.object_type}")
    print(f"服务器地址: {FLAGS.server_url}")
    print(f"最大步数: {FLAGS.max_steps}")
    print(f"按 Ctrl+C 停止训练\n")

    # 检查服务器连接
    status = _post(f"{FLAGS.server_url}/get_status", {}, timeout=3)
    if status is None:
        print("[ERROR] 无法连接到服务器，请先在 GPU 服务器上启动:")
        print(f"  python experiments/real_franka/inference_server.py "
              f"--mode=online --object_type={FLAGS.object_type}")
        return
    print(f"服务器已连接: {status}\n")

    obs, _ = env.reset()
    prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
    done = False
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    trajectory = []
    episode_count = 0
    success_count = 0

    pbar = tqdm(range(FLAGS.max_steps), dynamic_ncols=True, desc="在线训练")
    try:
        for step in pbar:
            # 向服务器请求动作
            actions, action_embeddings = query_action(
                FLAGS.server_url, obs, timeout=FLAGS.request_timeout)
            if actions is None:
                print(f"[WARN] step={step} 推理失败，发送零动作")
                actions = np.zeros(env.action_space.shape)
                action_embeddings = None

            # 执行动作
            next_obs, reward, done, truncated, info = env.step(actions)

            # 处理 SpaceMouse 干预
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False

            running_return += reward
            transition = dict(
                observations=obs,
                actions=actions,
                prev_action=prev_action.copy(),
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
                intervened=already_intervened,
            )
            if action_embeddings is not None:
                transition["embeddings"] = action_embeddings
            if "grasp_penalty" in info:
                transition["grasp_penalty"] = info["grasp_penalty"]

            trajectory.append(transition)
            prev_action = actions.copy()
            obs = next_obs

            if done or truncated:
                # 计算 mc_returns
                trajectory = _add_mc_returns_simple(
                    trajectory, FLAGS.gamma,
                    FLAGS.reward_scale, FLAGS.reward_bias,
                    config.reward_neg, is_sparse_reward=False,
                )
                # 发送轨迹到服务器
                sent = send_trajectory_to_server(
                    FLAGS.server_url, trajectory, timeout=60)
                if not sent:
                    print(f"[WARN] 轨迹发送失败 (episode {episode_count})")

                episode_count += 1
                if info.get("succeed", False):
                    success_count += 1

                pbar.set_description(
                    f"ep={episode_count} return={running_return:.2f} "
                    f"succ={success_count}/{episode_count} "
                    f"intv={intervention_count}")

                # 重置
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                trajectory = []
                prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
                env.unwrapped.recording_frames.clear()  # ← 加这一行，防内存泄漏
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print(f"\n收到 Ctrl+C，停止在线训练")

    # 只有显式指定 --stop_server 时才通知服务器停止
    if FLAGS.stop_server:
        print("通知服务器停止训练并退出...")
        notify_server_shutdown(FLAGS.server_url)
    else:
        print("PC 端已退出，服务器继续训练（可稍后重连，或到服务器终端 Ctrl+C 停止）")
    print(f"在线训练结束: {episode_count} episodes, "
          f"成功率={success_count}/{episode_count}")


def main(_):
    if FLAGS.mode == "eval":
        run_eval()
    elif FLAGS.mode == "online":
        run_online()
    else:
        print(f"未知模式: {FLAGS.mode}，请使用 --mode=eval 或 --mode=online")


if __name__ == "__main__":
    app.run(main)
