#!/bin/bash
# =============================================================================
# ROS2 version of launch_right_server.sh
# =============================================================================

set -e

# ---------- Configuration ----------
ROBOT_IP="172.16.0.2"        # Franka controller box IP
ARM_ID="fr3"                    # fr3 / fer / fp3
FLASK_URL="127.0.0.2"           # HTTP server bind address
FLASK_PORT=5000                 # HTTP server port
GRIPPER_TYPE="Franka"           # Franka or None
GRIPPER_NS="/franka_gripper_node"   # 夹爪 action server 路径（与终端 E 的节点名一致）
RESET_JOINT="0,0,0,-1.9,0,2,0" # Joint reset target (7 values)
FRANKA_ROS2_WS="/home/robot/franka_ros2_ws"
CONTROLLERS_YAML="$FRANKA_ROS2_WS/src/franka_bringup/config/controllers.yaml"
# ------------------------------------------------------------------

# Source ROS2 environment
source /opt/ros/humble/setup.bash
source "$FRANKA_ROS2_WS/install/setup.bash"

if [ "$1" == "server" ]; then
    # ---- Mode 2: Start the HTTP Flask server ----
    echo "=== Starting franka_server_ros2.py ==="
    cd "$(dirname "$0")/.."
    python3 robot_servers/franka_server_ros2.py \
        --robot_ip="$ROBOT_IP" \
        --gripper_type="$GRIPPER_TYPE" \
        --flask_url="$FLASK_URL" \
        --flask_port="$FLASK_PORT" \
        --arm_id="$ARM_ID" \
        --gripper_ns="$GRIPPER_NS" \
        --reset_joint_target="$RESET_JOINT"
else
    # ---- Mode 1: 启动硬件 ----
    echo "=== Launching hardware with xacro-generated FR3 URDF ==="

    echo "Generating URDF with xacro ..."
    xacro "$FRANKA_ROS2_WS/src/franka_bringup/urdf/franka_arm.urdf.xacro" \
        robot_type:="$ARM_ID" \
        robot_ip:="$ROBOT_IP" \
        hand:=false \
        > /tmp/robot.urdf

    if [ ! -s /tmp/robot.urdf ]; then
        echo "[ERROR] xacro 生成 URDF 失败（输出为空）" >&2
        exit 1
    fi
    grep -q '<param name="robot_ip">'"$ROBOT_IP"'</param>' /tmp/robot.urdf \
        || { echo "[ERROR] URDF 中 robot_ip 写入失败" >&2; exit 1; }
    echo "--- URDF 关键信息确认 ---"
    grep -n 'robot_ip' /tmp/robot.urdf
    echo "--------------------------"
    
    # 启动底层
    echo "Starting robot_state_publisher ..."
    ros2 run robot_state_publisher robot_state_publisher /tmp/robot.urdf &
    sleep 1

    echo "Starting ros2_control_node ..."
    ros2 run controller_manager ros2_control_node \
        --ros-args \
        -p robot_ip:="$ROBOT_IP" \
        --params-file "$CONTROLLERS_YAML" &

    echo "Waiting for controller_manager to initialize ..."
    sleep 4

    echo "Spawning franka_robot_state_broadcaster ..."
    ros2 run controller_manager spawner franka_robot_state_broadcaster

    echo "Spawning cartesian_impedance_controller ..."
    ros2 run controller_manager spawner cartesian_impedance_controller \
        --controller-ros-args="-p arm_id:=$ARM_ID"
    # ros2 run controller_manager spawner cartesian_impedance_controller --controller-ros-args="-p control_mode:=2"  \
    #       --controller-ros-args="-p arm_id:=$ARM_ID"

    # ==========================================
    # 新增：启动夹爪节点
    # ==========================================
    echo "Starting franka_gripper_node ..."
    #ros2 run franka_gripper franka_gripper_node --ros-args -p robot_ip:="$ROBOT_IP" -p joint_names:="[fr3_finger_joint1, fr3_finger_joint2]" &

    wait
fi