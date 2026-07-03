#!/bin/bash
# 启动 Pika Sense 位姿 + 夹爪（仿真专用，不含物理相机）
#
# 位姿数据源由 launch profile 控制（默认 tf=get_code 纯光学）：
#   bash scripts/start_pika_sim.sh                       # tf (get_code, 推荐)
#   bash scripts/start_pika_sim.sh profile:=imu_fusion   # 回退 IMU 融合
#
# 发布 topic / TF:
#   profile=tf        : /tf (base_link→LHR-序列号)        — get_code
#   profile=imu_fusion: /pika_pose_l, /pika_pose_r        — pika_double_locator
#   两种共用: /gripper_l/data, /gripper_r/data
#
# 日志落盘到 data/default/logs/pika_sim_<timestamp>.log（与 run_teleop.sh 同目录）
#
# 前提: tracker 序列号已通过 pika_localization_setup.bash 配置
#       （环境变量 pika_L_code / pika_R_code）

set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR="$SCRIPT_DIR/.."
LOG_DIR="$PROJECT_DIR/data/default/logs"

# source pika_ros 环境（提供 sensor_tools + pika_locator 包）
source /home/catl/pika_ros/install/setup.bash

# 用 ROS_PACKAGE_PATH 让 roslaunch 能找到 simulation/launch
export ROS_PACKAGE_PATH="${SCRIPT_DIR}/..:${ROS_PACKAGE_PATH}"

# ── 清理旧 pika_sim 日志（保留 run_teleop 的 <timestamp>.log）──
mkdir -p "$LOG_DIR"
OLD_COUNT=$(ls -1 "$LOG_DIR"/pika_sim_*.log 2>/dev/null | wc -l)
if [ "$OLD_COUNT" -gt 0 ]; then
    rm -f "$LOG_DIR"/pika_sim_*.log
    echo "Cleaned $OLD_COUNT old pika_sim log(s)"
fi

# ── 运行 roslaunch，输出 tee 到日志文件 ──
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/pika_sim_${TIMESTAMP}.log"
echo "Pika sim log: $LOG_FILE"

# 不用 exec：需要 tee 同时写终端和文件。Ctrl+C 时 roslaunch 自行 shutdown。
# 用 PIPESTATUS[0] 透传 roslaunch 退出码（避免 tee 的 0 掩盖崩溃），故无需 pipefail。
roslaunch "${SCRIPT_DIR}/../launch/pika_sim.launch" "$@" 2>&1 | tee "$LOG_FILE"
exit "${PIPESTATUS[0]}"
