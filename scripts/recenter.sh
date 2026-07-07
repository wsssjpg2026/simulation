#!/bin/bash
# Re-center：重新锁定中立位。
#
# 用法:
#   bash scripts/recenter.sh            # 仅同步姿态（rx,ry,rz → pika），位置不变
#   bash scripts/recenter.sh full       # 完整：姿态同步 + 两臂 y 间距对齐（夹爪间递物）
#   bash scripts/recenter.sh orient     # 同无参，仅姿态
#
# 两种模式（run_teleop.sh 同时订阅这两个 topic）：
#   /sim_teleop/recenter         → full
#   /sim_teleop/recenter_orient  → orient（默认）
#
# 典型用法：拿起 pika 摆好握姿 → 跑这个脚本 → 当前 pika 位姿与机械臂位姿
# 成为新中立位，之后的增量运动从此处算起。
#
# 前提: run_teleop.sh 正在运行。

source /opt/ros/noetic/setup.bash 2>/dev/null

MODE="${1:-orient}"
case "$MODE" in
  full)
    TOPIC="/sim_teleop/recenter"
    ;;
  orient)
    TOPIC="/sim_teleop/recenter_orient"
    ;;
  *)
    echo "用法: bash scripts/recenter.sh [full|orient]" >&2
    echo "  无参 / orient = 仅同步姿态（位置不变）" >&2
    echo "  full         = 姿态 + 两臂 y 间距对齐" >&2
    exit 1
    ;;
esac

rostopic pub "$TOPIC" std_msgs/Empty --once
