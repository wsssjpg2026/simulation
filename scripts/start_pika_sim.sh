#!/bin/bash
# 启动 Pika Sense 位姿 + 夹爪（仿真专用，不含物理相机）
#
# 发布 topic:
#   /pika_pose_l, /pika_pose_r     — geometry_msgs/PoseStamped
#   /gripper_l/data, /gripper_r/data — data_msgs/Gripper
#
# 前提: tracker 序列号已通过 pika_localization_setup.bash 配置

set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# source pika_ros 环境（提供 sensor_tools + pika_locator 包）
source /home/catl/pika_ros/install/setup.bash

# 用 ROS_PACKAGE_PATH 让 roslaunch 能找到 simulation/launch
export ROS_PACKAGE_PATH="${SCRIPT_DIR}/..:${ROS_PACKAGE_PATH}"

exec roslaunch "${SCRIPT_DIR}/../launch/pika_sim.launch" "$@"
