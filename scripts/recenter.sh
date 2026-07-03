#!/bin/bash
# Re-center：重新锁定中立位（T_begin + T_zero 于当前位姿）。
#
# 在遥操运行时，于【任一已 source ROS 的终端】执行：
#   bash scripts/recenter.sh
#
# 典型用法：拿起 pika 摆好握姿 → 跑这个脚本 → 当前 pika 位姿与机械臂位姿
# 成为新中立位，之后的增量运动从此处算起。
#
# 前提: run_teleop.sh 正在运行（它订阅了 /sim_teleop/recenter）。

source /opt/ros/noetic/setup.bash 2>/dev/null
rostopic pub /sim_teleop/recenter std_msgs/Empty --once
