#!/bin/bash
# 遥操 wrapper：清理旧日志 → 运行遥操
#
# 用法:
#   bash scripts/run_teleop.sh              # 纯遥操
#   bash scripts/run_teleop.sh record       # 录制数据集
#
# 日志落盘到 data/default/logs/<timestamp>.log（由 Python logging_config 生成）
# 包含 PoseMonitor 汇总（每 300 帧输出位姿质量指标）
#
# 前提: start_pika_sim.sh 已在另一个终端运行

set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR="$SCRIPT_DIR/.."
LOG_DIR="$PROJECT_DIR/data/default/logs"

# ── 清理旧遥操日志 ──
# 只清 Python 生成的 <timestamp>.log（数字开头），保留 start_pika_sim.sh
# 的 pika_sim_*.log（两终端并行运行时互不干扰）。
mkdir -p "$LOG_DIR"
OLD_COUNT=$(ls -1 "$LOG_DIR"/[0-9]*.log 2>/dev/null | wc -l)
if [ "$OLD_COUNT" -gt 0 ]; then
    rm -f "$LOG_DIR"/[0-9]*.log
    echo "Cleaned $OLD_COUNT old teleop log(s)"
fi

# ── 运行遥操 ──
cd "$PROJECT_DIR"
MODE="${1:-teleoperate}"

if [ "$MODE" = "record" ]; then
    exec conda run -n mujoco sim-teleop-record --robot.scene_path=configs/jaka_dual_table.yaml
else
    exec conda run -n mujoco sim-teleop-teleoperate --robot.scene_path=configs/jaka_dual_table.yaml
fi
