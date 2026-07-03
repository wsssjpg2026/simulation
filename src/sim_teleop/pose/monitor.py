"""PoseMonitor — 位姿数据质量监控器（数据源无关）。

记录每帧的帧间跳变指标，每 log_interval 帧输出一次汇总日志，帮助定位
数据质量问题。最初随 ROSPoseSource 引入，因 TFPoseSource 同样需要监控而
提取为独立模块，避免每个 PoseSource 实现都依赖 ros_source。

记录的指标：
- pos_jump: 帧间位置跳变 (m)
- rot_jump: 帧间旋转角度变化 (rad)
- accurate: 定位器 accurate 标志 (bool)
- frame_count: 总帧数

汇总日志包含：帧数、平均/最大/中位数 pos_jump、平均/最大 rot_jump、
accurate 帧占比、实际频率。
"""

from __future__ import annotations

import logging
import time
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)


class PoseMonitor:
    """位姿数据质量监控器。

    在 PoseSource 实现的位姿更新路径中被调用，记录每帧的帧间跳变指标，
    每 log_interval 帧输出一次汇总日志。

    Args:
        side: 数据源标识（如 "left"/"right"），仅用于日志
        log_interval: 汇总日志输出间隔（帧数，默认 300）
    """

    def __init__(self, side: str, log_interval: int = 300):
        self._side = side
        self._log_interval = log_interval
        self._frame_count = 0
        self._pos_jumps: deque[float] = deque(maxlen=log_interval)
        self._rot_jumps: deque[float] = deque(maxlen=log_interval)
        self._accurate_count = 0
        self._total_accurate_samples = 0
        self._t_start: float | None = None

    def record_frame(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        rot: np.ndarray,
        prev_rot: np.ndarray,
    ) -> None:
        """记录一帧的跳变指标。"""
        if self._t_start is None:
            self._t_start = time.monotonic()

        pos_jump = float(np.linalg.norm(pos - prev_pos))
        rot_dot = float(np.clip(np.dot(rot, prev_rot), -1.0, 1.0))
        rot_jump = 2.0 * abs(rot_dot)

        self._pos_jumps.append(pos_jump)
        self._rot_jumps.append(rot_jump)
        self._frame_count += 1

        if self._frame_count % self._log_interval == 0:
            self.log_summary()

    def record_accurate(self, accurate: bool) -> None:
        """记录 accurate 标志。"""
        self._total_accurate_samples += 1
        if accurate:
            self._accurate_count += 1

    def log_summary(self, force: bool = False) -> None:
        """输出汇总日志。"""
        if len(self._pos_jumps) < 2 and not force:
            return

        pos_arr = np.array(self._pos_jumps) if self._pos_jumps else np.array([0.0])
        rot_arr = np.array(self._rot_jumps) if self._rot_jumps else np.array([0.0])

        elapsed = time.monotonic() - (self._t_start or time.monotonic())
        freq = len(pos_arr) / elapsed if elapsed > 0 else 0.0

        accurate_pct = (
            100.0 * self._accurate_count / self._total_accurate_samples
            if self._total_accurate_samples > 0
            else -1.0
        )

        logger.info(
            "PoseMonitor[%s] %d frames | "
            "pos_jump avg=%.4f max=%.4f p95=%.4f (m) | "
            "rot_jump avg=%.4f max=%.4f (rad) | "
            "accurate=%.0f%% (%d/%d) | "
            "freq=%.1fHz",
            self._side,
            self._frame_count,
            float(np.mean(pos_arr)),
            float(np.max(pos_arr)),
            float(np.percentile(pos_arr, 95)),
            float(np.mean(rot_arr)),
            float(np.max(rot_arr)),
            accurate_pct,
            self._accurate_count,
            self._total_accurate_samples,
            freq,
        )
