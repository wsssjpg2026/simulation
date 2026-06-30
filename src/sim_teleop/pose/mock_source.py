"""MockPoseSource — 测试用 PoseSource 实现。

回放预录位姿序列。advance() 推进帧，get_latest_*() 读取当前帧（无副作用）。
到末尾后 advance() 停在最后一帧（不循环）。
"""

from __future__ import annotations

import numpy as np

from sim_teleop.pose.base import PoseSource


class MockPoseSource(PoseSource):
    """回放预录位姿序列的 PoseSource。

    Args:
        trajectory: 预录轨迹列表，每帧是 (pose, gripper) 元组，
            pose 是 (position[3], rotation[4])，gripper 是 float。
    """

    def __init__(self, trajectory: list[tuple[tuple[np.ndarray, np.ndarray], float]]):
        self._trajectory = trajectory
        self._idx = 0

    def connect(self) -> None:
        self._idx = 0

    def disconnect(self) -> None:
        self._idx = 0

    def advance(self) -> None:
        """推进到下一帧。到末尾后停在最后一帧。"""
        if self._idx < len(self._trajectory) - 1:
            self._idx += 1

    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pose, _ = self._trajectory[self._idx]
        return pose

    def get_latest_gripper(self) -> float:
        _, gripper = self._trajectory[self._idx]
        return gripper
