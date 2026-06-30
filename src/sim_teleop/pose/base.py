"""PoseSource 抽象基类 — 统一位姿数据源接口。

所有遥操设备（Pika Sense、SpaceMouse 等）通过实现此接口接入框架。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class PoseSource(ABC):
    """位姿数据源抽象接口。

    定义遥操设备统一的位姿读取协议。具体实现包括：
    - ROSPoseSource：订阅 ROS topic（MVP）
    - SDKPoseSource：pika_sdk 直连（后续）
    - MockPoseSource：测试用，回放预录序列
    """

    @abstractmethod
    def connect(self) -> None:
        """建立与数据源的连接。"""

    @abstractmethod
    def disconnect(self) -> None:
        """断开与数据源的连接。"""

    @abstractmethod
    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回最新位姿。

        Returns:
            position: xyz 位置, shape (3,)
            rotation: 四元数 [w, x, y, z], shape (4,)
        """

    @abstractmethod
    def get_latest_gripper(self) -> float:
        """返回最新夹爪开合值。

        Returns:
            夹爪开合度（0.0=闭合, 1.0=张开，具体范围由实现定义）
        """
