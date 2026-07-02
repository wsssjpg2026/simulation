"""PoseSource 抽象基类 — 统一位姿数据源接口。

所有遥操设备（Pika Sense、SpaceMouse 等）通过实现此接口接入框架。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class HealthStatus:
    """PoseSource 数据健康状态（频率与过期）。

    收敛 ``check_health`` 的返回类型，替代裸 ``dict[str, float|bool|None]``
    （Primitive Obsession 修复）。

    Attributes:
        pose_freq: 位姿消息实际频率（Hz），数据不足时 None
        gripper_freq: 夹爪消息实际频率（Hz），数据不足时 None
        pose_stale: 位姿数据是否过期（超过 staleness_timeout）
        gripper_stale: 夹爪数据是否过期
    """

    pose_freq: float | None = None
    gripper_freq: float | None = None
    pose_stale: bool = False
    gripper_stale: bool = False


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

    def check_health(self) -> HealthStatus | None:
        """检查数据健康状态（频率/过期）。

        默认无监控（返回 None）；具监控能力的子类（如 ROSPoseSource）
        覆盖此方法返回 HealthStatus。基类提供默认实现使调用方无需 hasattr 防御。

        Returns:
            HealthStatus（含频率/过期字段），或 None（此源无健康监控）
        """
        return None

    def advance(self) -> None:
        """推进数据源一帧。

        仅回放型源（如 MockPoseSource）覆盖此方法以推进预录序列；
        实时源（ROSPoseSource 等）默认 no-op（数据通过回调异步到达）。
        基类提供默认实现使调用方无需 hasattr 防御。
        """
        pass
