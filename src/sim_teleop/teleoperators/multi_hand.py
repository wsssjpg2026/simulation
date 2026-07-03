"""MultiHandTeleoperator — 多手遥操作适配器。

双臂场景中包装两个 PikaSenseTeleoperator（左手 + 右手），
get_action() 返回按臂分组的组合 action：
    {"left": {"delta_pos":..., "delta_quat":..., "gripper":...},
     "right": {...}}

SimRobot.send_action 接收此格式并分别对每臂求解 IK。
"""

from __future__ import annotations

import logging

from sim_teleop.pose.base import HealthStatus
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

logger = logging.getLogger(__name__)


class MultiHandTeleoperator:
    """多手遥操作适配器（组合多个 PikaSenseTeleoperator）。

    实现 LeRobot Teleoperator 接口。get_action() 返回按 side 分组的
    组合 action，供 SimRobot 多臂 send_action 使用。

    Args:
        teleops: 按臂分组的 PikaSenseTeleoperator 字典，如
                 {"left": teleop_l, "right": teleop_r}
    """

    name = "multi_hand"

    def __init__(self, teleops: dict[str, PikaSenseTeleoperator]):
        if not teleops:
            raise ValueError("teleops 不能为空")
        self._teleops = teleops
        self._connected = False

    @property
    def action_features(self) -> dict:
        """组合 action_features（不直接进入数据集，数据集 action 来自 SimRobot）。"""
        return {side: t.action_features for side, t in self._teleops.items()}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        for side, teleop in self._teleops.items():
            teleop.connect()
            logger.info("MultiHand teleop [%s] connected", side)
        self._connected = True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def step(self) -> None:
        """推进所有输入设备一帧。"""
        for teleop in self._teleops.values():
            teleop.step()

    def reset_reference(self) -> None:
        """锁定所有手的当前位姿为基准 T_begin。"""
        for side, teleop in self._teleops.items():
            teleop.reset_reference()
            logger.debug("MultiHand T_begin [%s] locked", side)

    def get_latest_rotations(self) -> dict:
        """返回各手当前 pika 绝对旋转 {side: [w,x,y,z]}（re-center 朝向对齐用）。"""
        return {side: t.get_latest_rotation() for side, t in self._teleops.items()}

    def get_latest_poses(self) -> dict:
        """返回各手当前 pika 绝对位姿 {side: (pos[3], rot[w,x,y,z])}（re-center 对齐用）。"""
        return {side: t.get_latest_pose() for side, t in self._teleops.items()}

    def get_action(self) -> dict:
        """返回按臂分组的组合 action。

        Returns:
            {"left": {"delta_pos":..., "delta_quat":..., "gripper":...},
             "right": {...}}
        """
        return {side: teleop.get_action() for side, teleop in self._teleops.items()}

    def send_feedback(self, feedback: dict) -> None:
        pass

    def check_health(self) -> dict[str, HealthStatus | None]:
        """检查所有手的数据健康状态。

        Returns:
            按 side 分组的 HealthStatus 字典
        """
        return {side: teleop.check_health() for side, teleop in self._teleops.items()}

    def disconnect(self) -> None:
        for side, teleop in self._teleops.items():
            teleop.disconnect()
        self._connected = False
        logger.info("MultiHand teleoperator disconnected")
