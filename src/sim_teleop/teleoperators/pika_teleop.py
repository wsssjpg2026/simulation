"""PikaSenseTeleoperator — LeRobot Teleoperator 适配器（Pika 主控端）。

数据直通模式：get_action() 直接使用 PoseSource 的原始位姿计算增量 ΔT，
不做位置 EMA 滤波或旋转 SLERP 滤波。
ΔT 是纯人手运动意图，机械臂无关、设备无关。
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from sim_teleop.math.transforms import compute_delta, quat_to_matrix
from sim_teleop.pose.base import HealthStatus, PoseSource

logger = logging.getLogger(__name__)


class PikaSenseTeleoperator:
    """Pika Sense 遥操作适配器（数据直通）。

    Args:
        pose_source: 位姿数据源（Pika/ROS/Mock 等）
    """

    name = "pika_sense"

    def __init__(self, pose_source: PoseSource, **kwargs):
        self._pose_source = pose_source
        self._connected = False
        self._T_begin: np.ndarray | None = None

    @property
    def action_features(self) -> dict:
        return {
            "delta_pos": (3,),
            "delta_quat": (4,),
            "gripper": float,
        }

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
        self._pose_source.connect()
        self._connected = True
        self._T_begin = None
        logger.info("PikaSenseTeleoperator connected.")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def step(self) -> None:
        self._pose_source.advance()

    def reset_reference(self) -> None:
        """锁定当前位姿为基准 T_begin。"""
        pos, rot = self._pose_source.get_latest_pose()
        self._T_begin = quat_to_matrix(pos, rot)
        logger.debug("T_begin locked at pos=%s", pos)

    def get_action(self) -> dict:
        """计算并返回世界坐标系增量 + gripper（数据直通，无滤波）。"""
        if self._T_begin is None:
            self.reset_reference()

        pos, rot = self._pose_source.get_latest_pose()
        T_end = quat_to_matrix(pos, rot)

        delta_pos = T_end[:3, 3] - self._T_begin[:3, 3]

        dT = compute_delta(self._T_begin, T_end)
        delta_quat = np.zeros(4)
        mujoco.mju_mat2Quat(delta_quat, dT[:3, :3].flatten())

        gripper = self._pose_source.get_latest_gripper()

        return {
            "delta_pos": delta_pos,
            "delta_quat": delta_quat,
            "gripper": gripper,
        }

    def send_feedback(self, feedback: dict) -> None:
        pass

    def check_health(self) -> HealthStatus | None:
        return self._pose_source.check_health()

    def get_latest_rotation(self) -> np.ndarray:
        """返回当前 pika 绝对旋转 [w,x,y,z]（re-center 朝向对齐用）。"""
        _, rot = self._pose_source.get_latest_pose()
        return rot

    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回当前 pika 绝对位姿 (position[3], rotation[w,x,y,z])（re-center 对齐用）。"""
        return self._pose_source.get_latest_pose()

    def disconnect(self) -> None:
        self._pose_source.disconnect()
        self._connected = False
        logger.info("PikaSenseTeleoperator disconnected.")
