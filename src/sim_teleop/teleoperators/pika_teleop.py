"""PikaSenseTeleoperator — LeRobot Teleoperator 适配器（Pika 主控端）。

持有 PoseSource 实例，get_action() 计算增量 ΔT = inv(T_begin) * T_end（ADR-0002）。
ΔT 是纯人手运动意图，机械臂无关、设备无关。

不依赖具体机械臂——切换机械臂品牌时 Teleop 完全不动。
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from sim_teleop.math.transforms import compute_delta
from sim_teleop.pose.base import PoseSource

logger = logging.getLogger(__name__)


def _pose_to_matrix(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """从 position + quaternion [w,x,y,z] 直接构建 4×4 齐次变换矩阵。"""
    T = np.eye(4)
    T[:3, 3] = pos
    mat_flat = np.zeros(9)
    mujoco.mju_quat2Mat(mat_flat, quat)
    T[:3, :3] = mat_flat.reshape(3, 3)
    return T


class PikaSenseTeleoperator:
    """Pika Sense 遥操作适配器。

    实现 LeRobot Teleoperator 接口。get_action() 返回增量 ΔT
    和夹爪值（ADR-0001, ADR-0002）。

    Args:
        pose_source: 位姿数据源（Pika/ROS/Mock 等）
    """

    name = "pika_sense"

    def __init__(self, pose_source: PoseSource):
        self._pose_source = pose_source
        self._connected = False
        self._T_begin: np.ndarray | None = None

    @property
    def action_features(self) -> dict:
        """ΔT 展平为 7 维（xyz 平移 + wxyz 四元数）+ gripper。

        注意：这些值不直接进入数据集——数据集 action 来自
        SimRobot.send_action() 返回值（ADR-0001）。
        """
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
        """推进输入设备一帧。

        真实设备（ROS）中为 no-op（位姿通过回调异步更新）。
        Mock 设备中委托给 pose_source.advance()。
        """
        if hasattr(self._pose_source, "advance"):
            self._pose_source.advance()

    def reset_reference(self) -> None:
        """锁定当前位姿为基准 T_begin（episode 开始时调用）。"""
        pos, rot = self._pose_source.get_latest_pose()
        self._T_begin = _pose_to_matrix(pos, rot)
        logger.debug("T_begin locked at pos=%s", pos)

    def get_action(self) -> dict:
        """计算并返回增量 ΔT + gripper。

        第一次调用时自动锁定 T_begin（如果未通过 reset_reference 锁定）。
        """
        if self._T_begin is None:
            self.reset_reference()

        pos, rot = self._pose_source.get_latest_pose()
        T_end = _pose_to_matrix(pos, rot)

        dT = compute_delta(self._T_begin, T_end)

        delta_pos = dT[:3, 3]
        delta_mat = dT[:3, :3]
        delta_quat = np.zeros(4)
        mujoco.mju_mat2Quat(delta_quat, delta_mat.flatten())

        gripper = self._pose_source.get_latest_gripper()

        return {
            "delta_pos": delta_pos,
            "delta_quat": delta_quat,
            "gripper": gripper,
        }

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        self._pose_source.disconnect()
        self._connected = False
        logger.info("PikaSenseTeleoperator disconnected.")
