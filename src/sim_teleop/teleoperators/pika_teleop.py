"""PikaSenseTeleoperator — LeRobot Teleoperator 适配器（Pika 主控端）。

持有 PoseSource 实例，get_action() 计算增量 ΔT = inv(T_begin) * T_end（ADR-0002）。
ΔT 是纯人手运动意图，机械臂无关、设备无关。

不依赖具体机械臂——切换机械臂品牌时 Teleop 完全不动。
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from sim_teleop.math.transforms import compute_delta, quat_to_matrix
from sim_teleop.pose.base import HealthStatus, PoseSource

logger = logging.getLogger(__name__)


class PikaSenseTeleoperator:
    """Pika Sense 遥操作适配器。

    实现 LeRobot Teleoperator 接口。get_action() 返回增量 ΔT
    和夹爪值（ADR-0001, ADR-0002）。

    Args:
        pose_source: 位姿数据源（Pika/ROS/Mock 等）
    """

    name = "pika_sense"

    def __init__(self, pose_source: PoseSource, position_filter_alpha: float = 0.2):
        self._pose_source = pose_source
        self._connected = False
        self._T_begin: np.ndarray | None = None
        self._filter_alpha = position_filter_alpha
        self._smoothed_pos: np.ndarray | None = None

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

        实时源（ROS）默认 no-op（位姿通过回调异步更新）；
        回放源（Mock）覆盖 advance() 推进帧。PoseSource 基类提供默认
        实现，故无需 hasattr 防御。
        """
        self._pose_source.advance()

    def reset_reference(self) -> None:
        """锁定当前位姿为基准 T_begin（episode 开始时调用）。"""
        pos, rot = self._pose_source.get_latest_pose()
        self._smoothed_pos = pos.copy()
        self._T_begin = quat_to_matrix(pos, rot)
        logger.debug("T_begin locked at pos=%s", pos)

    def get_action(self) -> dict:
        """计算并返回世界坐标系增量 + gripper。

        delta_pos 为世界坐标系下的位移（T_end_pos - T_begin_pos）。
        位置经低通滤波平滑 Pika 噪声后再计算增量。
        第一次调用时自动锁定 T_begin。
        """
        if self._T_begin is None:
            self.reset_reference()

        pos, rot = self._pose_source.get_latest_pose()

        # 低通滤波：平滑 Pika 定位噪声（volatility 可达 20cm+）
        if self._smoothed_pos is not None:
            a = self._filter_alpha
            pos = a * pos + (1.0 - a) * self._smoothed_pos
        self._smoothed_pos = pos.copy()

        T_end = quat_to_matrix(pos, rot)

        # 世界坐标系位移（直观方向映射）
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
        """委托 pose_source.check_health()。

        PoseSource 基类提供默认实现（无监控时返回 None），
        故无需 hasattr 防御。

        Returns:
            HealthStatus，或 None（pose_source 无健康监控时）
        """
        return self._pose_source.check_health()

    def disconnect(self) -> None:
        self._pose_source.disconnect()
        self._connected = False
        logger.info("PikaSenseTeleoperator disconnected.")
