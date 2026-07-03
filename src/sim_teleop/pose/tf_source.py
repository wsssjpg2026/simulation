"""TFPoseSource — 通过 ROS /tf 获取 Pika Sense 位姿，夹爪来自 topic。

数据通路：get_code（纯光学追踪，无 IMU 融合）发布 /tf，
TFPoseSource 通过 tf2 Buffer 读取 parent_frame→child_frame 变换作为位姿；
夹爪仍来自 /gripper_{l|r}/data topic（由 serial_gripper_imu 节点发布）。

与 ROSPoseSource（订阅 pika_double_locator 的 /pika_pose_l/r，含 IMU 融合、噪声大）
形成对照：get_code 纯光学，坐标系在 rviz 中稳定不跳。详见 ADR / CONTEXT.md。

约定：
- 四元数格式 [w, x, y, z]（MuJoCo / Pika SDK 约定）
- parent_frame 默认 base_link（get_code 固定帧）
- child_frame 为 tracker 序列号（如 LHR-AD79F9D0），可从环境变量 pika_L_code/pika_R_code 解析
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from sim_teleop.pose.base import PoseSource
from sim_teleop.pose.monitor import PoseMonitor

logger = logging.getLogger(__name__)

try:
    import rospy
    _ROSPY_AVAILABLE = True
except ImportError:
    rospy = None  # type: ignore[assignment]
    _ROSPY_AVAILABLE = False


class TFPoseSource(PoseSource):
    """通过 ROS /tf 获取 Pika Sense 位姿的 PoseSource（位姿来自 TF，夹爪来自 topic）。

    Args:
        side: "left" 或 "right"
        parent_frame: TF 父帧（get_code 固定帧，默认 base_link）
        child_frame: TF 子帧（tracker 序列号，如 LHR-AD79F9D0）
        gripper_topic: 夹爪 topic；None 时按 side 取默认 /gripper_{l|r}/data
        gripper_max_distance: 夹爪完全张开时的物理距离（米）
        connect_timeout_s: connect 时等待 TF / 夹爪消息的超时秒数
        require_gripper: connect 时是否等待夹爪 topic
        monitor_interval: 监控汇总日志输出间隔（帧数，默认 300）
        node_name: rospy 节点名
        buffer: 注入的 tf2 Buffer（测试用）；None 时 connect 内部创建
    """

    def __init__(
        self,
        side: str,
        parent_frame: str,
        child_frame: str,
        gripper_topic: str | None = None,
        gripper_max_distance: float = 0.098,
        connect_timeout_s: float = 2.0,
        require_gripper: bool = True,
        monitor_interval: int = 300,
        node_name: str = "sim_teleop_pika",
        buffer=None,
    ):
        self._side = side
        self._parent_frame = parent_frame
        self._child_frame = child_frame
        self._node_name = node_name
        suffix = side[0]
        self._gripper_topic = gripper_topic or f"/gripper_{suffix}/data"
        self._gripper_max_distance = gripper_max_distance
        self._connect_timeout_s = connect_timeout_s
        self._require_gripper = require_gripper
        self._monitor_interval = monitor_interval

        self._buffer = buffer
        self._listener = None
        self._gripper: float | None = None
        self._sub_gripper = None
        self._lock = threading.Lock()
        self._monitor = PoseMonitor(side=side, log_interval=monitor_interval)
        self._last_pos: np.ndarray | None = None
        self._last_rot: np.ndarray | None = None

    def connect(self) -> None:
        if not _ROSPY_AVAILABLE:
            msg = "rospy is not available. Install ROS and rospkg: pip install rospkg"
            logger.error(msg)
            raise RuntimeError(msg)

        if not rospy.core.is_initialized():
            rospy.init_node(self._node_name, anonymous=True)

        # tf2 Buffer + Listener（未注入时创建）
        if self._buffer is None:
            import tf2_ros

            self._buffer = tf2_ros.Buffer()
            self._listener = tf2_ros.TransformListener(self._buffer)

        # 等待 parent→child 变换可用（阻塞至超时）
        if not self._buffer.can_transform(
            self._parent_frame,
            self._child_frame,
            rospy.Time(),
            timeout=rospy.Duration(self._connect_timeout_s),
        ):
            raise RuntimeError(
                f"TFPoseSource[{self._side}] transform "
                f"{self._parent_frame}->{self._child_frame} "
                f"unavailable after {self._connect_timeout_s}s"
            )

        try:
            from data_msgs.msg import Gripper
        except ImportError as e:
            msg = f"ROS message package not available: {e}. Ensure ROS environment is sourced."
            logger.error(msg)
            raise RuntimeError(msg) from e

        if self._require_gripper:
            try:
                gripper_msg = rospy.wait_for_message(
                    self._gripper_topic, Gripper, timeout=self._connect_timeout_s
                )
            except rospy.ROSException:
                logger.error(
                    "TFPoseSource[%s] timed out waiting for gripper on %s",
                    self._side, self._gripper_topic,
                )
                raise
            self._gripper_callback(gripper_msg)

        self._sub_gripper = rospy.Subscriber(
            self._gripper_topic, Gripper, self._gripper_callback
        )
        logger.info(
            "TFPoseSource[%s] connected: tf=%s->%s, gripper=%s",
            self._side, self._parent_frame, self._child_frame, self._gripper_topic,
        )

    def disconnect(self) -> None:
        if self._sub_gripper is not None:
            self._sub_gripper.unregister()
            self._sub_gripper = None
        self._monitor.log_summary(force=True)
        logger.info("TFPoseSource[%s] disconnected.", self._side)

    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        if self._buffer is None:
            raise RuntimeError("TFPoseSource not connected (no tf buffer)")

        try:
            tf_msg = self._buffer.lookup_transform(
                self._parent_frame, self._child_frame, rospy.Time(0)
            )
        except Exception as e:  # tf2 LookupException/ExtrapolationException 等
            # TF 瞬时中断：若有上一帧则返回（保持控制循环稳定），否则报错
            if self._last_pos is not None and self._last_rot is not None:
                logger.warning(
                    "TFPoseSource[%s] tf lookup failed, reusing last pose: %s",
                    self._side, e,
                )
                return self._last_pos.copy(), self._last_rot.copy()
            raise RuntimeError(
                f"TFPoseSource[{self._side}] tf lookup failed with no prior pose: {e}"
            ) from e

        pos = np.array([
            tf_msg.transform.translation.x,
            tf_msg.transform.translation.y,
            tf_msg.transform.translation.z,
        ])
        rot = np.array([
            tf_msg.transform.rotation.w,
            tf_msg.transform.rotation.x,
            tf_msg.transform.rotation.y,
            tf_msg.transform.rotation.z,
        ])

        if self._last_pos is not None and self._last_rot is not None:
            self._monitor.record_frame(pos, self._last_pos, rot, self._last_rot)
        self._last_pos = pos
        self._last_rot = rot

        return pos, rot

    def get_latest_gripper(self) -> float:
        with self._lock:
            if self._gripper is None:
                raise RuntimeError("No gripper data received yet")
            return self._gripper

    def _gripper_callback(self, msg) -> None:
        """Gripper 回调：提取 distance（米）并归一化到 [0.0, 1.0]。"""
        try:
            raw_distance = float(msg.distance)
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning(
                "TFPoseSource[%s] malformed gripper message: %s", self._side, e
            )
            return

        normalized = max(0.0, min(raw_distance / self._gripper_max_distance, 1.0))
        with self._lock:
            self._gripper = normalized
