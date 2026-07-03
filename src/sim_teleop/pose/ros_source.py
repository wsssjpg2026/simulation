"""ROSPoseSource — 通过 ROS topic 获取 Pika Sense 位姿和夹爪数据。

订阅 Pika Sense 发布的 ROS topic，后台回调异步更新缓存。
get_latest_pose() / get_latest_gripper() 非阻塞返回缓存值。

数据直通模式：不做任何滤波/剔除/冻结，原始数据直接缓存。
内置 PoseMonitor 记录帧间跳变、频率、accurate 标志等 debug 指标，
定期输出汇总日志帮助定位数据质量问题。

Topic 约定（Pika ROS 默认）：
  /pika_pose_l, /pika_pose_r   — geometry_msgs/PoseStamped
  /gripper_l/data, /gripper_r/data — data_msgs/Gripper
  /pika_localization_status_{l|r} — data_msgs/LocalizationStatus（accurate 标志）
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from sim_teleop.pose.base import HealthStatus, PoseSource
from sim_teleop.pose.monitor import PoseMonitor

logger = logging.getLogger(__name__)

try:
    import rospy
    _ROSPY_AVAILABLE = True
except ImportError:
    rospy = None  # type: ignore[assignment]
    _ROSPY_AVAILABLE = False

_VALID_SIDES = ("left", "right")


class ROSPoseSource(PoseSource):
    """通过 ROS topic 获取 Pika Sense 位姿的 PoseSource（数据直通 + 质量监控）。

    Args:
        side: "left" 或 "right"
        node_name: rospy 节点名
        pose_topic: 自定义位姿 topic
        gripper_topic: 自定义夹爪 topic
        connect_timeout_s: connect 时等待首批消息的超时秒数
        gripper_max_distance: 夹爪完全张开时的物理距离（米）
        expected_pose_freq: 位姿数据期望频率（Hz）
        expected_gripper_freq: 夹爪数据期望频率（Hz）
        freq_tolerance: 频率偏差容忍度（比例）
        staleness_timeout_s: 数据过期阈值（秒）
        require_gripper: connect 时是否等待夹爪 topic
        freq_buffer_size: 频率计算用的最大时间戳样本数
        status_topic: 定位质量 topic
        monitor_interval: 监控汇总日志输出间隔（帧数，默认 300）
    """

    def __init__(
        self,
        side: str,
        node_name: str = "sim_teleop_pika",
        pose_topic: str | None = None,
        gripper_topic: str | None = None,
        connect_timeout_s: float = 2.0,
        gripper_max_distance: float = 0.098,
        expected_pose_freq: float | None = None,
        expected_gripper_freq: float | None = None,
        freq_tolerance: float = 0.3,
        staleness_timeout_s: float = 1.0,
        require_gripper: bool = True,
        freq_buffer_size: int = 100,
        status_topic: str | None = None,
        monitor_interval: int = 300,
    ):
        if side not in _VALID_SIDES:
            raise ValueError(f"side must be 'left' or 'right', got '{side}'")

        self._side = side
        self._node_name = node_name
        suffix = side[0]
        self._pose_topic = pose_topic or f"/pika_pose_{suffix}"
        self._gripper_topic = gripper_topic or f"/gripper_{suffix}/data"
        self._status_topic = status_topic or f"/pika_localization_status_{suffix}"
        self._connect_timeout_s = connect_timeout_s
        self._gripper_max_distance = gripper_max_distance
        self._require_gripper = require_gripper

        self._expected_pose_freq = expected_pose_freq
        self._expected_gripper_freq = expected_gripper_freq
        self._freq_tolerance = freq_tolerance
        self._staleness_timeout_s = staleness_timeout_s
        self._pose_timestamps: deque[float] = deque(maxlen=freq_buffer_size)
        self._gripper_timestamps: deque[float] = deque(maxlen=freq_buffer_size)

        self._position: np.ndarray | None = None
        self._rotation: np.ndarray | None = None
        self._gripper: float | None = None
        self._lock = threading.Lock()
        self._pose_received = False
        self._gripper_received = False
        self._accurate = True

        self._sub_pose = None
        self._sub_gripper = None
        self._sub_status = None

        self._monitor = PoseMonitor(side=side, log_interval=monitor_interval)

    # ── PoseSource 接口 ──────────────────────────────────────────

    def connect(self) -> None:
        if not _ROSPY_AVAILABLE:
            msg = "rospy is not available. Install ROS and rospkg: pip install rospkg"
            logger.error(msg)
            raise RuntimeError(msg)

        if not rospy.core.is_initialized():
            rospy.init_node(self._node_name, anonymous=True)

        try:
            from data_msgs.msg import Gripper
            from geometry_msgs.msg import PoseStamped
        except ImportError as e:
            msg = f"ROS message package not available: {e}. Ensure ROS environment is sourced."
            logger.error(msg)
            raise RuntimeError(msg) from e

        try:
            pose_msg = rospy.wait_for_message(
                self._pose_topic, PoseStamped, timeout=self._connect_timeout_s
            )
        except rospy.ROSException:
            logger.error(
                "ROSPoseSource[%s] timed out waiting for pose on %s",
                self._side, self._pose_topic,
            )
            raise

        self._pose_callback(pose_msg)

        if self._require_gripper:
            try:
                gripper_msg = rospy.wait_for_message(
                    self._gripper_topic, Gripper, timeout=self._connect_timeout_s
                )
            except rospy.ROSException:
                logger.error(
                    "ROSPoseSource[%s] timed out waiting for gripper on %s",
                    self._side, self._gripper_topic,
                )
                raise
            self._gripper_callback(gripper_msg)
        else:
            logger.info(
                "ROSPoseSource[%s] gripper optional, skipping wait_for_message",
                self._side,
            )

        self._sub_pose = rospy.Subscriber(
            self._pose_topic, PoseStamped, self._pose_callback
        )
        if self._require_gripper:
            self._sub_gripper = rospy.Subscriber(
                self._gripper_topic, Gripper, self._gripper_callback
            )

        try:
            from data_msgs.msg import LocalizationStatus
            self._sub_status = rospy.Subscriber(
                self._status_topic, LocalizationStatus, self._status_callback
            )
            logger.info(
                "ROSPoseSource[%s] monitoring localization status: %s",
                self._side, self._status_topic,
            )
        except ImportError:
            logger.warning(
                "ROSPoseSource[%s] LocalizationStatus msg unavailable", self._side,
            )

        logger.info(
            "ROSPoseSource[%s] connected: pose=%s, gripper=%s",
            self._side, self._pose_topic, self._gripper_topic,
        )

    def disconnect(self) -> None:
        if self._sub_pose is not None:
            self._sub_pose.unregister()
            self._sub_pose = None
        if self._sub_gripper is not None:
            self._sub_gripper.unregister()
            self._sub_gripper = None
        if self._sub_status is not None:
            self._sub_status.unregister()
            self._sub_status = None

        self._monitor.log_summary(force=True)

        with self._lock:
            self._position = None
            self._rotation = None
            self._gripper = None
            self._pose_received = False
            self._gripper_received = False

        logger.info("ROSPoseSource[%s] disconnected.", self._side)

    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if self._position is None or self._rotation is None:
                raise RuntimeError("No pose data received yet")
            return self._position.copy(), self._rotation.copy()

    def get_latest_gripper(self) -> float:
        with self._lock:
            if self._gripper is None:
                raise RuntimeError("No gripper data received yet")
            return self._gripper

    # ── 频率监控（Issue 008）─────────────────────────────────────

    def _record_timestamp(self, buffer: deque[float], ts: float | None = None) -> None:
        buffer.append(ts if ts is not None else time.monotonic())

    def _record_pose_timestamp(self, ts: float | None = None) -> None:
        self._record_timestamp(self._pose_timestamps, ts)

    def _record_gripper_timestamp(self, ts: float | None = None) -> None:
        self._record_timestamp(self._gripper_timestamps, ts)

    def _compute_freq(self, timestamps: deque[float]) -> float | None:
        if len(timestamps) < 2:
            return None
        ts_list = list(timestamps)
        duration = ts_list[-1] - ts_list[0]
        if duration <= 0:
            return None
        return (len(ts_list) - 1) / duration

    def get_pose_frequency(self) -> float | None:
        with self._lock:
            return self._compute_freq(self._pose_timestamps)

    def get_gripper_frequency(self) -> float | None:
        with self._lock:
            return self._compute_freq(self._gripper_timestamps)

    def _staleness(self, buffer: deque[float], now: float) -> tuple[bool, float]:
        if len(buffer) == 0:
            return False, 0.0
        elapsed = now - buffer[-1]
        return elapsed > self._staleness_timeout_s, elapsed

    def _warn_freq_if_abnormal(
        self, kind: str, freq: float | None, expected: float | None
    ) -> None:
        if freq is None or expected is None:
            return
        ratio = freq / expected
        if ratio < (1.0 - self._freq_tolerance) or ratio > (1.0 + self._freq_tolerance):
            logger.warning(
                "ROSPoseSource[%s] %s freq abnormal: %.1fHz (expected %.1fHz)",
                self._side, kind, freq, expected,
            )

    def check_health(self) -> HealthStatus:
        now = time.monotonic()
        status = HealthStatus()

        with self._lock:
            status.pose_freq = self._compute_freq(self._pose_timestamps)
            status.gripper_freq = self._compute_freq(self._gripper_timestamps)
            status.pose_stale, pose_elapsed = self._staleness(
                self._pose_timestamps, now
            )
            status.gripper_stale, gripper_elapsed = self._staleness(
                self._gripper_timestamps, now
            )

        self._warn_freq_if_abnormal("pose", status.pose_freq, self._expected_pose_freq)
        self._warn_freq_if_abnormal(
            "gripper", status.gripper_freq, self._expected_gripper_freq
        )

        for kind, stale, elapsed in (
            ("pose", status.pose_stale, pose_elapsed),
            ("gripper", status.gripper_stale, gripper_elapsed),
        ):
            if stale:
                logger.warning(
                    "ROSPoseSource[%s] %s data stale: %.2fs no update",
                    self._side, kind, elapsed,
                )

        return status

    # ── ROS 回调（rospy 在独立线程中调用）────────────────────────

    def _status_callback(self, msg) -> None:
        """LocalizationStatus 回调：记录 accurate 标志变化。"""
        try:
            accurate = bool(msg.accurate)
        except (AttributeError, TypeError) as e:
            logger.warning(
                "ROSPoseSource[%s] malformed status message: %s", self._side, e
            )
            return

        with self._lock:
            prev = self._accurate
            self._accurate = accurate

        self._monitor.record_accurate(accurate)

        if prev and not accurate:
            logger.warning("ROSPoseSource[%s] tracking lost (accurate=false)", self._side)
        elif not prev and accurate:
            logger.info("ROSPoseSource[%s] tracking restored (accurate=true)", self._side)

    def _pose_callback(self, msg) -> None:
        """PoseStamped 回调：提取 position + quaternion，转换顺序。

        数据直通——不做任何滤波/剔除，原始数据直接缓存。
        同时记录帧间跳变到 PoseMonitor 供 debug 分析。
        """
        try:
            pos = np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ])
            rot = np.array([
                msg.pose.orientation.w,
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
            ])
        except (AttributeError, TypeError) as e:
            logger.warning("ROSPoseSource[%s] malformed pose message: %s", self._side, e)
            return

        with self._lock:
            prev_pos = self._position
            prev_rot = self._rotation
            self._position = pos
            self._rotation = rot
            self._record_pose_timestamp()
            if not self._pose_received:
                self._pose_received = True
                logger.debug(
                    "ROSPoseSource[%s] first pose received: pos=%s", self._side, pos
                )

        if prev_pos is not None and prev_rot is not None:
            self._monitor.record_frame(pos, prev_pos, rot, prev_rot)

    def _gripper_callback(self, msg) -> None:
        """Gripper 回调：提取 distance（米）并归一化到 [0.0, 1.0]。"""
        try:
            raw_distance = float(msg.distance)
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning(
                "ROSPoseSource[%s] malformed gripper message: %s", self._side, e
            )
            return

        normalized = max(0.0, min(raw_distance / self._gripper_max_distance, 1.0))

        with self._lock:
            self._gripper = normalized
            self._record_gripper_timestamp()
            if not self._gripper_received:
                self._gripper_received = True
                logger.debug(
                    "ROSPoseSource[%s] first gripper received: dist=%.4fm → %.3f",
                    self._side, raw_distance, normalized,
                )
