"""ROSPoseSource — 通过 ROS topic 获取 Pika Sense 位姿和夹爪数据。

订阅 Pika Sense 发布的 ROS topic，后台回调异步更新缓存。
get_latest_pose() / get_latest_gripper() 非阻塞返回缓存值。

构造时指定 side（"left" / "right"），每个实例只订阅单侧 topic。
双臂场景创建两个 ROSPoseSource 实例（left + right）。

Topic 约定（Pika ROS 默认）：
  /pika_pose_l, /pika_pose_r   — geometry_msgs/PoseStamped（左手/右手位姿）
  /gripper_l/data, /gripper_r/data — data_msgs/Gripper（夹爪 distance，米）

四元数转换：ROS 消息使用 [x,y,z,w]，基类 PoseSource 约定为 [w,x,y,z]。
夹爪归一化：ROS distance（米，[0, gripper_max_distance]）→ [0.0, 1.0]（0.0=闭合, 1.0=张开）。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from sim_teleop.pose.base import PoseSource

logger = logging.getLogger(__name__)

try:
    import rospy
    _ROSPY_AVAILABLE = True
except ImportError:
    rospy = None  # type: ignore[assignment]
    _ROSPY_AVAILABLE = False

_VALID_SIDES = ("left", "right")


class ROSPoseSource(PoseSource):
    """通过 ROS topic 获取 Pika Sense 位姿的 PoseSource。

    Args:
        side: "left" 或 "right"，决定默认 topic 名称
        node_name: rospy 节点名（默认 "sim_teleop_pika"）
        pose_topic: 自定义位姿 topic（默认 /pika_pose_{l|r}）
        gripper_topic: 自定义夹爪 topic（默认 /gripper_{l|r}/data）
        connect_timeout_s: connect 时等待首批消息的超时秒数（默认 2.0）
        gripper_max_distance: 夹爪完全张开时的物理距离（米，默认 0.098），
            用于将 ROS 原始 distance 归一化到 [0.0, 1.0]
        expected_pose_freq: 位姿数据期望频率（Hz），None 时不检查
        expected_gripper_freq: 夹爪数据期望频率（Hz），None 时不检查
        freq_tolerance: 频率偏差容忍度（比例，如 0.3 = ±30%）
        staleness_timeout_s: 数据过期阈值（秒），超过此时间无更新则 WARNING
        require_gripper: connect 时是否等待夹爪 topic（False 时跳过夹爪）
        freq_buffer_size: 频率计算用的最大时间戳样本数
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
    ):
        if side not in _VALID_SIDES:
            raise ValueError(f"side must be 'left' or 'right', got '{side}'")

        self._side = side
        self._node_name = node_name
        suffix = side[0]  # "l" or "r"
        self._pose_topic = pose_topic or f"/pika_pose_{suffix}"
        self._gripper_topic = gripper_topic or f"/gripper_{suffix}/data"
        self._connect_timeout_s = connect_timeout_s
        self._gripper_max_distance = gripper_max_distance
        self._require_gripper = require_gripper

        # 频率监控
        self._expected_pose_freq = expected_pose_freq
        self._expected_gripper_freq = expected_gripper_freq
        self._freq_tolerance = freq_tolerance
        self._staleness_timeout_s = staleness_timeout_s
        self._pose_timestamps: deque[float] = deque(maxlen=freq_buffer_size)
        self._gripper_timestamps: deque[float] = deque(maxlen=freq_buffer_size)

        self._position: np.ndarray | None = None
        self._rotation: np.ndarray | None = None  # [w, x, y, z]
        self._gripper: float | None = None
        self._lock = threading.Lock()
        self._pose_received = False
        self._gripper_received = False

        self._sub_pose = None
        self._sub_gripper = None

    # ── PoseSource 接口 ──────────────────────────────────────────

    def connect(self) -> None:
        """初始化 rospy 节点，校验 topic 存在，订阅 pose 和 gripper。

        连接时通过 wait_for_message 校验 topic 存在并预热缓存，
        确保 connect 返回后 get_latest_*() 立即可用。

        Raises:
            RuntimeError: rospy 未安装或 data_msgs/geometry_msgs 缺失
            rospy.ROSException: topic 在 connect_timeout_s 内无消息
        """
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

        # 校验 topic 存在（有 publisher 在发布），同时预热缓存
        try:
            pose_msg = rospy.wait_for_message(
                self._pose_topic, PoseStamped, timeout=self._connect_timeout_s
            )
        except rospy.ROSException:
            logger.error(
                "ROSPoseSource[%s] timed out waiting for pose on %s",
                self._side,
                self._pose_topic,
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
                    self._side,
                    self._gripper_topic,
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

        logger.info(
            "ROSPoseSource[%s] connected: pose=%s, gripper=%s",
            self._side,
            self._pose_topic,
            self._gripper_topic,
        )

    def disconnect(self) -> None:
        """注销 subscriber，清空缓存。"""
        if self._sub_pose is not None:
            self._sub_pose.unregister()
            self._sub_pose = None
        if self._sub_gripper is not None:
            self._sub_gripper.unregister()
            self._sub_gripper = None

        with self._lock:
            self._position = None
            self._rotation = None
            self._gripper = None
            self._pose_received = False
            self._gripper_received = False

        logger.info("ROSPoseSource[%s] disconnected.", self._side)

    def get_latest_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回最新位姿（非阻塞）。

        Returns:
            position: xyz, shape (3,)
            rotation: 四元数 [w, x, y, z], shape (4,)

        Raises:
            RuntimeError: 尚未收到任何位姿数据
        """
        with self._lock:
            if self._position is None or self._rotation is None:
                raise RuntimeError("No pose data received yet")
            return self._position.copy(), self._rotation.copy()

    def get_latest_gripper(self) -> float:
        """返回最新夹爪开合度（非阻塞，归一化 [0.0, 1.0]）。

        0.0 = 完全闭合，1.0 = 完全张开。

        Raises:
            RuntimeError: 尚未收到任何夹爪数据
        """
        with self._lock:
            if self._gripper is None:
                raise RuntimeError("No gripper data received yet")
            return self._gripper

    # ── 频率监控（Issue 008）─────────────────────────────────────

    def _record_pose_timestamp(self, ts: float | None = None) -> None:
        """记录 pose 消息到达时间戳（回调中在锁内调用）。"""
        t = ts if ts is not None else time.monotonic()
        self._pose_timestamps.append(t)

    def _record_gripper_timestamp(self, ts: float | None = None) -> None:
        """记录 gripper 消息到达时间戳（回调中在锁内调用）。"""
        t = ts if ts is not None else time.monotonic()
        self._gripper_timestamps.append(t)

    def _compute_freq(self, timestamps: deque[float]) -> float | None:
        """从时间戳列表计算实际频率。"""
        if len(timestamps) < 2:
            return None
        ts_list = list(timestamps)
        duration = ts_list[-1] - ts_list[0]
        if duration <= 0:
            return None
        return (len(ts_list) - 1) / duration

    def get_pose_frequency(self) -> float | None:
        """返回 pose 消息实际频率（Hz），数据不足时返回 None。"""
        with self._lock:
            return self._compute_freq(self._pose_timestamps)

    def get_gripper_frequency(self) -> float | None:
        """返回 gripper 消息实际频率（Hz），数据不足时返回 None。"""
        with self._lock:
            return self._compute_freq(self._gripper_timestamps)

    def check_health(self) -> dict[str, float | bool | None]:
        """检查 pose/gripper 数据健康状态，异常时记录 WARNING。

        Returns:
            dict 包含 pose_freq、gripper_freq、pose_stale、gripper_stale
        """
        now = time.monotonic()
        result: dict[str, float | bool | None] = {
            "pose_freq": None,
            "gripper_freq": None,
            "pose_stale": False,
            "gripper_stale": False,
        }

        with self._lock:
            pose_freq = self._compute_freq(self._pose_timestamps)
            gripper_freq = self._compute_freq(self._gripper_timestamps)
            result["pose_freq"] = pose_freq
            result["gripper_freq"] = gripper_freq

            pose_stale = (
                len(self._pose_timestamps) > 0
                and (now - self._pose_timestamps[-1]) > self._staleness_timeout_s
            )
            gripper_stale = (
                len(self._gripper_timestamps) > 0
                and (now - self._gripper_timestamps[-1]) > self._staleness_timeout_s
            )
            result["pose_stale"] = pose_stale
            result["gripper_stale"] = gripper_stale
            pose_stale_elapsed = (
                now - self._pose_timestamps[-1]
                if len(self._pose_timestamps) > 0 else 0.0
            )
            gripper_stale_elapsed = (
                now - self._gripper_timestamps[-1]
                if len(self._gripper_timestamps) > 0 else 0.0
            )

        if pose_freq is not None and self._expected_pose_freq is not None:
            ratio = pose_freq / self._expected_pose_freq
            if ratio < (1.0 - self._freq_tolerance) or ratio > (1.0 + self._freq_tolerance):
                logger.warning(
                    "ROSPoseSource[%s] pose freq abnormal: %.1fHz (expected %.1fHz)",
                    self._side,
                    pose_freq,
                    self._expected_pose_freq,
                )

        if gripper_freq is not None and self._expected_gripper_freq is not None:
            ratio = gripper_freq / self._expected_gripper_freq
            if ratio < (1.0 - self._freq_tolerance) or ratio > (1.0 + self._freq_tolerance):
                logger.warning(
                    "ROSPoseSource[%s] gripper freq abnormal: %.1fHz (expected %.1fHz)",
                    self._side,
                    gripper_freq,
                    self._expected_gripper_freq,
                )

        if pose_stale:
            logger.warning(
                "ROSPoseSource[%s] pose data stale: %.2fs no update",
                self._side,
                pose_stale_elapsed,
            )
        if gripper_stale:
            logger.warning(
                "ROSPoseSource[%s] gripper data stale: %.2fs no update",
                self._side,
                gripper_stale_elapsed,
            )

        return result

    # ── ROS 回调（rospy 在独立线程中调用）────────────────────────

    def _pose_callback(self, msg) -> None:
        """PoseStamped 回调：提取 position + quaternion，转换顺序。"""
        try:
            pos = np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ])
            # ROS quaternion [x, y, z, w] → base [w, x, y, z]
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
            self._position = pos
            self._rotation = rot
            self._record_pose_timestamp()
            if not self._pose_received:
                self._pose_received = True
                logger.debug(
                    "ROSPoseSource[%s] first pose received: pos=%s", self._side, pos
                )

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
                    self._side,
                    raw_distance,
                    normalized,
                )
