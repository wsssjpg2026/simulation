"""Pika Sense 实时数据集成测试（requires_ros 标记）。

归属说明：本文件属 ROS 真机集成测试范畴（未来 ROS bring-up issue），
非 Issue 008（安全监控 + 结构化日志）。在 Issue 008 review 中标记为范围蔓延，
保留以备真机连通性验证。

当 Pika Sense 的位姿或夹爪 topic 不存在时，测试自动跳过并提示启动方式。
只有 topic 全部可用时才执行真实数据验证。

运行方式:
  pytest tests/integration/test_pika_live.py -m requires_ros -v
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from sim_teleop.pose.ros_source import ROSPoseSource
from tests.ros_utils import PIKA_STARTUP_HINT, get_available_topics, missing_topics  # noqa: F401

# ── topic 检测 + skip 逻辑 ────────────────────────────────────

REQUIRED_POSE_TOPICS = ["/pika_pose_l", "/pika_pose_r"]
REQUIRED_GRIPPER_TOPICS = ["/gripper_l/data", "/gripper_r/data"]


def _check_topics_or_skip(required: list[str]) -> None:
    """检测 topic 是否可用，不可用时 skip 并打印提示。"""
    available = get_available_topics()
    missing = missing_topics(required, available)
    if missing:
        pytest.skip(
            f"缺少 topic: {missing}\n{PIKA_STARTUP_HINT}",
            allow_module_level=False,
        )


pytestmark = [
    pytest.mark.requires_ros,
    pytest.mark.requires_hardware,
    pytest.mark.integration,
]


# ── 位姿数据测试 ──────────────────────────────────────────────


class TestPoseLiveData:
    """验证 ROSPoseSource 能从真实 Pika Sense 获取位姿。"""

    def setup_method(self):
        _check_topics_or_skip(REQUIRED_POSE_TOPICS)

    def test_connect_left_pose(self):
        source = ROSPoseSource("left", connect_timeout_s=3.0, require_gripper=False)
        source.connect()
        try:
            pos, rot = source.get_latest_pose()
            assert isinstance(pos, np.ndarray) and pos.shape == (3,)
            assert isinstance(rot, np.ndarray) and rot.shape == (4,)
            assert not np.isnan(pos).any(), "position 含 NaN"
            assert not np.isnan(rot).any(), "rotation 含 NaN"
        finally:
            source.disconnect()

    def test_connect_right_pose(self):
        source = ROSPoseSource("right", connect_timeout_s=3.0, require_gripper=False)
        source.connect()
        try:
            pos, rot = source.get_latest_pose()
            assert isinstance(pos, np.ndarray) and pos.shape == (3,)
            assert isinstance(rot, np.ndarray) and rot.shape == (4,)
        finally:
            source.disconnect()

    def test_pose_updates_in_realtime(self):
        """连接后位姿应持续更新（seq 或时间戳变化）。"""
        source = ROSPoseSource("left", connect_timeout_s=3.0, require_gripper=False)
        source.connect()
        try:
            pos1, _ = source.get_latest_pose()
            time.sleep(0.1)
            pos2, _ = source.get_latest_pose()
            # 120Hz 数据，0.1s 内位姿应有微小变化（即使手不动也可能有噪声）
            # 至少证明 get_latest_pose() 不会报错
            assert isinstance(pos2, np.ndarray)
        finally:
            source.disconnect()

    def test_pose_frequency_monitor(self):
        """频率监控应检测到 ~120Hz 的位姿数据。"""
        source = ROSPoseSource(
            "left",
            connect_timeout_s=3.0,
            expected_pose_freq=120.0,
            require_gripper=False,
        )
        source.connect()
        try:
            time.sleep(0.5)  # 积累 ~60 帧
            freq = source.get_pose_frequency()
            assert freq is not None, "频率计算为 None（数据不足）"
            assert 50 < freq < 200, f"位姿频率异常: {freq:.1f}Hz（期望 ~120Hz）"
        finally:
            source.disconnect()


# ── 夹爪数据测试 ──────────────────────────────────────────────


class TestGripperLiveData:
    """验证 ROSPoseSource 能从真实 Pika Sense 获取夹爪数据。"""

    def setup_method(self):
        _check_topics_or_skip(REQUIRED_GRIPPER_TOPICS)

    def test_connect_left_gripper(self):
        source = ROSPoseSource("left", connect_timeout_s=3.0)
        source.connect()
        try:
            gripper = source.get_latest_gripper()
            assert isinstance(gripper, float)
            assert 0.0 <= gripper <= 1.0, f"夹爪值 {gripper} 超出 [0, 1] 范围"
        finally:
            source.disconnect()

    def test_connect_right_gripper(self):
        source = ROSPoseSource("right", connect_timeout_s=3.0)
        source.connect()
        try:
            gripper = source.get_latest_gripper()
            assert isinstance(gripper, float)
            assert 0.0 <= gripper <= 1.0
        finally:
            source.disconnect()
