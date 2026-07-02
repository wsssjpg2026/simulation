"""ROSPoseSource 频率监控单元测试（Issue 008）。

不需要 ROS 环境——直接测试时间戳记录和频率计算逻辑。
"""

from __future__ import annotations

import time

import pytest

from sim_teleop.pose.base import HealthStatus
from sim_teleop.pose.ros_source import ROSPoseSource


@pytest.fixture
def source():
    """未连接的 ROSPoseSource（无需 ROS 环境）。"""
    return ROSPoseSource(
        "left",
        expected_pose_freq=30.0,
        expected_gripper_freq=30.0,
        freq_tolerance=0.3,
    )


class TestFrequencyCalculation:
    def test_no_data_returns_none(self, source):
        assert source.get_pose_frequency() is None

    def test_single_timestamp_returns_none(self, source):
        source._record_pose_timestamp(1.0)
        assert source.get_pose_frequency() is None

    def test_correct_frequency_computed(self, source):
        """10 帧 / 0.3s = 33.3 Hz。"""
        for i in range(10):
            source._record_pose_timestamp(1.0 + i * 0.0333)
        freq = source.get_pose_frequency()
        assert freq is not None
        assert freq == pytest.approx(30.0, abs=2.0)

    def test_gripper_frequency_independent(self, source):
        for i in range(5):
            source._record_pose_timestamp(1.0 + i * 0.1)
        for i in range(10):
            source._record_gripper_timestamp(1.0 + i * 0.05)
        assert source.get_pose_frequency() == pytest.approx(10.0, abs=1.0)
        assert source.get_gripper_frequency() == pytest.approx(20.0, abs=1.0)

    def test_timestamp_buffer_has_max_length(self, source):
        for i in range(200):
            source._record_pose_timestamp(float(i))
        assert len(source._pose_timestamps) <= 100


class TestCheckHealth:
    def test_no_warning_when_frequency_normal(self, source, caplog):
        """30Hz 期望，实际 29Hz，容差 30% → 正常。"""
        now = time.monotonic()
        for i in range(30):
            source._record_pose_timestamp(now - (29 - i) / 29.0)
        with caplog.at_level("WARNING"):
            source.check_health()
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 0

    def test_warning_when_frequency_too_low(self, source, caplog):
        """30Hz 期望，实际 10Hz，偏差超过 30% → WARNING。"""
        now = time.monotonic()
        for i in range(10):
            source._record_pose_timestamp(now - (9 - i) * 0.1)
        with caplog.at_level("WARNING"):
            source.check_health()
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        freq_warnings = [w for w in warnings if "freq abnormal" in w.message]
        assert len(freq_warnings) > 0

    def test_warning_when_data_stale(self, source, caplog):
        """最后一条数据已过期。"""
        source._record_pose_timestamp(time.monotonic() - 5.0)
        with caplog.at_level("WARNING"):
            source.check_health()
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        stale_warnings = [w for w in warnings if "data stale" in w.message]
        assert len(stale_warnings) > 0

    def test_no_stale_warning_with_recent_data(self, source, caplog):
        source._record_pose_timestamp(time.monotonic())
        with caplog.at_level("WARNING"):
            source.check_health()
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        stale_warnings = [w for w in warnings if "data stale" in w.message]
        assert len(stale_warnings) == 0

    def test_returns_health_status(self, source):
        for i in range(10):
            source._record_pose_timestamp(1.0 + i * 0.033)
        result = source.check_health()
        assert isinstance(result, HealthStatus)
        assert result.pose_freq is not None
        assert result.gripper_freq is None  # 无 gripper 数据


class TestNoExpectedFreq:
    def test_no_warning_without_expected_freq(self, caplog):
        """未配置 expected_freq 时不检查频率偏差。"""
        source = ROSPoseSource("left")
        for i in range(5):
            source._record_pose_timestamp(1.0 + i * 1.0)
        with caplog.at_level("WARNING"):
            source.check_health()
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        freq_warnings = [w for w in warnings if "freq abnormal" in w.message]
        assert len(freq_warnings) == 0


class TestCustomBufferSize:
    def test_custom_buffer_size_limits_timestamps(self):
        """自定义 freq_buffer_size 应限制时间戳缓冲区大小。"""
        source = ROSPoseSource("left", freq_buffer_size=5)
        for i in range(20):
            source._record_pose_timestamp(float(i))
        assert len(source._pose_timestamps) == 5

    def test_default_buffer_size_is_100(self):
        source = ROSPoseSource("left")
        assert source._pose_timestamps.maxlen == 100
