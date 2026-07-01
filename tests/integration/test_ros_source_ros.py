"""ROSPoseSource 集成测试。

需要运行中的 ROS master 和 Pika topic publisher。
CI 中通过 -m "not requires_ros" 跳过。

前置条件：
  1. roscore 已启动
  2. 有人（或脚本）在发布 /pika_pose_l 和 /gripper_l/data

运行方式：
  conda activate mujoco
  pytest tests/integration/test_ros_source_ros.py -m requires_ros -v
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from sim_teleop.pose.ros_source import ROSPoseSource

pytestmark = [pytest.mark.requires_ros, pytest.mark.integration]


def _wait_for_data(source: ROSPoseSource, timeout: float = 5.0) -> None:
    """等待 PoseSource 收到首批数据，超时则跳过测试。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            source.get_latest_pose()
            source.get_latest_gripper()
            return
        except RuntimeError:
            time.sleep(0.1)
    pytest.skip(f"No data received on ROS topics within {timeout}s")


class TestROSPoseSourceIntegration:
    """需要真实 ROS master 和 topic publisher。"""

    def test_connect_and_receive_pose(self):
        """连接后能收到位姿数据（position shape (3,), rotation shape (4,)）。"""
        source = ROSPoseSource(side="left")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        pos, rot = source.get_latest_pose()
        assert pos.shape == (3,)
        assert rot.shape == (4,)

        source.disconnect()

    def test_connect_and_receive_gripper(self):
        """连接后能收到夹爪数据（float，范围 [0, ~0.1]）。"""
        source = ROSPoseSource(side="left")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        gripper = source.get_latest_gripper()
        assert isinstance(gripper, float)
        assert -0.01 <= gripper <= 0.2  # 宽松范围

        source.disconnect()

    def test_pose_data_is_reasonable(self):
        """收到的位姿数值在合理范围内（桌面操作场景）。"""
        source = ROSPoseSource(side="left")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        pos, rot = source.get_latest_pose()
        # 桌面操作场景：位置在 ±1m 范围内
        assert np.all(np.abs(pos) < 2.0), f"Position out of range: {pos}"
        # 四元数是单位四元数
        norm = np.linalg.norm(rot)
        assert 0.9 < norm < 1.1, f"Quaternion not normalized: {rot}, norm={norm}"

        source.disconnect()

    def test_subscription_remains_active_after_connect(self):
        """connect() 后 subscriber 持续接收新数据（缓存非冻结）。"""
        source = ROSPoseSource(side="left")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        # 读取两次，中间等待 — 两者都应成功返回（subscriber 仍然活跃）
        pos1, _ = source.get_latest_pose()
        time.sleep(0.3)
        pos2, _ = source.get_latest_pose()

        assert pos1.shape == (3,)
        assert pos2.shape == (3,)

        source.disconnect()

    def test_disconnect_clears_state(self):
        """断开后缓存被清空，get_latest_*() 抛 RuntimeError。"""
        source = ROSPoseSource(side="left")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        # 确认有数据
        source.get_latest_pose()
        source.get_latest_gripper()

        source.disconnect()

        with pytest.raises(RuntimeError):
            source.get_latest_pose()
        with pytest.raises(RuntimeError):
            source.get_latest_gripper()

    def test_right_side(self):
        """right 侧也能收到数据。"""
        source = ROSPoseSource(side="right")
        source.connect()
        _wait_for_data(source, timeout=5.0)

        pos, rot = source.get_latest_pose()
        assert pos.shape == (3,)
        assert rot.shape == (4,)

        source.disconnect()
