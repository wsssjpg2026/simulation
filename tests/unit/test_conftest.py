"""conftest.py fixture 测试。

验证 mock_pose_source fixture 返回一个已连接的 MockPoseSource，
带有预录轨迹，可以被多个测试安全使用。
"""

import numpy as np

from sim_teleop.pose.base import PoseSource


def test_fixture_returns_posesource(mock_pose_source):
    """fixture 返回一个 PoseSource 实例。"""
    assert isinstance(mock_pose_source, PoseSource)


def test_fixture_is_connected(mock_pose_source):
    """fixture 返回的 source 已经 connect 过，可以直接读。"""
    pos, rot = mock_pose_source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.0, 0.0, 0.2])


def test_fixture_has_multi_frame_trajectory(mock_pose_source):
    """fixture 的轨迹有多帧，advance 后可以读到不同的值。"""
    pos0, _ = mock_pose_source.get_latest_pose()
    mock_pose_source.advance()
    pos1, _ = mock_pose_source.get_latest_pose()
    assert not np.allclose(pos0, pos1)
