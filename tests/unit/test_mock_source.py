"""MockPoseSource 行为测试。

验证：advance() 推进帧，get_latest_pose/gripper 读取当前帧（无副作用），
两者始终返回同一帧的数据，到末尾后停在最后一帧。
"""

import numpy as np
import pytest

from sim_teleop.pose.base import PoseSource
from sim_teleop.pose.mock_source import MockPoseSource


def _make_trajectory(n_frames):
    """生成一个简单的预录轨迹列表。"""
    traj = []
    for i in range(n_frames):
        pose = (np.array([float(i), 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
        gripper = float(i) / n_frames
        traj.append((pose, gripper))
    return traj


def test_is_posesource():
    """MockPoseSource 是 PoseSource 的子类。"""
    assert issubclass(MockPoseSource, PoseSource)


def test_can_instantiate():
    """MockPoseSource 可以被实例化（所有抽象方法已实现）。"""
    source = MockPoseSource(_make_trajectory(3))
    assert isinstance(source, PoseSource)


def test_returns_first_frame_after_connect():
    """connect 后首次读取返回第一帧（无需 advance）。"""
    traj = _make_trajectory(3)
    source = MockPoseSource(traj)
    source.connect()

    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(rot, [1.0, 0.0, 0.0, 0.0])
    assert source.get_latest_gripper() == pytest.approx(0.0 / 3)


def test_advance_moves_to_next_frame():
    """advance() 推进到下一帧，get_latest_pose 读取当前帧。"""
    traj = _make_trajectory(5)
    source = MockPoseSource(traj)
    source.connect()

    pos0, _ = source.get_latest_pose()
    assert pos0[0] == pytest.approx(0.0)

    source.advance()
    pos1, _ = source.get_latest_pose()
    assert pos1[0] == pytest.approx(1.0)

    source.advance()
    pos2, _ = source.get_latest_pose()
    assert pos2[0] == pytest.approx(2.0)


def test_pose_and_gripper_read_same_frame():
    """get_latest_pose 和 get_latest_gripper 返回同一帧的数据（无副作用）。"""
    traj = _make_trajectory(4)
    source = MockPoseSource(traj)
    source.connect()

    source.advance()  # frame 1

    pos, _ = source.get_latest_pose()
    gripper = source.get_latest_gripper()

    assert pos[0] == pytest.approx(1.0)
    assert gripper == pytest.approx(1.0 / 4)


def test_get_latest_does_not_advance():
    """连续调用 get_latest_pose 不推进帧——返回相同结果。"""
    source = MockPoseSource(_make_trajectory(5))
    source.connect()

    pos_a, _ = source.get_latest_pose()
    pos_b, _ = source.get_latest_pose()

    np.testing.assert_allclose(pos_a, pos_b)


def test_advance_stops_at_last_frame():
    """advance() 超过轨迹末尾后停在最后一帧。"""
    traj = _make_trajectory(3)
    source = MockPoseSource(traj)
    source.connect()

    source.advance()
    source.advance()
    source.advance()  # would be frame 3, but clamped at 2
    source.advance()

    pos, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos, [2.0, 0.0, 0.0])


def test_disconnect_resets_to_beginning():
    """disconnect 后重新 connect，从头开始回放。"""
    source = MockPoseSource(_make_trajectory(5))
    source.connect()
    source.advance()
    source.advance()
    source.disconnect()

    source.connect()
    pos, _ = source.get_latest_pose()
    assert pos[0] == pytest.approx(0.0)
