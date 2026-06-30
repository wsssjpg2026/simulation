"""PikaSenseTeleoperator 单元测试。

验证增量控制逻辑：get_action() 返回 ΔT（ADR-0002），不依赖具体机械臂。
"""

import numpy as np
import pytest

from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator


def _make_trajectory(poses, grippers=None):
    """构造 MockPoseSource 轨迹。

    poses: [(pos, quat), ...]
    """
    if grippers is None:
        grippers = [0.5] * len(poses)
    result = []
    for (p, q), g in zip(poses, grippers):
        result.append(((np.array(p, dtype=float), np.array(q, dtype=float)), g))
    return result


@pytest.fixture
def teleop():
    """创建一个已连接的 PikaSenseTeleoperator。"""
    traj = _make_trajectory([
        ([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
        ([0.1, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
        ([0.2, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
    ])
    source = MockPoseSource(traj)
    teleop = PikaSenseTeleoperator(source)
    teleop.connect()
    return teleop


class TestConnection:
    def test_connect_sets_connected(self, teleop):
        assert teleop.is_connected

    def test_disconnect_clears_connected(self, teleop):
        teleop.disconnect()
        assert not teleop.is_connected

    def test_is_calibrated_always_true(self, teleop):
        assert teleop.is_calibrated


class TestActionFeatures:
    def test_action_features_has_keys(self, teleop):
        features = teleop.action_features
        assert "delta_pos" in features
        assert "delta_quat" in features
        assert "gripper" in features

    def test_delta_pos_shape_is_3(self, teleop):
        assert teleop.action_features["delta_pos"] == (3,)

    def test_delta_quat_shape_is_4(self, teleop):
        assert teleop.action_features["delta_quat"] == (4,)


class TestGetAction:
    def test_first_action_is_identity(self, teleop):
        """第一次 get_action 时锁定 T_begin，ΔT 应≈I（pos=0, quat=[1,0,0,0]）。"""
        action = teleop.get_action()
        np.testing.assert_allclose(action["delta_pos"], [0.0, 0.0, 0.0], atol=1e-10)
        np.testing.assert_allclose(action["delta_quat"], [1.0, 0.0, 0.0, 0.0], atol=1e-10)

    def test_delta_increases_with_movement(self, teleop):
        """手移动后 ΔT 反映位移。"""
        teleop.get_action()  # 锁定 T_begin（frame 0）
        teleop._pose_source.advance()  # frame 1: pos=[0.1, 0, 0.2]

        action = teleop.get_action()
        np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)

    def test_delta_is_relative_to_begin_not_previous(self, teleop):
        """ΔT = inv(T_begin) * T_end，始终相对于 T_begin，非相对于上一帧。"""
        teleop.get_action()  # T_begin = frame 0
        teleop._pose_source.advance()
        teleop._pose_source.advance()  # frame 2: pos=[0.2, 0, 0.2]

        action = teleop.get_action()
        np.testing.assert_allclose(action["delta_pos"], [0.2, 0.0, 0.0], atol=1e-10)

    def test_reset_reference_relocks_begin(self, teleop):
        """reset_reference() 后 T_begin 重新锁定。"""
        teleop.get_action()  # T_begin = frame 0
        teleop._pose_source.advance()  # frame 1
        teleop.reset_reference()  # T_begin = frame 1

        teleop._pose_source.advance()  # frame 2: pos=[0.2, 0, 0.2]
        action = teleop.get_action()
        # ΔT = frame1→frame2 = [0.1, 0, 0]
        np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)

    def test_gripper_passes_through(self):
        """gripper 值直接从 PoseSource 传递。"""
        traj = _make_trajectory(
            [([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])],
            grippers=[0.8],
        )
        source = MockPoseSource(traj)
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()
        action = teleop.get_action()
        assert action["gripper"] == pytest.approx(0.8)

    def test_constant_offset_cancels_in_delta(self):
        """常量偏移在增量中消去（ADR-0002 数学保证）。"""
        traj = _make_trajectory([
            ([0.172, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
            ([0.172 + 0.05, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
        ])
        source = MockPoseSource(traj)
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()
        teleop.get_action()
        source.advance()
        action = teleop.get_action()
        np.testing.assert_allclose(action["delta_pos"], [0.05, 0.0, 0.0], atol=1e-10)


class TestStep:
    def test_step_advances_pose_source(self):
        """step() 委托给 pose_source.advance()，推进输入帧。"""
        traj = _make_trajectory([
            ([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
            ([0.1, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
            ([0.2, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]),
        ])
        source = MockPoseSource(traj)
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()

        teleop.get_action()  # T_begin = frame 0
        teleop.step()        # advance to frame 1
        action = teleop.get_action()
        np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)

    def test_step_idempotent_without_advance(self):
        """没有 advance() 方法的 PoseSource 不会报错。"""

        class NoAdvanceSource(MockPoseSource):
            def advance(self):
                pass

        traj = _make_trajectory([([0.0, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])])
        source = NoAdvanceSource(traj)
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()
        teleop.step()
        teleop.get_action()  # should not raise
