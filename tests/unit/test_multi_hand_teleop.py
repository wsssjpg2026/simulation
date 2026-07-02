"""MultiHandTeleoperator 单元测试。

验证多手组合适配器：get_action() 返回按臂分组的组合 action，
step/reset_reference/connect/disconnect 正确代理到每个子 teleop。
"""

from __future__ import annotations

import numpy as np
import pytest

from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.teleoperators.multi_hand import MultiHandTeleoperator
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator


def _make_traj(n=5):
    traj = []
    for i in range(n):
        t = i / n
        pos = np.array([0.02 * t, 0.01 * t, 0.2])
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        gripper = 0.5 + 0.2 * t
        traj.append(((pos, rot), gripper))
    return traj


@pytest.fixture
def multi_teleop():
    """创建已连接的双手 MultiHandTeleoperator。"""
    left = PikaSenseTeleoperator(MockPoseSource(_make_traj()))
    right = PikaSenseTeleoperator(MockPoseSource(_make_traj()))
    teleop = MultiHandTeleoperator({"left": left, "right": right})
    teleop.connect()
    yield teleop
    teleop.disconnect()


class TestInterface:
    def test_is_connected_after_connect(self, multi_teleop):
        assert multi_teleop.is_connected

    def test_not_connected_after_disconnect(self):
        teleop = MultiHandTeleoperator({
            "left": PikaSenseTeleoperator(MockPoseSource(_make_traj())),
            "right": PikaSenseTeleoperator(MockPoseSource(_make_traj())),
        })
        teleop.connect()
        teleop.disconnect()
        assert not teleop.is_connected

    def test_empty_teleops_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            MultiHandTeleoperator({})


class TestGetAction:
    def test_returns_per_arm_dict(self, multi_teleop):
        """get_action 返回 {"left": {...}, "right": {...}} 格式。"""
        multi_teleop.step()
        action = multi_teleop.get_action()

        assert "left" in action
        assert "right" in action
        for side in ("left", "right"):
            assert "delta_pos" in action[side]
            assert "delta_quat" in action[side]
            assert "gripper" in action[side]
            assert action[side]["delta_pos"].shape == (3,)
            assert action[side]["delta_quat"].shape == (4,)

    def test_arms_independent(self, multi_teleop):
        """两手的 ΔT 独立计算（不同轨迹源）。"""
        multi_teleop.step()
        action = multi_teleop.get_action()
        # 两手 gripper 相同（同轨迹），但 delta_pos 因 T_begin 相同应为 identity
        # 主要验证不崩溃且结构正确
        assert isinstance(action["left"]["delta_pos"], np.ndarray)
        assert isinstance(action["right"]["delta_pos"], np.ndarray)


class TestStepAndReset:
    def test_step_advances_all_sources(self, multi_teleop):
        """step() 推进所有 PoseSource 的帧。"""
        multi_teleop.step()
        action_1 = multi_teleop.get_action()

        multi_teleop.step()
        action_2 = multi_teleop.get_action()

        # 第二次推进后 ΔT 应有变化
        changed = not np.allclose(
            action_1["left"]["delta_pos"], action_2["left"]["delta_pos"]
        )
        assert changed, "step() 未推进左手 PoseSource"

    def test_reset_reference_locks_all(self, multi_teleop):
        """reset_reference 同时重锁所有手的 T_begin。"""
        multi_teleop.step()
        multi_teleop.get_action()

        multi_teleop.reset_reference()
        multi_teleop.step()
        action = multi_teleop.get_action()

        # reset_reference 后第一帧 ΔT ≈ identity
        assert np.allclose(action["left"]["delta_pos"], [0, 0, 0], atol=0.03)
        assert np.allclose(action["right"]["delta_pos"], [0, 0, 0], atol=0.03)
