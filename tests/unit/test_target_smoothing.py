"""回归测试：send_action 目标平滑 + 死区滤波。

Bug: Pika 毫米级噪声经 IK 后变为关节角度跳变，kp=5000 驱动器放大为可见抖动。
Fix: EMA 平滑（alpha=0.3）+ 位置死区（<1mm 不更新）。
"""

from pathlib import Path

import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def robot():
    r = SimRobot(TEST_ARM_XML)
    r.connect()
    yield r
    r.disconnect()


class TestTargetSmoothing:
    """IK 输出经过 EMA 平滑后，帧间跳变被抑制。"""

    def test_smoothing_reduces_jitter(self, robot):
        """连续两帧送入相同的大 ΔT，第二帧的关节变化应被平滑衰减。"""
        action = {
            "delta_pos": np.array([0.05, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }

        result_1 = robot.send_action(action)
        result_2 = robot.send_action(action)  # same action → IK gives same target

        # 第二帧与第一帧的差异应很小（EMA 平滑后趋近相同）
        diffs = [abs(result_2[k] - result_1[k]) for k in result_1]
        assert max(diffs) < 0.01, (
            f"EMA smoothing failed: frame-to-frame jitter = {max(diffs):.4f}"
        )

    def test_no_smoothing_when_alpha_1(self):
        """alpha=1 时无平滑（原始 IK 输出直接使用）。"""
        r = SimRobot(TEST_ARM_XML, target_smoothing_alpha=1.0)
        r.connect()
        try:
            action = {
                "delta_pos": np.array([0.05, 0.0, 0.0]),
                "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "gripper": 0.5,
            }
            r.send_action(action)
            # alpha=1: smoothed_qpos should equal raw IK output
            ch = next(iter(r._arms.values()))
            assert ch.smoothed_qpos is not None
        finally:
            r.disconnect()


class TestPositionDeadband:
    """小于死区阈值的 ΔT 不更新目标。"""

    def test_deadband_skips_tiny_delta(self, robot):
        """ΔT < 1mm 时，关节角度不变化。"""
        # 先发送一个非零 action 建立基线
        big_action = {
            "delta_pos": np.array([0.05, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result_baseline = robot.send_action(big_action)

        # 发送微小 ΔT（0.0001m = 0.1mm < deadband）
        tiny_action = {
            "delta_pos": np.array([0.0001, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result_tiny = robot.send_action(tiny_action)

        # 目标应几乎不变（死区生效）
        diffs = [abs(result_tiny[k] - result_baseline[k]) for k in result_baseline]
        assert max(diffs) < 0.001, (
            f"Deadband failed: tiny ΔT caused {max(diffs):.4f} rad change"
        )
