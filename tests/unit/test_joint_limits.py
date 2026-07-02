"""关节超限检测单元测试（Issue 008）。"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.safety.joint_limits import JointLimitMonitor, JointLimitViolation

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_path(TEST_ARM_XML)


@pytest.fixture
def monitor(model):
    return JointLimitMonitor(model, JOINT_NAMES)


class TestAutoReadLimits:
    def test_reads_all_joint_ranges(self, monitor):
        limits = monitor.limits
        assert set(limits.keys()) == set(JOINT_NAMES)

    def test_joint1_range_matches_mjcf(self, monitor):
        low, high = monitor.limits["joint1"]
        assert low == pytest.approx(-3.14, abs=0.01)
        assert high == pytest.approx(3.14, abs=0.01)

    def test_joint2_range_matches_mjcf(self, monitor):
        low, high = monitor.limits["joint2"]
        assert low == pytest.approx(-1.57, abs=0.01)
        assert high == pytest.approx(1.57, abs=0.01)


class TestCustomLimits:
    def test_custom_overrides_mjcf(self, model):
        m = JointLimitMonitor(
            model, JOINT_NAMES, custom_limits={"joint1": (-1.0, 1.0)}
        )
        assert m.limits["joint1"] == (-1.0, 1.0)

    def test_custom_only_overrides_specified(self, model):
        m = JointLimitMonitor(
            model, JOINT_NAMES, custom_limits={"joint1": (-1.0, 1.0)}
        )
        # joint2 still auto-read
        low, high = m.limits["joint2"]
        assert low == pytest.approx(-1.57, abs=0.01)

    def test_none_in_custom_falls_back_to_mjcf(self, model):
        m = JointLimitMonitor(
            model, JOINT_NAMES, custom_limits={"joint1": None}
        )
        low, high = m.limits["joint1"]
        assert low == pytest.approx(-3.14, abs=0.01)


class TestCheck:
    def test_no_violation_at_zero(self, monitor):
        violations = monitor.check(np.zeros(6))
        assert len(violations) == 0

    def test_no_violation_within_range(self, monitor):
        qpos = np.array([1.0, 0.5, -0.5, 1.0, -1.0, 0.3])
        assert len(monitor.check(qpos)) == 0

    def test_upper_violation(self, monitor):
        qpos = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        violations = monitor.check(qpos)
        assert len(violations) == 1
        v = violations[0]
        assert v.joint_name == "joint1"
        assert v.kind == "upper"
        assert v.value == pytest.approx(4.0)
        assert v.limit == pytest.approx(3.14, abs=0.01)

    def test_lower_violation(self, monitor):
        qpos = np.array([-4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        violations = monitor.check(qpos)
        assert len(violations) == 1
        v = violations[0]
        assert v.joint_name == "joint1"
        assert v.kind == "lower"
        assert v.value == pytest.approx(-4.0)

    def test_multiple_violations(self, monitor):
        qpos = np.array([4.0, 2.0, 0.0, 0.0, 0.0, 0.0])
        violations = monitor.check(qpos)
        assert len(violations) == 2
        names = {v.joint_name for v in violations}
        assert names == {"joint1", "joint2"}

    def test_boundary_not_violated(self, monitor):
        """值恰好等于边界不算超限。"""
        low, high = monitor.limits["joint1"]
        qpos = np.array([high, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert len(monitor.check(qpos)) == 0
        qpos = np.array([low, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert len(monitor.check(qpos)) == 0


class TestViolationDataclass:
    def test_fields(self):
        v = JointLimitViolation(
            joint_name="joint1", value=4.0, limit=3.14, kind="upper"
        )
        assert v.joint_name == "joint1"
        assert v.value == 4.0
        assert v.limit == 3.14
        assert v.kind == "upper"


class TestInvalidJointName:
    def test_raises_on_invalid_joint_name(self, model):
        with pytest.raises(ValueError, match="Joint 'nonexistent' not found"):
            JointLimitMonitor(model, ["nonexistent"])

    def test_raises_on_mixed_valid_invalid(self, model):
        with pytest.raises(ValueError, match="Joint 'bad_joint' not found"):
            JointLimitMonitor(model, ["joint1", "bad_joint"])


class TestLengthMismatch:
    def test_raises_on_shorter_qpos(self, monitor):
        with pytest.raises(ValueError, match="length"):
            monitor.check(np.array([0.0, 0.0]))

    def test_raises_on_longer_qpos(self, monitor):
        with pytest.raises(ValueError, match="length"):
            monitor.check(np.zeros(10))
