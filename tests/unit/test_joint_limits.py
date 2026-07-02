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


class TestFormatWarning:
    """format_warning(tag) 统一 sim 线程与 IK 预检的 WARNING 文本（消除重复）。"""

    def test_format_with_sim_tag(self):
        v = JointLimitViolation("joint1", 4.0, 3.14, "upper")
        assert v.format_warning("sim") == (
            "Joint limit [sim]: joint1 value=4.0000 upper limit=3.1400"
        )

    def test_format_with_ik_tag(self):
        v = JointLimitViolation("joint2", -2.0, -1.57, "lower")
        assert v.format_warning("IK") == (
            "Joint limit [IK]: joint2 value=-2.0000 lower limit=-1.5700"
        )

    def test_format_preserves_joint_limit_prefix(self):
        """统一格式须保留 'Joint limit' 前缀（集成测试依赖此断言）。"""
        v = JointLimitViolation("j", 1.0, 0.5, "upper")
        assert "Joint limit" in v.format_warning("sim")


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


class TestCheckFull:
    """check_full 封装 qpos_adr 索引，消除调用方 Feature Envy。"""

    def test_check_full_extracts_monitored_joints(self, model):
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        full_qpos = np.zeros(model.nq)
        full_qpos[0] = 4.0  # joint1 超限（range [-3.14, 3.14]）
        violations = monitor.check_full(full_qpos)
        assert len(violations) == 1
        assert violations[0].joint_name == "joint1"
        assert violations[0].kind == "upper"

    def test_check_full_equivalent_to_check_with_extracted(self, model):
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        full_qpos = np.array([1.0, 0.5, -0.5, 1.0, -1.0, 0.3])
        via_full = monitor.check_full(full_qpos)
        via_check = monitor.check(full_qpos[monitor.qpos_adr])
        assert via_full == via_check

    def test_check_full_no_violation_at_home(self, model):
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        assert monitor.check_full(model.qpos0) == []


UNLIMITED_ARM_XML = """
<mujoco model="unlimited_arm">
  <option timestep="0.002"/>
  <compiler angle="radian"/>
  <worldbody>
    <body name="b1">
      <joint name="limited_j" type="hinge" range="-1.0 1.0"/>
      <geom type="sphere" size="0.01"/>
      <body name="b2" pos="0 0 0.1">
        <joint name="unlimited_j" type="hinge"/>
        <geom type="sphere" size="0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class TestUnlimitedJoints:
    """未声明 limited 的关节（MJCF 无 range）不应被误判超限。"""

    @pytest.fixture
    def unlimited_model(self):
        return mujoco.MjModel.from_xml_string(UNLIMITED_ARM_XML)

    def test_unlimited_joint_not_flagged_on_nonzero(self, unlimited_model):
        m = JointLimitMonitor(unlimited_model, ["unlimited_j"])
        assert m.check(np.array([5.0])) == []

    def test_unlimited_joint_excluded_from_limits(self, unlimited_model):
        m = JointLimitMonitor(unlimited_model, ["unlimited_j"])
        assert "unlimited_j" not in m.limits

    def test_limited_joint_still_enforced_alongside_unlimited(
        self, unlimited_model
    ):
        m = JointLimitMonitor(unlimited_model, ["limited_j", "unlimited_j"])
        # unlimited_j=5.0 不报，limited_j=2.0 超限(>1.0)应报
        violations = m.check(np.array([2.0, 5.0]))
        assert len(violations) == 1
        assert violations[0].joint_name == "limited_j"

    def test_custom_limit_overrides_unlimited_joint(self, unlimited_model):
        """用户显式提供 custom limit 时，即使关节本身 unlimited 也应生效。"""
        m = JointLimitMonitor(
            unlimited_model,
            ["unlimited_j"],
            custom_limits={"unlimited_j": (-2.0, 2.0)},
        )
        assert m.limits["unlimited_j"] == (-2.0, 2.0)
        violations = m.check(np.array([3.0]))
        assert len(violations) == 1
        assert violations[0].kind == "upper"
