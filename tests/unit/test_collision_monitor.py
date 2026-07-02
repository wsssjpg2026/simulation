"""物体穿透检测单元测试（Issue 008）。"""

from __future__ import annotations

import mujoco
import pytest

from sim_teleop.safety.collision_monitor import CollisionMonitor, PenetrationViolation

# 两个 box 重叠 0.15m（half-size 各 0.1，间距 0.05）
PENETRATION_XML = """
<mujoco model="penetration_test">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="box_a" type="box" size="0.1 0.1 0.1" pos="0 0 0"/>
    <body name="body_b" pos="0.05 0 0">
      <freejoint/>
      <geom name="box_b" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

# 两个 box 远离，无接触
NO_CONTACT_XML = """
<mujoco model="no_contact">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="box_a" type="box" size="0.1 0.1 0.1" pos="0 0 0"/>
    <body name="body_b" pos="5 0 0">
      <freejoint/>
      <geom name="box_b" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def penetration_model_data():
    model = mujoco.MjModel.from_xml_string(PENETRATION_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture
def no_contact_model_data():
    model = mujoco.MjModel.from_xml_string(NO_CONTACT_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class TestDetectPenetration:
    def test_detects_overlapping_boxes(self, penetration_model_data):
        model, data = penetration_model_data
        assert data.ncon > 0, "MuJoCo should report contacts for overlapping geoms"

        monitor = CollisionMonitor(model, warning_threshold=0.001)
        violations = monitor.check(data)
        assert len(violations) > 0

    def test_violation_depth_exceeds_threshold(self, penetration_model_data):
        model, data = penetration_model_data
        monitor = CollisionMonitor(model, warning_threshold=0.001)
        violations = monitor.check(data)
        for v in violations:
            assert v.depth > 0.001

    def test_violation_has_geom_names(self, penetration_model_data):
        model, data = penetration_model_data
        monitor = CollisionMonitor(model, warning_threshold=0.001)
        violations = monitor.check(data)
        assert len(violations) > 0
        v = violations[0]
        assert isinstance(v.geom1_name, str)
        assert isinstance(v.geom2_name, str)
        assert len(v.geom1_name) > 0 or len(v.geom2_name) > 0


class TestThreshold:
    def test_high_threshold_filters_all(self, penetration_model_data):
        model, data = penetration_model_data
        monitor = CollisionMonitor(model, warning_threshold=100.0)
        assert len(monitor.check(data)) == 0

    def test_custom_threshold(self, penetration_model_data):
        model, data = penetration_model_data
        # 阈值 0.2m 大于实际穿透深度 ~0.15m，不应触发
        monitor = CollisionMonitor(model, warning_threshold=0.2)
        violations = monitor.check(data)
        assert len(violations) == 0, (
            f"threshold=0.2m should filter all violations, got {len(violations)}"
        )


class TestNoContacts:
    def test_no_contacts_returns_empty(self, no_contact_model_data):
        model, data = no_contact_model_data
        monitor = CollisionMonitor(model)
        violations = monitor.check(data)
        assert len(violations) == 0


class TestViolationDataclass:
    def test_fields(self):
        v = PenetrationViolation(
            geom1_name="box_a", geom2_name="box_b", depth=0.005
        )
        assert v.geom1_name == "box_a"
        assert v.geom2_name == "box_b"
        assert v.depth == 0.005


class TestNegativeThreshold:
    def test_negative_threshold_raises(self, penetration_model_data):
        model, _ = penetration_model_data
        with pytest.raises(ValueError, match="non-negative"):
            CollisionMonitor(model, warning_threshold=-0.001)

    def test_zero_threshold_is_valid(self, penetration_model_data):
        model, data = penetration_model_data
        monitor = CollisionMonitor(model, warning_threshold=0.0)
        # 0.0 is valid — any penetration (dist < 0) triggers
        violations = monitor.check(data)
        assert len(violations) > 0
