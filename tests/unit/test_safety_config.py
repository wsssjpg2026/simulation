"""SafetyConfig 解析单元测试（Issue 008）。"""

import pytest

from sim_teleop.safety.config import SafetyConfig


class TestDefaults:
    def test_none_returns_defaults(self):
        cfg = SafetyConfig.from_dict(None)
        assert cfg.joint_limits_enabled is True
        assert cfg.collision_enabled is True
        assert cfg.penetration_warning_threshold == 0.001
        assert cfg.safety_check_interval == 50
        assert cfg.ik_log_interval == 30
        assert cfg.joint_custom_limits == {}


class TestJointLimitsParsing:
    def test_enabled_flag(self):
        cfg = SafetyConfig.from_dict({
            "joint_limits": {"enabled": False}
        })
        assert cfg.joint_limits_enabled is False

    def test_dual_arm_null_limits(self):
        cfg = SafetyConfig.from_dict({
            "joint_limits": {
                "enabled": True,
                "left": {"joint_1_l": None, "joint_2_l": None},
                "right": {"joint_1_r": None, "joint_2_r": None},
            }
        })
        assert cfg.joint_custom_limits["joint_1_l"] is None
        assert cfg.joint_custom_limits["joint_2_r"] is None

    def test_dual_arm_custom_values(self):
        cfg = SafetyConfig.from_dict({
            "joint_limits": {
                "left": {"joint_1_l": [-1.0, 1.0]},
                "right": {"joint_1_r": [-2.0, 2.0]},
            }
        })
        assert cfg.joint_custom_limits["joint_1_l"] == (-1.0, 1.0)
        assert cfg.joint_custom_limits["joint_1_r"] == (-2.0, 2.0)

    def test_single_arm_direct_keys(self):
        cfg = SafetyConfig.from_dict({
            "joint_limits": {
                "joint1": [-3.14, 3.14],
                "joint2": None,
            }
        })
        assert cfg.joint_custom_limits["joint1"] == (-3.14, 3.14)
        assert cfg.joint_custom_limits["joint2"] is None


class TestCollisionParsing:
    def test_collision_config(self):
        cfg = SafetyConfig.from_dict({
            "collision_monitor": {
                "enabled": False,
                "penetration_warning_threshold": 0.005,
            }
        })
        assert cfg.collision_enabled is False
        assert cfg.penetration_warning_threshold == pytest.approx(0.005)

    def test_collision_defaults(self):
        cfg = SafetyConfig.from_dict({})
        assert cfg.collision_enabled is True
        assert cfg.penetration_warning_threshold == pytest.approx(0.001)


class TestIntervals:
    def test_custom_intervals(self):
        cfg = SafetyConfig.from_dict({
            "safety_check_interval": 100,
            "debug_log_interval": 200,
            "ik_log_interval": 10,
        })
        assert cfg.safety_check_interval == 100
        assert cfg.debug_log_interval == 200
        assert cfg.ik_log_interval == 10

    def test_default_intervals(self):
        cfg = SafetyConfig.from_dict({})
        assert cfg.safety_check_interval == 50
        assert cfg.debug_log_interval == 100
        assert cfg.ik_log_interval == 30


class TestFullYamlStructure:
    def test_jaka_config_structure(self):
        """完整 jaka_dual_table.yaml safety 段解析。"""
        safety_dict = {
            "joint_limits": {
                "enabled": True,
                "left": {
                    "joint_1_l": None,
                    "joint_2_l": None,
                    "joint_3_l": None,
                    "joint_4_l": None,
                    "joint_5_l": None,
                    "joint_6_l": None,
                },
                "right": {
                    "joint_1_r": None,
                    "joint_2_r": None,
                    "joint_3_r": None,
                    "joint_4_r": None,
                    "joint_5_r": None,
                    "joint_6_r": None,
                },
            },
            "collision_monitor": {
                "enabled": True,
                "penetration_warning_threshold": 0.001,
            },
        }
        cfg = SafetyConfig.from_dict(safety_dict)
        assert cfg.joint_limits_enabled is True
        assert cfg.collision_enabled is True
        assert cfg.penetration_warning_threshold == pytest.approx(0.001)
        assert len(cfg.joint_custom_limits) == 12
        assert cfg.joint_custom_limits["joint_1_l"] is None
        assert cfg.joint_custom_limits["joint_6_r"] is None
