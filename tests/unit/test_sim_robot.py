"""SimRobot 单元测试。

验证 LeRobot Robot 接口实现、send_action 返回关节角度（ADR-0001）、
Result 计算 + IK 管线（ADR-0002）。
"""

from pathlib import Path

import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def robot():
    """创建并连接的 SimRobot。"""
    robot = SimRobot(TEST_ARM_XML)
    robot.connect()
    yield robot
    robot.disconnect()


class TestInterface:
    def test_is_connected_after_connect(self, robot):
        assert robot.is_connected

    def test_not_connected_after_disconnect(self):
        robot = SimRobot(TEST_ARM_XML)
        robot.connect()
        robot.disconnect()
        assert not robot.is_connected

    def test_is_calibrated_always_true(self, robot):
        assert robot.is_calibrated

    def test_observation_features_has_joint_keys(self, robot):
        features = robot.observation_features
        assert "joint1.pos" in features
        assert "joint6.pos" in features

    def test_action_features_has_joint_keys(self, robot):
        features = robot.action_features
        assert "joint1.pos" in features
        assert "joint6.pos" in features

    def test_features_are_float(self, robot):
        assert robot.observation_features["joint1.pos"] is float
        assert robot.action_features["joint1.pos"] is float


class TestObservation:
    def test_returns_dict_with_6_joints(self, robot):
        obs = robot.get_observation()
        assert len(obs) == 6
        for v in obs.values():
            assert isinstance(v, float)

    def test_observation_at_start_near_zero(self, robot):
        obs = robot.get_observation()
        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            assert abs(obs[f"{name}.pos"]) < 0.1, f"{name} not near zero: {obs[f'{name}.pos']}"


class TestSendAction:
    def test_returns_joint_angles(self, robot):
        """send_action 返回关节角度字典（ADR-0001）。"""
        action = {
            "delta_pos": np.array([0.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)
        assert len(result) == 6
        for key in result:
            assert key.endswith(".pos")
            assert isinstance(result[key], float)

    def test_identity_delta_returns_near_current(self, robot):
        """ΔT ≈ I 时，返回的关节角度接近当前状态。"""
        obs = robot.get_observation()

        action = {
            "delta_pos": np.array([0.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)

        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            key = f"{name}.pos"
            assert abs(result[key] - obs[key]) < 0.05, (
                f"{name}: result={result[key]} obs={obs[key]}"
            )

    def test_nonzero_delta_changes_joints(self, robot):
        """非零 ΔT 应导致关节角度变化。"""
        obs_before = robot.get_observation()

        action = {
            "delta_pos": np.array([0.05, 0.0, -0.02]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)

        # 至少有一个关节角度应明显改变
        changed = False
        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            key = f"{name}.pos"
            if abs(result[key] - obs_before[key]) > 0.01:
                changed = True
        assert changed, "关节角度未因非零 ΔT 而变化"


class TestSceneConfigLoad:
    """SimRobot 从场景配置加载（Issue 003）。"""

    @pytest.fixture
    def scene_config(self):
        return {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {
                    "single": {
                        "ee_body": "hand",
                        "joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                    },
                },
            },
            "scene": {},
        }

    def test_connect_with_scene_config(self, scene_config):
        robot = SimRobot(scene_config=scene_config)
        robot.connect()
        assert robot.is_connected
        obs = robot.get_observation()
        assert len(obs) == 6
        robot.disconnect()

    def test_observation_keys_reflect_scene_config(self, scene_config):
        robot = SimRobot(scene_config=scene_config)
        robot.connect()
        obs = robot.get_observation()
        assert "joint1.pos" in obs
        assert "joint6.pos" in obs
        robot.disconnect()

    def test_auto_detects_joints_from_model(self):
        """不指定 joints 时，从场景元数据自动提取。"""
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {"single": {"ee_body": "hand"}},
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        obs = robot.get_observation()
        assert len(obs) == 6
        robot.disconnect()

    def test_mjcf_path_or_scene_config_required(self):
        with pytest.raises(ValueError, match="必须提供"):
            SimRobot()

    def test_dual_arm_scene_config_loads(self):
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "dual",
                "dual_arm_layout": {
                    "left": {"pos": [-0.3, 0.3, 0.0]},
                    "right": {"pos": [-0.3, -0.3, 0.0]},
                },
                "arms": {
                    "left": {"ee_body": "hand"},
                    "right": {"ee_body": "hand"},
                },
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        obs = robot.get_observation()
        assert "joint1_l.pos" in obs
        robot.disconnect()


class TestCameraObservation:
    """SimRobot 相机观测功能（Issue 004）。"""

    @pytest.fixture
    def scene_config_with_cameras(self):
        return {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {
                    "single": {
                        "ee_body": "hand",
                        "joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                    },
                },
            },
            "cameras": {
                "wrist_cam": {
                    "mount_type": "wrist",
                    "mount_body": "hand",
                    "width": 64,
                    "height": 48,
                    "fps": 30,
                },
                "external": {
                    "mount_type": "fixed",
                    "pos": [0.5, 0.0, 1.0],
                    "width": 64,
                    "height": 48,
                    "fps": 30,
                },
            },
            "scene": {},
        }

    def test_observation_features_includes_camera_shapes(self, scene_config_with_cameras):
        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        features = robot.observation_features
        assert features["wrist_cam"] == (48, 64, 3)
        assert features["external"] == (48, 64, 3)
        robot.disconnect()

    def test_observation_features_still_has_joints(self, scene_config_with_cameras):
        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        features = robot.observation_features
        assert features["joint1.pos"] is float
        assert features["joint6.pos"] is float
        robot.disconnect()

    def test_get_observation_returns_camera_names(self, scene_config_with_cameras):
        import time

        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        time.sleep(0.2)  # 等待首次渲染
        obs = robot.get_observation()
        assert "wrist_cam" in obs
        assert "external" in obs
        robot.disconnect()

    def test_get_observation_images_have_correct_shape(self, scene_config_with_cameras):
        import time

        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        time.sleep(0.2)
        obs = robot.get_observation()
        assert obs["wrist_cam"].shape == (48, 64, 3)
        assert obs["external"].shape == (48, 64, 3)
        robot.disconnect()

