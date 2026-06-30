"""SimRobot 相机观测集成测试（Issue 004）。

验证 SimRobot 通过场景配置加载相机后的端到端行为：
observation_features 包含相机 shape、get_observation 返回图像。
使用真实 SimThread + EGL 渲染，属集成级测试。
"""

import time
from pathlib import Path

import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def scene_config_with_cameras():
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


@pytest.mark.integration
class TestCameraObservation:
    """SimRobot 相机观测功能（Issue 004）。"""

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
        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        time.sleep(0.2)
        obs = robot.get_observation()
        assert "wrist_cam" in obs
        assert "external" in obs
        robot.disconnect()

    def test_get_observation_images_have_correct_shape(self, scene_config_with_cameras):
        robot = SimRobot(scene_config=scene_config_with_cameras)
        robot.connect()
        time.sleep(0.2)
        obs = robot.get_observation()
        assert obs["wrist_cam"].shape == (48, 64, 3)
        assert obs["external"].shape == (48, 64, 3)
        robot.disconnect()
