"""JAKA ZU12 双臂 L1 验证集成测试（Issue 009）。

端到端验证 L1 标准：
- JAKA 双臂场景构建（12 关节、3 相机）
- MockPoseSource → MultiHandTeleoperator → SimRobot → sim_record → LeRobotDataset
- 数据集 action 为 12 维关节角度（6×2），observation.images 包含三路相机

JAKA MJCF 在 ``assets/jaka_zu12/``（gitignored，用户预生成）。
若资源不存在则跳过 JAKA 特定测试，退回到通用双臂测试（test_arm_6dof）。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim_teleop.factory import build_robot, build_teleop
from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.record.record_loop import build_features_dict, sim_record
from sim_teleop.robots.sim_robot import SimRobot
from sim_teleop.scene.builder import SceneBuilder
from sim_teleop.teleoperators.multi_hand import MultiHandTeleoperator
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")
JAKA_CONFIG = str(Path(__file__).parent.parent.parent / "configs" / "jaka_dual_table.yaml")
JAKA_ASSET = str(Path(__file__).parent.parent.parent / "assets" / "jaka_zu12" / "robot.xml")


def _mock_trajectory(n_frames=30):
    traj = []
    for i in range(n_frames):
        t = i / n_frames
        pos = np.array([0.03 * t, 0.02 * t, 0.2])
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        gripper = 0.5 + 0.3 * np.sin(t * 6.28)
        traj.append(((pos, rot), gripper))
    return traj


def _dual_arm_test_config():
    """通用双臂测试配置（使用 test_arm_6dof.xml，始终可用）。"""
    return {
        "robot": {
            "mjcf_path": TEST_ARM_XML,
            "mode": "dual",
            "dual_arm_layout": {
                "left": {"pos": [-0.3, 0.3, 0.0]},
                "right": {"pos": [-0.3, -0.3, 0.0]},
            },
            "arms": {
                "left": {
                    "ee_body": "hand",
                    "joints": ["joint1_l", "joint2_l", "joint3_l",
                               "joint4_l", "joint5_l", "joint6_l"],
                },
                "right": {
                    "ee_body": "hand",
                    "joints": ["joint1_r", "joint2_r", "joint3_r",
                               "joint4_r", "joint5_r", "joint6_r"],
                },
            },
            "reset": {
                "type": "smooth_home",
                "duration_s": 0.2,
                "home_qpos": {"left": [0.0] * 6, "right": [0.0] * 6},
            },
        },
        "scene": {},
    }


# ── 通用双臂管线测试（无 JAKA 依赖）──────────────────────────────


@pytest.mark.integration
class TestDualArmPipeline:
    """双臂端到端管线验证（通用 test_arm）。"""

    @pytest.fixture
    def dual_pipeline(self):
        cfg = _dual_arm_test_config()
        teleop = MultiHandTeleoperator({
            "left": PikaSenseTeleoperator(MockPoseSource(_mock_trajectory())),
            "right": PikaSenseTeleoperator(MockPoseSource(_mock_trajectory())),
        })
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        teleop.connect()
        yield robot, teleop
        robot.disconnect()
        teleop.disconnect()

    def test_observation_has_12_joints(self, dual_pipeline):
        """AC: observation.state 为 12 维（6×2）。"""
        robot, _ = dual_pipeline
        obs = robot.get_observation()
        joint_obs = {k: v for k, v in obs.items() if k.endswith(".pos")}
        assert len(joint_obs) == 12

    def test_action_features_12_dim(self, dual_pipeline):
        """AC: action_features 为 12 维。"""
        robot, _ = dual_pipeline
        assert len(robot.action_features) == 12

    def test_record_produces_12_dim_action(self, dual_pipeline):
        """AC: 数据集 action 为 12 维关节角度。"""
        robot, teleop = dual_pipeline
        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "ds")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/dual_arm",
                fps=50,
                features=features,
                root=root,
                use_videos=False,
            )
            sim_record(robot, teleop, dataset=dataset, fps=50, n_frames=10)

            assert dataset.meta.total_frames == 10
            action_shape = dataset.meta.features["action"]["shape"]
            assert action_shape == (12,)

    def test_multi_episode_records_all(self, dual_pipeline):
        """AC: 多 episode 录制（3 episode）。"""
        robot, teleop = dual_pipeline
        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "ds")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/dual_multi",
                fps=50,
                features=features,
                root=root,
                use_videos=False,
            )
            sim_record(robot, teleop, dataset=dataset, fps=50, n_frames=5, n_episodes=3)
            assert dataset.meta.total_episodes == 3
            assert dataset.meta.total_frames == 15


# ── JAKA 配置验证（需要 assets/jaka_zu12/）──────────────────────


jaka_available = pytest.mark.skipif(
    not Path(JAKA_ASSET).exists(),
    reason="JAKA MJCF not found at assets/jaka_zu12/ (user must pre-generate via urdf-to-mjcf)",
)


@jaka_available
@pytest.mark.integration
class TestJakaSceneValidation:
    """JAKA ZU12 双臂场景验证（L1）。"""

    def test_jaka_config_builds_scene(self):
        """AC: configs/jaka_dual_table.yaml 构建成功。"""
        builder = SceneBuilder.from_yaml(JAKA_CONFIG)
        model, meta = builder.build()
        # 12 arm joints + 2 free joints (cubes) = 14
        assert model.nu == 12  # 6 actuators × 2 arms
        assert "left" in meta.tcp_sites
        assert "right" in meta.tcp_sites
        assert len(meta.joint_names["left"]) == 6
        assert len(meta.joint_names["right"]) == 6

    def test_jaka_scene_has_three_cameras(self):
        """AC: 三路相机配置（左腕、右腕、外部）。"""
        builder = SceneBuilder.from_yaml(JAKA_CONFIG)
        _, meta = builder.build()
        cam_names = {c.name for c in meta.camera_configs}
        assert "left_wrist" in cam_names
        assert "right_wrist" in cam_names
        assert "external" in cam_names

    def test_jaka_robot_connects_and_observes(self):
        """AC: SimRobot 连接后返回 12 关节 + 3 相机。"""
        robot = SimRobot(scene_config=JAKA_CONFIG)
        robot.connect()
        try:
            obs = robot.get_observation()
            joint_obs = {k: v for k, v in obs.items() if k.endswith(".pos")}
            assert len(joint_obs) == 12
            assert robot.action_features and len(robot.action_features) == 12
        finally:
            robot.disconnect()

    def test_jaka_factory_builds_components(self):
        """AC: factory 从 JAKA 配置构建 SimRobot + MultiHandTeleoperator。"""
        robot = build_robot(JAKA_CONFIG)
        teleop = build_teleop(JAKA_CONFIG, pose_source_type="mock")
        assert isinstance(teleop, MultiHandTeleoperator)
        robot.connect()
        teleop.connect()
        try:
            assert robot.is_connected
            assert teleop.is_connected
            assert len(robot.action_features) == 12
        finally:
            teleop.disconnect()
            robot.disconnect()

    def test_jaka_record_produces_12_dim_action(self):
        """AC: 完整管线生成 12 维 action 数据集。"""
        robot = build_robot(JAKA_CONFIG)
        teleop = build_teleop(JAKA_CONFIG, pose_source_type="mock")
        robot.connect()
        teleop.connect()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = os.path.join(tmpdir, "jaka_ds")
                features = build_features_dict(
                    robot.observation_features, robot.action_features
                )
                dataset = LeRobotDataset.create(
                    repo_id="test/jaka_l1",
                    fps=30,
                    features=features,
                    root=root,
                    use_videos=False,
                )
                sim_record(robot, teleop, dataset=dataset, fps=30, n_frames=10)

                assert dataset.meta.total_frames == 10
                assert dataset.meta.features["action"]["shape"] == (12,)
                assert "observation.state" in dataset.meta.features
        finally:
            teleop.disconnect()
            robot.disconnect()
