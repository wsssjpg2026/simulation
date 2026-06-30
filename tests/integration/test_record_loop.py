"""集成测试：完整 sim_record 端到端管线（Issue 002 tracer bullet）。

MockPoseSource → PikaSenseTeleoperator → SimRobot → sim_record → LeRobotDataset

验证 ADR-0001~0005 架构：数据集 action 为关节角度（非笛卡尔位姿）、
observation.state 为关节状态。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.record.record_loop import build_features_dict, sim_record
from sim_teleop.robots.sim_robot import SimRobot
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _make_trajectory(n_frames=30):
    """生成模拟遥操的位姿轨迹。"""
    traj = []
    for i in range(n_frames):
        t = i / n_frames
        pos = np.array([0.02 * t, 0.01 * np.sin(t * 3.14), 0.0])
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        gripper = 0.5 + 0.3 * np.sin(t * 6.28)
        traj.append(((pos, rot), gripper))
    return traj


@pytest.fixture
def pipeline():
    """创建完整的 sim_teleop 管线组件（不含 dataset）。"""
    pose_source = MockPoseSource(_make_trajectory(30))
    teleop = PikaSenseTeleoperator(pose_source)
    robot = SimRobot(TEST_ARM_XML)
    teleop.connect()
    robot.connect()
    yield robot, teleop
    robot.disconnect()
    teleop.disconnect()


@pytest.mark.integration
class TestSimRecordPipeline:
    """端到端管线验证。"""

    def test_pipeline_runs_without_dataset(self, pipeline):
        """无 dataset 时，管线应正常运行不报错。"""
        robot, teleop = pipeline
        sim_record(robot, teleop, dataset=None, fps=30, n_frames=10)

    def test_pipeline_runs_with_dataset(self, pipeline):
        """有 LeRobotDataset 时，管线应正常录制。"""
        robot, teleop = pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features,
                robot.action_features,
            )
            dataset = LeRobotDataset.create(
                repo_id="test/tracer_bullet",
                fps=30,
                features=features,
                root=root,
                use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30, n_frames=15, single_task="pick_place"
            )
            dataset.save_episode()

            assert dataset.meta.total_episodes == 1
            assert dataset.meta.total_frames == 15


@pytest.mark.integration
class TestDatasetActionIsJointAngles:
    """ADR-0001 核心验证：数据集 action 为关节角度，非笛卡尔位姿。"""

    def test_action_keys_are_joint_names(self, pipeline):
        """数据集 features 包含 action 向量（关节角度），不包含笛卡尔增量 key。"""
        robot, teleop = pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features,
                robot.action_features,
            )
            dataset = LeRobotDataset.create(
                repo_id="test/action_check",
                fps=30,
                features=features,
                root=root,
                use_videos=False,
            )

            sim_record(robot, teleop, dataset=dataset, fps=30, n_frames=5)
            dataset.save_episode()

            feature_keys = set(dataset.meta.features.keys())

            # action 是关节角度向量
            assert "action" in feature_keys
            # observation.state 是关节状态向量
            assert "observation.state" in feature_keys

            # 不应包含笛卡尔增量（ΔT 不进数据集）
            assert "delta_pos" not in feature_keys
            assert "delta_quat" not in feature_keys

    def test_observation_not_overwritten_by_action(self, pipeline):
        """observation.state 和 action 是独立向量，不互相覆盖。"""
        robot, teleop = pipeline

        obs_keys = list(robot.observation_features.keys())
        act_keys = list(robot.action_features.keys())

        # 锁定 T_begin（get_action 自动锁定），然后推进多帧使 ΔT 非零
        teleop.get_action()  # locks T_begin at frame 0
        for _ in range(5):
            teleop.step()

        obs = robot.get_observation()
        action = teleop.get_action()
        sent = robot.send_action(action)

        obs_vec = np.array([obs[k] for k in obs_keys], dtype=np.float32)
        act_vec = np.array([sent[k] for k in act_keys], dtype=np.float32)

        assert obs_vec.shape == (6,)
        assert act_vec.shape == (6,)
        assert not np.allclose(obs_vec, act_vec), (
            "observation.state 和 action 相同——可能被覆盖"
        )


@pytest.mark.integration
class TestDatasetObservationIsJointState:
    """observation.state 为关节状态，action 为关节目标角度。"""

    def test_observation_keys_match_joints(self, pipeline):
        """observation keys 就是关节角度 keys（SimRobot 无相机，tracer bullet）。"""
        robot, _ = pipeline

        obs_features = robot.observation_features
        assert len(obs_features) == 6
        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            assert f"{name}.pos" in obs_features


@pytest.mark.integration
class TestSimRecordDrivesDeltaT:
    """验证 sim_record 通过 step() 推进 MockPoseSource，ΔT 逐帧变化。"""

    def test_joints_change_across_frames(self, pipeline):
        """录制多帧时，关节角度应因 ΔT 变化而逐帧不同（非全部相同）。"""
        robot, teleop = pipeline

        # 手动驱动管线，收集每帧返回的关节角度（而非依赖 dataset）
        joint_records = []
        for _ in range(10):
            teleop.step()
            teleop.get_action()  # 锁定 T_begin 后推进
            action = teleop.get_action()
            sent = robot.send_action(action)
            joint_records.append(sent)

        # 验证关节角度确实随 ΔT 变化
        first = joint_records[0]
        last = joint_records[-1]
        changed = any(
            abs(last[k] - first[k]) > 0.01 for k in first
        )
        assert changed, (
            "关节角度未因 ΔT 变化而改变——step() 可能未推进 pose source"
        )


@pytest.mark.integration
class TestSimRobotNonZeroRotation:
    """验证 SimRobot.send_action 处理非零旋转 ΔT（回归欧拉角约定 bug）。"""

    def test_rotation_delta_produces_valid_joints(self):
        """带旋转分量的 ΔT 应产生合理的关节角度，不 NaN 不爆炸。"""
        robot = SimRobot(TEST_ARM_XML)
        robot.connect()

        try:
            # 构造一个带旋转的 ΔT
            angle = np.pi / 6
            delta_quat = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
            action = {
                "delta_pos": np.array([0.02, 0.01, 0.0]),
                "delta_quat": delta_quat,
                "gripper": 0.5,
            }
            result = robot.send_action(action)

            assert len(result) == 6
            for key, val in result.items():
                assert np.isfinite(val), f"{key} is not finite: {val}"
        finally:
            robot.disconnect()
