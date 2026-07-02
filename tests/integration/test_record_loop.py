"""集成测试：完整 sim_record 端到端管线（Issue 002 tracer bullet）。

MockPoseSource → PikaSenseTeleoperator → SimRobot → sim_record → LeRobotDataset

验证 ADR-0001~0005 架构：数据集 action 为关节角度（非笛卡尔位姿）、
observation.state 为关节状态。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import mujoco
import numpy as np
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from sim_teleop.events.mock_trigger import MockEventTrigger
from sim_teleop.pose.base import HealthStatus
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


# ── 多 Episode 重置测试 (Issue 005) ──────────────────────────────────


@pytest.mark.integration
class TestMultiEpisodeReset:
    """验证 sim_record(n_episodes>1) 在 episode 间调用 robot.reset()。"""

    @pytest.fixture
    def scene_robot_with_objects(self):
        """带场景物体 + reset 配置的 SimRobot。"""
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "sim_freq": 500,
                "arms": {
                    "single": {
                        "ee_body": "hand",
                        "joints": [
                            "joint1", "joint2", "joint3",
                            "joint4", "joint5", "joint6",
                        ],
                    },
                },
                "reset": {
                    "type": "smooth_home",
                    "duration_s": 0.3,
                    "home_qpos": {"single": [0.0] * 6},
                },
            },
            "scene": {
                "table": {"enabled": True, "size": [0.8, 1.0, 0.02], "pos": [0.3, 0.0, 0.75]},
                "objects": [
                    {
                        "name": "test_cube",
                        "type": "box",
                        "size": [0.04, 0.04, 0.04],
                        "pos": [0.3, 0.0, 0.8],
                    },
                ],
            },
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        yield robot
        robot.disconnect()

    def test_multi_episode_completes_all_episodes(self, scene_robot_with_objects):
        """多 episode 录制完成全部 episode，reset 后臂关节回到 home。"""
        teleop = PikaSenseTeleoperator(MockPoseSource(_make_trajectory(20)))
        teleop.connect()

        try:
            sim_record(
                scene_robot_with_objects,
                teleop,
                dataset=None,
                fps=50,
                n_frames=5,
                n_episodes=2,
            )
        finally:
            teleop.disconnect()

        obs = scene_robot_with_objects.get_observation()
        for key, val in obs.items():
            assert abs(val) < 0.1, f"{key} not near home after multi-episode: {val}"

    def test_object_position_reset_between_episodes(self, scene_robot_with_objects):
        """AC #6: Episode 间物体回到初始位置（先扰动再验证重置）。

        在 episode 1 结束后手动移动物体到远离初始位置处，
        然后运行 episode 2（触发 robot.reset()），
        验证物体被重置回 YAML 配置的初始位置。
        """
        model = scene_robot_with_objects._model
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
        jnt_adr = model.body_jntadr[bid]
        qpos_adr = model.jnt_qposadr[jnt_adr]

        initial_pos = np.array([0.3, 0.0, 0.8])

        # Episode 1
        teleop = PikaSenseTeleoperator(MockPoseSource(_make_trajectory(20)))
        teleop.connect()
        try:
            sim_record(
                scene_robot_with_objects,
                teleop,
                dataset=None,
                fps=50,
                n_frames=5,
                n_episodes=1,
            )
        finally:
            teleop.disconnect()

        # 扰动物体到远离初始位置
        snap = scene_robot_with_objects._sim_thread.get_snapshot()
        displaced = snap.qpos.copy()
        displaced[qpos_adr:qpos_adr + 3] = [0.8, 0.5, 0.3]
        scene_robot_with_objects._sim_thread.reset_state(displaced)

        # 验证扰动确实生效
        snap = scene_robot_with_objects._sim_thread.get_snapshot()
        assert np.linalg.norm(snap.qpos[qpos_adr:qpos_adr + 3] - initial_pos) > 0.3, (
            "扰动未生效——物体仍在初始位置"
        )

        # Episode 2（episode_idx > 0 触发 robot.reset()）
        teleop2 = PikaSenseTeleoperator(MockPoseSource(_make_trajectory(20)))
        teleop2.connect()
        try:
            sim_record(
                scene_robot_with_objects,
                teleop2,
                dataset=None,
                fps=50,
                n_frames=5,
                n_episodes=2,
            )
        finally:
            teleop2.disconnect()

        # 验证物体被重置回初始位置
        snap = scene_robot_with_objects._sim_thread.get_snapshot()
        np.testing.assert_allclose(
            snap.qpos[qpos_adr:qpos_adr + 3], initial_pos, atol=1e-2
        )

    def test_multi_episode_dataset_has_episodes(self, scene_robot_with_objects, tmp_path):
        """多 episode 录制后 dataset 有正确的 episode 数量。"""
        features = build_features_dict(
            scene_robot_with_objects.observation_features,
            scene_robot_with_objects.action_features,
        )
        root = os.path.join(tmp_path, "multi_ep_dataset")
        dataset = LeRobotDataset.create(
            repo_id="test/multi_ep",
            fps=50,
            features=features,
            root=root,
            use_videos=False,
        )

        teleop = PikaSenseTeleoperator(MockPoseSource(_make_trajectory(20)))
        teleop.connect()

        try:
            sim_record(
                scene_robot_with_objects,
                teleop,
                dataset=dataset,
                fps=50,
                n_frames=5,
                n_episodes=3,
            )
        finally:
            teleop.disconnect()

        assert dataset.meta.total_episodes == 3
        assert dataset.meta.total_frames == 15


# ── EventTrigger 集成测试 (Issue 007) ─────────────────────────────


@pytest.mark.integration
class TestSimRecordWithEventTrigger:
    """验证 sim_record 使用 EventTrigger 驱动 episode 生命周期。"""

    def test_event_driven_single_episode(self, pipeline):
        """MockEventTrigger 提供 start → N帧 None → end，录制一个 episode。"""
        robot, teleop = pipeline

        # start signal, then 15 frames of None, then end
        events = ["start"] + [None] * 15 + ["end"]
        trigger = MockEventTrigger(events, start_delay_s=0, end_delay_s=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/event_ep",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=1, event_trigger=trigger,
            )

            assert dataset.meta.total_episodes == 1
            # At least the frames recorded before 'end' signal
            assert dataset.meta.total_frames > 0

    def test_stop_terminates_recording(self, pipeline):
        """'stop' 信号立即终止全部录制。"""
        robot, teleop = pipeline

        events = ["start", None, "stop"]
        trigger = MockEventTrigger(events)

        sim_record(
            robot, teleop, dataset=None, fps=30,
            n_episodes=3, event_trigger=trigger,
        )
        # Should not hang or error — 'stop' exits immediately

    def test_confirm_discard_clears_episode(self, pipeline):
        """confirm=True + 输入 'n' → episode 被丢弃。"""
        robot, teleop = pipeline

        events = ["start"] + [None] * 5 + ["end"]
        trigger = MockEventTrigger(events, confirm=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/discard_ep",
                fps=30, features=features, root=root, use_videos=False,
            )

            with patch("builtins.input", return_value="n"):
                sim_record(
                    robot, teleop, dataset=dataset, fps=30,
                    n_episodes=1, event_trigger=trigger,
                )

            assert dataset.meta.total_episodes == 0

    def test_confirm_keep_saves_episode(self, pipeline):
        """confirm=True + 输入 'y' → episode 被保留。"""
        robot, teleop = pipeline

        events = ["start"] + [None] * 5 + ["end"]
        trigger = MockEventTrigger(events, confirm=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/keep_ep",
                fps=30, features=features, root=root, use_videos=False,
            )

            with patch("builtins.input", return_value="y"):
                sim_record(
                    robot, teleop, dataset=dataset, fps=30,
                    n_episodes=1, event_trigger=trigger,
                )

            assert dataset.meta.total_episodes == 1

    def test_multi_episode_with_events(self, pipeline):
        """两个 episode：start → end → start → end → stop。"""
        robot, teleop = pipeline

        events = (
            ["start"] + [None] * 5 + ["end"]
            + ["start"] + [None] * 5 + ["end"]
            + ["stop"]
        )
        trigger = MockEventTrigger(events)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/multi_event_ep",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=5, event_trigger=trigger,
            )

            assert dataset.meta.total_episodes == 2

    def test_end_delay_s_buffers_extra_frames(self, pipeline):
        """end_delay_s > 0 时，'end' 信号后继续录制缓冲帧再停止。"""
        robot, teleop = pipeline

        # start → 3 帧 → end → (缓冲期间若干帧) → 自然停止
        # 用足够多的 None 事件让缓冲帧录制后自然结束
        events = ["start"] + [None] * 3 + ["end"] + [None] * 50
        trigger = MockEventTrigger(events, end_delay_s=0.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/end_buffer",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=1, event_trigger=trigger,
            )

            # 3 帧（'end' 前）+ 缓冲帧（0.5s ≈ 15 帧 @30fps）
            assert dataset.meta.total_frames > 3, (
                "end_delay_s=0.5 应录制额外缓冲帧"
            )

    def test_stop_skips_confirm_and_saves(self, pipeline):
        """ESC(stop) 硬退出：跳过 confirm 提示，保存已录制帧。"""
        robot, teleop = pipeline

        events = ["start", None, "stop"]
        trigger = MockEventTrigger(events, confirm=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/stop_exit",
                fps=30, features=features, root=root, use_videos=False,
            )

            # input 若被调用 → AssertionError（不应触发 confirm）
            with patch("builtins.input", side_effect=AssertionError(
                "confirm should not be called on stop"
            )):
                sim_record(
                    robot, teleop, dataset=dataset, fps=30,
                    n_episodes=3, event_trigger=trigger,
                )

            assert dataset.meta.total_episodes == 1

    def test_rerecord_during_recording(self, pipeline):
        """录制中 'start'(左箭头) → 丢弃当前 episode 并重录。"""
        robot, teleop = pipeline

        # episode 0: start → 3帧 → start(重录) → start → 3帧 → end → stop
        events = (
            ["start"] + [None] * 3 + ["start"]   # ep0 rerecord
            + ["start"] + [None] * 3 + ["end"]   # ep0 retry → success
            + ["stop"]                            # no ep1
        )
        trigger = MockEventTrigger(events)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/rerecord",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=3, event_trigger=trigger,
            )

            # rerecord 的 episode 被 clear，最终只保存了 1 个 episode
            assert dataset.meta.total_episodes == 1

    def test_zero_frame_stop_does_not_crash(self, pipeline):
        """start → stop（零帧）不崩溃：空 episode 被跳过。"""
        robot, teleop = pipeline

        events = ["start", "stop"]
        trigger = MockEventTrigger(events)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/zero_frame",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=1, event_trigger=trigger,
            )
            assert dataset.meta.total_episodes == 0

    def test_zero_frame_end_does_not_crash(self, pipeline):
        """start → end（零帧，end_delay_s=0）不崩溃。"""
        robot, teleop = pipeline

        events = ["start", "end"]
        trigger = MockEventTrigger(events, end_delay_s=0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "dataset")
            features = build_features_dict(
                robot.observation_features, robot.action_features
            )
            dataset = LeRobotDataset.create(
                repo_id="test/zero_frame_end",
                fps=30, features=features, root=root, use_videos=False,
            )

            sim_record(
                robot, teleop, dataset=dataset, fps=30,
                n_episodes=1, event_trigger=trigger,
            )
            assert dataset.meta.total_episodes == 0


# ── 健康检查派发测试 (Issue 008 review: health_check_interval 无测试) ─────


def _make_mock_pipeline():
    """构造 mock robot + teleop（无需 MuJoCo/ROS），用于验证 sim_record 派发。"""
    robot = MagicMock()
    robot.observation_features = {"j1.pos": float}
    robot.action_features = {"j1.pos": float}
    robot.get_observation.return_value = {"j1.pos": 0.0}
    robot.send_action.return_value = {"j1.pos": 0.0}
    teleop = MagicMock()
    teleop.check_health.return_value = HealthStatus()
    return robot, teleop


@pytest.mark.integration
class TestHealthCheckDispatch:
    """验证 sim_record 录制过程中按 health_check_interval 间隔触发健康检查。

    Issue 008 review HARD 违规：record_loop.py 的 health_check_interval 派发
    逻辑此前无任何用例覆盖。
    """

    def test_check_health_called_at_interval_during_fixed_recording(self):
        """无 EventTrigger：每 health_check_interval 帧调用一次 check_health。

        health_check_interval = max(1, fps*2) = 60；n_frames=130 → frame 60、120 各一次。
        """
        robot, teleop = _make_mock_pipeline()
        sim_record(robot, teleop, dataset=None, fps=30, n_frames=130)

        assert teleop.check_health.call_count == 2

    def test_check_health_called_at_interval_during_event_recording(self):
        """有 EventTrigger：事件驱动录制同样按间隔派发 check_health。"""
        robot, teleop = _make_mock_pipeline()
        # start → 130 帧 None → end，end_delay_s=0 立即结束
        events = ["start"] + [None] * 130 + ["end"]
        trigger = MockEventTrigger(events, end_delay_s=0.0)

        sim_record(robot, teleop, dataset=None, fps=30, event_trigger=trigger)

        # 事件模式下 frame_idx 从 1 开始计数，frame_idx % 60 == 0 → 60、120
        assert teleop.check_health.call_count == 2

    def test_short_recording_does_not_call_check_health(self):
        """录制帧数不足一个间隔时，check_health 不被调用。"""
        robot, teleop = _make_mock_pipeline()
        sim_record(robot, teleop, dataset=None, fps=30, n_frames=30)
        # 30 < 60 → 0 次
        assert teleop.check_health.call_count == 0
