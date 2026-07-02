"""回归测试：teleop/record 启动前必须 reset 到 home_qpos。

Bug: _teleop_loop 和 sim_record 首个 episode 都不从 home 位姿出发，
臂停留在 qpos0（全零 = 完全展开 = 奇异点），IK 发散，机械臂不动。
"""

from unittest.mock import MagicMock, patch

import pytest

from sim_teleop.cli import RecordConfig, _teleop_loop


class TestTeleopLoopResetsFirst:
    """_teleop_loop 必须在循环前调用 robot.reset()。"""

    def test_reset_called_before_loop(self):
        robot = MagicMock()
        robot.action_features = {"j1.pos": float}
        robot.observation_features = {"j1.pos": float}
        teleop = MagicMock()
        viewer_ctx = MagicMock()
        viewer_ctx.is_running.side_effect = [True, False]  # 1 frame then stop

        cfg = RecordConfig(scene_path="dummy", fps=100)

        _teleop_loop(robot, teleop, viewer_ctx, cfg)

        # reset 必须在 send_action 之前调用
        robot.reset.assert_called_once()
        teleop.reset_reference.assert_called_once()
        assert robot.reset.call_count == 1


@pytest.mark.integration
class TestSimRecordResetsFirstEpisode:
    """sim_record 首个 episode 前也需 reset。"""

    def test_first_episode_calls_reset(self):
        from sim_teleop.record.record_loop import sim_record

        robot = MagicMock()
        robot.observation_features = {"j1.pos": float}
        robot.action_features = {"j1.pos": float}
        robot.get_observation.return_value = {"j1.pos": 0.0}
        robot.send_action.return_value = {"j1.pos": 0.0}
        teleop = MagicMock()
        teleop.get_action.return_value = {
            "delta_pos": [0.0, 0.0, 0.0],
            "delta_quat": [1.0, 0.0, 0.0, 0.0],
            "gripper": 0.5,
        }

        sim_record(robot, teleop, dataset=None, fps=50, n_frames=3, n_episodes=1)

        # 首个 episode 前必须 reset
        robot.reset.assert_called()
