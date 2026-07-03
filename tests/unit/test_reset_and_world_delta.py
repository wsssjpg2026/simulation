"""回归测试：reset 双臂插值 + 世界坐标系 delta_pos。

Bug A: reset() 用扁平 _qpos_adr(12) 与单臂 interp(6) zip → 右臂不被插值，瞬移到 home
Bug B: delta_pos 是 T_begin 局部坐标系位移 → 手左右移动映射到错误方向
"""

from pathlib import Path

import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def dual_robot():
    cfg = {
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
    robot = SimRobot(scene_config=cfg)
    robot.connect()
    yield robot
    robot.disconnect()


@pytest.mark.integration
class TestDualArmResetInterpolation:
    """Bug A: 双臂 reset 时两臂都应被平滑插值（无瞬移）。"""

    def test_reset_moves_both_arms_smoothly(self, dual_robot):
        """两臂都偏离 home 后 reset，应同时平滑回归（无瞬移）。"""
        import time
        from unittest.mock import patch

        # 让两臂都偏离 home
        action = {
            "left": {"delta_pos": np.array([0.05, 0.0, 0.0]),
                     "delta_quat": np.array([1, 0, 0, 0]), "gripper": 0.5},
            "right": {"delta_pos": np.array([-0.05, 0.0, 0.0]),
                      "delta_quat": np.array([1, 0, 0, 0]), "gripper": 0.5},
        }
        dual_robot.send_action(action)
        time.sleep(0.2)

        # 检查两臂确实偏离了 home
        obs_before = dual_robot.get_observation()
        left_before = [obs_before[f"joint{i}_l.pos"] for i in range(1, 7)]
        right_before = [obs_before[f"joint{i}_r.pos"] for i in range(1, 7)]
        assert any(abs(v) > 0.01 for v in left_before), "左臂未偏离 home"
        assert any(abs(v) > 0.01 for v in right_before), "右臂未偏离 home"

        # reset — 监控 set_target_qpos 确保两臂都被插值
        set_targets = []
        orig_set = dual_robot._sim_thread.set_target_qpos
        def mock_set(target):
            set_targets.append(target.copy())
            orig_set(target)

        with patch.object(dual_robot._sim_thread, "set_target_qpos", side_effect=mock_set):
            dual_robot.reset(duration_s=0.2)

        # 每帧的 target 应同时包含左右臂的插值值
        # 取中间帧检查
        mid = len(set_targets) // 2
        if mid > 0:
            t = set_targets[mid]
            # 左臂 target 应在 home 和 before 之间（非零非home）
            left_mid = [t[i] for i in range(6)]
            right_mid = [t[6:12]]
            # 左右臂都应有非零 target（被插值了，不是停在 qpos0）
            assert any(abs(v) > 0.001 for v in left_mid), "左臂未被插值"
            assert any(abs(v) > 0.001 for v in right_mid[0]), "右臂未被插值（Bug A）"


class TestWorldFrameDeltaPos:
    """Bug B: delta_pos 应为世界坐标系位移。"""

    def test_delta_pos_is_world_frame(self):
        """delta_pos = T_end_pos - T_begin_pos（世界坐标系，非局部坐标系）。"""
        from sim_teleop.pose.mock_source import MockPoseSource
        from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

        # T_begin 在原点，T_end 在 x=0.1
        traj = [
            ((np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])), 0.5),
            ((np.array([0.1, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])), 0.5),
        ]
        src = MockPoseSource(traj)
        teleop = PikaSenseTeleoperator(src, position_filter_alpha=1.0)
        teleop.connect()

        teleop.get_action()  # locks T_begin at [0,0,0]
        src.advance()
        action = teleop.get_action()

        # 世界坐标系：手在 x 方向移动 0.1m
        np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-6)

    def test_delta_pos_world_frame_with_rotated_begin(self):
        """T_begin 有旋转时，delta_pos 仍为世界坐标系位移。"""
        from sim_teleop.pose.mock_source import MockPoseSource
        from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

        # T_begin 旋转 90° 绕 z 轴
        ang = np.pi / 2
        q_begin = np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
        traj = [
            ((np.array([0.0, 0.0, 0.0]), q_begin), 0.5),
            ((np.array([0.1, 0.0, 0.0]), q_begin), 0.5),  # 世界 x 方向移动 0.1
        ]
        src = MockPoseSource(traj)
        teleop = PikaSenseTeleoperator(src, position_filter_alpha=1.0)
        teleop.connect()

        teleop.get_action()  # locks T_begin
        src.advance()
        action = teleop.get_action()

        # 世界坐标系：手在世界 x 方向移动 0.1m（不管 T_begin 的旋转）
        np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-6,
                                    err_msg="delta_pos should be world-frame, not local-frame")
