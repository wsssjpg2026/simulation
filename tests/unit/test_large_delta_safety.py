"""回归测试：大范围移动不会导致 IK 发散/卡死。

Bug: 大范围挥手时 delta_pos 过大 → 目标超出工作空间 → IK 发散 →
smoothed_qpos 卡在无效关节角度 → 臂冻结。
"""

from pathlib import Path

import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def robot():
    cfg = {
        "robot": {
            "mjcf_path": TEST_ARM_XML,
            "mode": "single",
            "arms": {
                "single": {
                    "ee_body": "hand",
                    "joints": ["joint1", "joint2", "joint3",
                               "joint4", "joint5", "joint6"],
                    "r_adjust": [0, 0, np.pi / 2],
                },
            },
            "reset": {
                "type": "smooth_home",
                "duration_s": 0.1,
                "home_qpos": {"single": [0.0] * 6},
            },
        },
        "scene": {},
    }
    r = SimRobot(scene_config=cfg)
    r.connect()
    yield r
    r.disconnect()


class TestLargeDeltaSafety:
    """大范围 ΔT 不应导致 IK 发散或臂卡死。"""

    def test_extreme_delta_produces_valid_joints(self, robot):
        """极端 delta（1m 位移）应产生有限的、在关节限位内的角度。"""
        robot.reset(duration_s=0.1)

        # 1m 位移 — 远超工作空间
        action = {
            "delta_pos": np.array([0.0, -1.0, 0.0]),  # Pika -y = MuJoCo +x, 1m forward
            "delta_quat": np.array([1, 0, 0, 0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)

        for key, val in result.items():
            assert np.isfinite(val), f"{key} is not finite: {val}"
            assert abs(val) < 6.28, f"{key} exceeds joint range: {val}"

    def test_rapid_back_and_forth_does_not_freeze(self, robot):
        """快速来回移动后臂仍能响应。"""
        robot.reset(duration_s=0.1)

        for _ in range(5):
            robot.send_action({
                "delta_pos": np.array([0.0, -0.3, 0.0]),
                "delta_quat": np.array([1, 0, 0, 0]),
                "gripper": 0.5,
            })
            robot.send_action({
                "delta_pos": np.array([0.0, 0.3, 0.0]),
                "delta_quat": np.array([1, 0, 0, 0]),
                "gripper": 0.5,
            })

        # 最终应仍能响应一个小位移
        result = robot.send_action({
            "delta_pos": np.array([0.02, 0.0, 0.0]),
            "delta_quat": np.array([1, 0, 0, 0]),
            "gripper": 0.5,
        })
        for val in result.values():
            assert np.isfinite(val)

    def test_delta_clamped_to_workspace(self, robot):
        """delta 被限制在工作空间半径内，不会产生离谱目标。"""
        robot.reset(duration_s=0.1)
        channel = next(iter(robot._arms.values()))
        t_zero = channel.T_zero[:3, 3].copy()

        # 0.5m delta
        robot.send_action({
            "delta_pos": np.array([0.0, -0.5, 0.0]),
            "delta_quat": np.array([1, 0, 0, 0]),
            "gripper": 0.5,
        })

        # Target should be within reasonable distance from T_zero
        # (not 0.5m away which is outside workspace)
        # We check the smoothed qpos produces a reachable TCP
        import mujoco
        data = mujoco.MjData(robot._model)
        for adr, val in zip(channel.qpos_adr, channel.smoothed_qpos):
            data.qpos[adr] = val
        mujoco.mj_forward(robot._model, data)
        tcp_pos = data.site_xpos[channel.site_id]
        reach = np.linalg.norm(tcp_pos - t_zero)
        assert reach < 0.5, f"TCP reach {reach:.2f}m too far — target not clamped"
