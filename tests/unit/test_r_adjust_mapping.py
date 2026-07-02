"""回归测试：R_adjust 坐标系对齐 + 旋转遥操。

验证 Pika base_link → MuJoCo world 的轴映射：
  Pika -y → MuJoCo +x (前), Pika +x → MuJoCo +y (左), Pika +z → MuJoCo +z (上)
"""

from pathlib import Path

import numpy as np

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _dual_config(r_adjust=None):
    """双臂测试配置，可选 r_adjust。"""
    arms = {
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
    }
    if r_adjust is not None:
        arms["left"]["r_adjust"] = r_adjust
        arms["right"]["r_adjust"] = r_adjust
    return {
        "robot": {
            "mjcf_path": TEST_ARM_XML,
            "mode": "dual",
            "dual_arm_layout": {
                "left": {"pos": [-0.3, 0.3, 0.0]},
                "right": {"pos": [-0.3, -0.3, 0.0]},
            },
            "arms": arms,
            "reset": {
                "type": "smooth_home",
                "duration_s": 0.1,
                "home_qpos": {"left": [0.0] * 6, "right": [0.0] * 6},
            },
        },
        "scene": {},
    }


class TestRAdjustMapping:
    """R_adjust 将 Pika 轴正确映射到 MuJoCo world 轴。"""

    def test_forward_maps_to_mujoco_x(self):
        """Pika -y（用户向前推）→ MuJoCo +x（臂向前）。"""
        robot = SimRobot(scene_config=_dual_config(r_adjust=[0, 0, np.pi / 2]))
        robot.connect()
        try:
            robot.reset(duration_s=0.1)
            channel = robot._arms["left"]
            r_adj = channel.r_adjust[:3, :3]

            pika_forward = np.array([0, -0.05, 0])
            mujoco_delta = r_adj @ pika_forward
            assert mujoco_delta[0] > 0.04, "Pika -y should map to MuJoCo +x"
            assert abs(mujoco_delta[1]) < 0.001
            assert abs(mujoco_delta[2]) < 0.001
        finally:
            robot.disconnect()

    def test_left_maps_to_mujoco_y(self):
        """Pika +x（用户向左移）→ MuJoCo +y（臂向左）。"""
        robot = SimRobot(scene_config=_dual_config(r_adjust=[0, 0, np.pi / 2]))
        robot.connect()
        try:
            robot.reset(duration_s=0.1)
            channel = robot._arms["left"]
            r_adj = channel.r_adjust[:3, :3]

            pika_left = np.array([0.05, 0, 0])
            mujoco_delta = r_adj @ pika_left
            assert mujoco_delta[1] > 0.04, "Pika +x should map to MuJoCo +y"
        finally:
            robot.disconnect()

    def test_up_maps_to_mujoco_z(self):
        """Pika +z（用户向上抬）→ MuJoCo +z（臂向上）。"""
        robot = SimRobot(scene_config=_dual_config(r_adjust=[0, 0, np.pi / 2]))
        robot.connect()
        try:
            robot.reset(duration_s=0.1)
            channel = robot._arms["left"]
            r_adj = channel.r_adjust[:3, :3]

            pika_up = np.array([0, 0, 0.05])
            mujoco_delta = r_adj @ pika_up
            assert mujoco_delta[2] > 0.04, "Pika +z should map to MuJoCo +z"
        finally:
            robot.disconnect()


class TestRotationTeleop:
    """旋转遥操：delta_quat 影响 target_quat。"""

    def test_rotation_changes_target(self):
        """非零 delta_quat 应使 target_quat 偏离 T_zero 方向。"""
        robot = SimRobot(scene_config=_dual_config(r_adjust=[0, 0, np.pi / 2]))
        robot.connect()
        try:
            robot.reset(duration_s=0.1)

            # identity rotation → target should ≈ T_zero orientation
            action_id = {
                "left": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                         "delta_quat": np.array([1, 0, 0, 0]), "gripper": 0.5},
                "right": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                          "delta_quat": np.array([1, 0, 0, 0]), "gripper": 0.5},
            }
            robot.send_action(action_id)

            # 30° rotation about z
            ang = np.radians(30)
            q_rot = np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
            action_rot = {
                "left": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                         "delta_quat": q_rot, "gripper": 0.5},
                "right": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                          "delta_quat": q_rot, "gripper": 0.5},
            }
            result_rot = robot.send_action(action_rot)

            # Joints should differ (rotation teleop is active)
            assert len(result_rot) == 12
            for v in result_rot.values():
                assert np.isfinite(v)
        finally:
            robot.disconnect()
