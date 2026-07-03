"""回归测试：re-center 朝向对齐 — 臂 T_zero.R = r_adjust @ R_pika。

re-center 时把各臂 T_zero 的朝向覆盖为 r_adjust @ R_pika，使机械臂末端朝向
肉眼上与 pika 同向（R_pika 是 tracker 在 base_link 的朝向，r_adjust 把
base_link 旋到 MuJoCo world，故 r_adjust @ R_pika = tracker 在 MuJoCo 的朝向）。
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _dual_config():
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
                    "r_adjust": [0.0, 0.0, np.pi / 2],
                },
                "right": {
                    "ee_body": "hand",
                    "joints": ["joint1_r", "joint2_r", "joint3_r",
                               "joint4_r", "joint5_r", "joint6_r"],
                    "r_adjust": [0.0, 0.0, np.pi / 2],
                },
            },
            "reset": {
                "type": "smooth_home",
                "duration_s": 0.1,
                "home_qpos": {"left": [0.0] * 6, "right": [0.0] * 6},
            },
        },
        "scene": {},
    }


def test_align_sets_tzero_rotation_to_r_adjust_times_pika():
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        ch = robot._arms["left"]
        r_adj = ch.r_adjust[:3, :3]

        # pika 绕 z 转 30°（[w,x,y,z]）
        ang = np.radians(30)
        pika_quat = np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
        r_pika_flat = np.zeros(9)
        mujoco.mju_quat2Mat(r_pika_flat, pika_quat)
        r_pika = r_pika_flat.reshape(3, 3)

        robot.align_reference_orientations_to_pika({"left": pika_quat})

        np.testing.assert_allclose(
            ch.T_zero[:3, :3], r_adj @ r_pika, atol=1e-9,
            err_msg="T_zero.R should equal r_adjust @ R_pika after align",
        )
    finally:
        robot.disconnect()


def test_align_skips_missing_side():
    """未提供的 side 不应崩溃。"""
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        before = robot._arms["left"].T_zero[:3, :3].copy()
        robot.align_reference_orientations_to_pika({"right": np.array([1, 0, 0, 0])})
        # left 未提供 → 不变
        np.testing.assert_allclose(robot._arms["left"].T_zero[:3, :3], before)
    finally:
        robot.disconnect()


def test_align_spacing_matches_pika_y_spacing_symmetric():
    """两臂 TCP.y 对称匹配 pika 的 y 间距（关于 y=0）。"""
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        r_adj = robot._arms["left"].r_adjust[:3, :3]

        # 构造 pika 位置：base_link 中两 pika 的 y 间距映射后为 0.4m
        # r_adj=Rz(90°)：base_link -y → mujoco +x，base_link +x → mujoco +y。
        # 要让 mujoco y 间距=0.4，取 base_link x 间距=0.4（因 +x→+y）。
        pika_left = np.array([0.0, 0.0, 0.0])
        pika_right = np.array([0.4, 0.0, 0.0])  # base_link +x 0.4 → mujoco +y 0.4
        s_mujoco = r_adj @ (pika_right - pika_left)
        expected_d = abs(float(s_mujoco[1]))

        robot.align_reference_spacing_to_pika(
            {"left": pika_left, "right": pika_right}
        )

        ly = robot._arms["left"].T_zero[1, 3]
        ry = robot._arms["right"].T_zero[1, 3]
        np.testing.assert_allclose(ly, +expected_d / 2, atol=1e-9)
        np.testing.assert_allclose(ry, -expected_d / 2, atol=1e-9)
        # 对称：ly == -ry
        np.testing.assert_allclose(ly, -ry, atol=1e-9)
    finally:
        robot.disconnect()


def test_align_spacing_noop_for_single_arm():
    """非双臂（缺 left/right）时不应崩溃也不改动。"""
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        before_l = robot._arms["left"].T_zero[1, 3]
        # 只提供 left → 缺 right → 不对齐
        robot.align_reference_spacing_to_pika({"left": np.array([0, 0, 0])})
        np.testing.assert_allclose(robot._arms["left"].T_zero[1, 3], before_l)
    finally:
        robot.disconnect()


def _tcp_x(robot, side="left"):
    ch = robot._arms[side]
    data = mujoco.MjData(robot._sim_thread.model)
    snap = robot._sim_thread.get_snapshot()
    data.qpos[:] = snap.qpos
    mujoco.mj_forward(robot._sim_thread.model, data)
    return float(data.site_xpos[ch.site_id][0])


def test_recenter_clears_smoothing_so_arm_moves_to_new_tzero():
    """re-center 改了 T_zero 后，臂必须能移到新 T_zero（不能被死区锁在旧目标）。

    Bug: send_action 死区在 delta<deadband 且 smoothed_qpos 非空时直接复用上一帧
    目标。re-center 改 T_zero 后 pika 静止 → delta≈0 → 死区锁住旧目标 → 臂不动。
    Fix: re-center 后 reset_smoothing() 清掉 smoothed_qpos，强制下一帧重算到新 T_zero。
    """
    import time

    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.2)
        ch = robot._arms["left"]
        ident = {"delta_pos": np.zeros(3), "delta_quat": np.array([1.0, 0, 0, 0]), "gripper": 0.5}
        action = {"left": ident, "right": ident}

        # 跑几帧建立 smoothed_qpos（模拟遥操运行中）
        for _ in range(5):
            robot.send_action(action)
            time.sleep(0.02)
        assert ch.smoothed_qpos is not None  # 前提：平滑状态已建立

        tcp0 = _tcp_x(robot)
        # 模拟 re-center：把 T_zero.pos 沿 x 推 5cm（对齐后的新目标）
        ch.T_zero[0, 3] += 0.05
        # 【修复点】清掉平滑状态，否则死区锁住旧目标
        robot.reset_smoothing()
        assert ch.smoothed_qpos is None

        # pika 静止（delta=0 < deadband），连发若干帧让仿真驱动臂
        for _ in range(15):
            robot.send_action(action)
            time.sleep(0.02)

        tcp1 = _tcp_x(robot)
        # 臂应朝新 T_zero 移动（x 明显变化），而非被死区锁死
        assert abs(tcp1 - tcp0) > 0.01, (
            f"re-center 后臂未移动到新 T_zero（死区锁死）：tcp0={tcp0:.4f} tcp1={tcp1:.4f}"
        )
    finally:
        robot.disconnect()
