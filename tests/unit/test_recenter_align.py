"""回归测试：re-center 朝向对齐 — 臂 T_zero.R = r_adjust @ R_pika。

re-center 时把各臂 T_zero 的朝向覆盖为 r_adjust @ R_pika，使机械臂末端朝向
肉眼上与 pika 同向（R_pika 是 tracker 在 base_link 的朝向，r_adjust 把
base_link 旋到 MuJoCo world，故 r_adjust @ R_pika = tracker 在 MuJoCo 的朝向）。
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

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


# ── recenter_to_pika：双模式（full / orient-only）──────────────────────


def _pika_rot_z(deg: float) -> np.ndarray:
    """构造 pika 绕 z 轴旋转的四元数 [w,x,y,z]。"""
    ang = np.radians(deg)
    return np.array([np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)])


def test_recenter_orient_only_keeps_position_and_syncs_rotation():
    """orient-only：T_zero.pos 不变（不强制 y 到 ±d/2），T_zero.R = r_adjust@R_pika。

    位置参考保持 = 当前 TCP（臂不挪），只把朝向同步到 pika。这是"仅同步 rx,ry,rz"。
    """
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        ch = robot._arms["left"]
        r_adj = ch.r_adjust[:3, :3]

        pika_quat = _pika_rot_z(30)
        r_pika_flat = np.zeros(9)
        mujoco.mju_quat2Mat(r_pika_flat, pika_quat)
        r_pika = r_pika_flat.reshape(3, 3)

        # 这些位置若走 full 间距对齐会把 y 拉到 ±0.2（见 test_recenter_full_*）
        pika_left = np.array([0.0, 0.0, 0.0])
        pika_right = np.array([0.4, 0.0, 0.0])

        # 记录当前 TCP 位置（= orient-only 应保持的位置）
        robot.reset_reference()
        pos_before = ch.T_zero[:3, 3].copy()

        robot.recenter_to_pika(
            {"left": pika_quat, "right": pika_quat},
            {"left": pika_left, "right": pika_right},
            align_spacing=False,
        )

        # 位置逐字不变（间距对齐未触发）
        np.testing.assert_allclose(
            ch.T_zero[:3, 3], pos_before, atol=1e-9,
            err_msg="orient-only 不应改动 T_zero 位置（x,y,z）",
        )
        # 朝向已同步
        np.testing.assert_allclose(
            ch.T_zero[:3, :3], r_adj @ r_pika, atol=1e-9,
            err_msg="orient-only 应把 T_zero.R 同步到 r_adjust @ R_pika",
        )
        # 平滑状态已清（否则死区锁住旧目标）
        assert ch.smoothed_qpos is None
    finally:
        robot.disconnect()


def test_recenter_full_applies_spacing_align():
    """full：与 orient-only 形成对照——T_zero.y 被强制到 ±d/2。"""
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        ch_l = robot._arms["left"]
        ch_r = robot._arms["right"]
        r_adj = ch_l.r_adjust[:3, :3]

        pika_quat = np.array([1.0, 0.0, 0.0, 0.0])
        pika_left = np.array([0.0, 0.0, 0.0])
        pika_right = np.array([0.4, 0.0, 0.0])
        s_mujoco = r_adj @ (pika_right - pika_left)
        expected_d = abs(float(s_mujoco[1]))

        robot.recenter_to_pika(
            {"left": pika_quat, "right": pika_quat},
            {"left": pika_left, "right": pika_right},
            align_spacing=True,
        )

        np.testing.assert_allclose(ch_l.T_zero[1, 3], +expected_d / 2, atol=1e-9)
        np.testing.assert_allclose(ch_r.T_zero[1, 3], -expected_d / 2, atol=1e-9)
    finally:
        robot.disconnect()


def test_recenter_orient_only_vs_full_position_differs():
    """同一组 pika 数据下，两模式的 T_zero.y 必须不同（证明分支真的分开）。"""
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        ch = robot._arms["left"]
        r_adj = ch.r_adjust[:3, :3]
        pika_quat = np.array([1.0, 0.0, 0.0, 0.0])
        poss = {"left": np.array([0.0, 0.0, 0.0]),
                "right": np.array([0.4, 0.0, 0.0])}
        rots = {"left": pika_quat, "right": pika_quat}
        s_mujoco = r_adj @ (poss["right"] - poss["left"])
        full_y = abs(float(s_mujoco[1])) / 2

        robot.recenter_to_pika(rots, poss, align_spacing=False)
        orient_y = float(ch.T_zero[1, 3])

        robot.recenter_to_pika(rots, poss, align_spacing=True)
        after_full_y = float(ch.T_zero[1, 3])

        assert not np.isclose(orient_y, after_full_y, atol=1e-3), (
            f"两模式 y 应不同：orient={orient_y:.4f} full={after_full_y:.4f}"
        )
        np.testing.assert_allclose(after_full_y, full_y, atol=1e-9)
    finally:
        robot.disconnect()


def test_recenter_to_pika_relocks_before_aligning_so_failure_still_relocks():
    """对齐抛异常时，reset_reference 已先行执行 → T_zero 已重锁（ADR-0010 失败兜底）。

    回归：曾把 reset_reference 放进 try 内部、对齐失败时不重锁 T_zero。
    recenter_to_pika 必须先 reset_reference 再对齐，保证失败也至少重锁基准。
    """
    robot = SimRobot(scene_config=_dual_config())
    robot.connect()
    try:
        robot.reset(duration_s=0.1)
        ch = robot._arms["left"]
        # 篡改 T_zero 到一个明显错误的值
        ch.T_zero[:3, 3] = np.array([9.9, 9.9, 9.9])

        # 让 orient align 抛异常（模拟对齐失败）
        def _boom(_rotations):
            raise RuntimeError("align failed")

        robot.align_reference_orientations_to_pika = _boom

        with pytest.raises(RuntimeError, match="align failed"):
            robot.recenter_to_pika(
                {"left": np.array([1.0, 0.0, 0.0, 0.0])}, align_spacing=False
            )
        # reset_reference 已先执行 → T_zero 已重锁到当前 TCP（不再是 9.9）
        assert ch.T_zero[0, 3] != 9.9, "对齐失败时 T_zero 仍应被 reset_reference 重锁"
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
