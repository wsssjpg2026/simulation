"""回归测试：JAKA 双臂场景布局 + teleop 控制流。

Bug 1: 机械臂基座在地面 (z=0)，桌面在 z=0.76 → 臂在桌下
Bug 2: teleoperate() 默认 use_keyboard=True → sim_record 阻塞等待 start 信号
"""

from pathlib import Path

import mujoco
import pytest

JAKA_CONFIG = str(Path(__file__).parent.parent.parent / "configs" / "jaka_dual_table.yaml")
JAKA_ASSET = str(Path(__file__).parent.parent.parent / "assets" / "jaka_zu12" / "robot.xml")

jaka_available = pytest.mark.skipif(
    not Path(JAKA_ASSET).exists(),
    reason="JAKA MJCF not found at assets/jaka_zu12/",
)


@jaka_available
@pytest.mark.integration
class TestArmLayout:
    """Bug 1: 机械臂基座应在桌面上。"""

    def test_arm_bases_at_table_height(self):
        """双臂基座 z 坐标应接近桌面高度（0.76），而非地面（0.0）。"""
        from sim_teleop.scene.builder import SceneBuilder

        builder = SceneBuilder.from_yaml(JAKA_CONFIG)
        model, _ = builder.build()

        table_top = 0.75 + 0.01  # table pos z=0.75 + half height 0.01
        for name in ["base_l", "base_r"]:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert bid >= 0, f"{name} not found in model"
            z = model.body_pos[bid][2]
            assert z >= table_top - 0.1, (
                f"{name} base at z={z:.3f} is below table top ({table_top})"
            )


@jaka_available
@pytest.mark.integration
class TestHomePoseIkFeasibility:
    """Bug: 全零 home 位姿接近奇异点，IK 对 5cm 移动产生 357° 关节变化（发散）。

    回归测试：从配置的 home 位姿出发，5cm ΔT 应产生合理关节变化（< 0.5 rad ≈ 30°）。
    """

    def test_home_pose_ik_stable(self):
        import numpy as np
        import yaml

        from sim_teleop.ik.dls import DLSIKSolver
        from sim_teleop.math.transforms import (
            compute_result,
            pose_to_matrix,
            quat_to_matrix,
        )
        from sim_teleop.scene.builder import SceneBuilder

        with open(JAKA_CONFIG) as f:
            cfg = yaml.safe_load(f)
        home = np.array(cfg["robot"]["reset"]["home_qpos"]["left"])

        builder = SceneBuilder.from_yaml(JAKA_CONFIG)
        model, meta = builder.build()

        left_joints = meta.joint_names["left"]
        adr = [
            model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
            for n in left_joints
        ]
        data = mujoco.MjData(model)
        for a, v in zip(adr, home):
            data.qpos[a] = v
        mujoco.mj_forward(model, data)

        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["left"])
        T_zero = np.eye(4)
        T_zero[:3, 3] = data.site_xpos[tcp_id]
        T_zero[:3, :3] = data.site_xmat[tcp_id].reshape(3, 3)

        ik = DLSIKSolver(model, site_name=meta.tcp_sites["left"], joint_names=left_joints)
        r_adjust = pose_to_matrix(np.zeros(3), np.zeros(3))

        # 5cm 前移 — 在合理 home 下应产生 < 30° 关节变化
        delta_T = quat_to_matrix(np.array([0.05, 0.0, 0.0]), np.array([1, 0, 0, 0]))
        result_T = compute_result(T_zero, delta_T, r_adjust, 1.0)
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, result_T[:3, :3].flatten())
        joints = ik.solve(result_T[:3, 3], target_quat, home.copy())
        max_change = np.max(np.abs(joints - home))

        assert max_change < 0.5, (
            f"Home pose IK diverged: 5cm delta caused {np.degrees(max_change):.1f}° "
            f"joint change (expected < 30°). Home pose may be near singularity."
        )


class TestTeleoperateFlow:
    """Bug 2: teleoperate() 不应阻塞等待键盘 start 信号。"""

    def test_teleoperate_disables_keyboard_trigger(self):
        """teleoperate() 应设置 use_keyboard=False，使管线直接进入控制循环。"""
        from unittest.mock import patch

        from sim_teleop.cli import teleoperate

        captured_cfg = {}

        def fake_run_pipeline(cfg):
            captured_cfg["use_keyboard"] = cfg.use_keyboard
            captured_cfg["record_dataset"] = cfg.record_dataset

        with patch("sim_teleop.cli._run_pipeline", side_effect=fake_run_pipeline):
            with patch("sim_teleop.cli._init_logging"):
                teleoperate()

        assert captured_cfg["record_dataset"] is False
        assert captured_cfg["use_keyboard"] is False, (
            "teleoperate() 应默认 use_keyboard=False，否则 sim_record 会阻塞"
            "等待键盘 start 信号，机械臂不动"
        )
