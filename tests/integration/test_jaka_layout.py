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
