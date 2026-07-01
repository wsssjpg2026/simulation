"""CameraRenderer 纯逻辑单元测试（无 GL 渲染）。

验证降频计算和 should_render 逻辑，不需要 EGL 上下文。
CameraRenderer 的构造和 should_render/shapes 属性不触发 GL，
只有 render_all 才需要 GL。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from sim_teleop.cameras.injector import CameraConfig, inject_cameras
from sim_teleop.sim.renderer import CameraRenderer

TEST_ARM = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _make_model_with_cameras(cameras: list[CameraConfig]) -> mujoco.MjModel:
    tree = ET.parse(TEST_ARM)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    inject_cameras(wb, cameras)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class TestShouldRenderSingleCamera:
    """单相机降频逻辑。"""

    def test_renders_at_step_zero(self):
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=30),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=30)], sim_freq=500.0)
        assert renderer.should_render(0) is True

    def test_renders_at_render_interval(self):
        """sim_freq=500, fps=30 → render_every_n = round(500/30) = 17。"""
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=30),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=30)], sim_freq=500.0)
        assert renderer.should_render(17) is True
        assert renderer.should_render(34) is True

    def test_skips_between_intervals(self):
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=30),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=30)], sim_freq=500.0)
        assert renderer.should_render(1) is False
        assert renderer.should_render(16) is False
        assert renderer.should_render(18) is False

    def test_fps_equal_to_sim_freq_renders_every_step(self):
        """fps=500, sim_freq=500 → render_every_n=1, 每步都渲染。"""
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=500),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=500)], sim_freq=500.0)
        for step in range(5):
            assert renderer.should_render(step) is True


class TestShouldRenderMultipleCameras:
    """多相机降频：任一相机到期即渲染。"""

    def test_triggers_when_any_camera_due(self):
        """cam_a (fps=30 → every 17), cam_b (fps=10 → every 50)。"""
        configs = [
            CameraConfig(name="cam_a", mount_type="fixed", fps=30),
            CameraConfig(name="cam_b", mount_type="fixed", fps=10),
        ]
        model = _make_model_with_cameras(configs)
        renderer = CameraRenderer(model, configs, sim_freq=500.0)

        # step 17: cam_a 到期 (17%17==0), cam_b 未到期 (17%50≠0)
        assert renderer.should_render(17) is True
        # step 50: cam_b 到期 (50%50==0), cam_a 未到期 (50%17≠0)
        assert renderer.should_render(50) is True

    def test_skips_when_none_due(self):
        configs = [
            CameraConfig(name="cam_a", mount_type="fixed", fps=30),
            CameraConfig(name="cam_b", mount_type="fixed", fps=10),
        ]
        model = _make_model_with_cameras(configs)
        renderer = CameraRenderer(model, configs, sim_freq=500.0)

        assert renderer.should_render(3) is False
        assert renderer.should_render(49) is False


class TestShapes:
    def test_shapes_from_configs(self):
        configs = [
            CameraConfig(name="cam_a", mount_type="fixed", width=640, height=480),
            CameraConfig(name="cam_b", mount_type="fixed", width=1280, height=720),
        ]
        model = _make_model_with_cameras(configs)
        renderer = CameraRenderer(model, configs, sim_freq=500.0)

        assert renderer.shapes["cam_a"] == (480, 640, 3)
        assert renderer.shapes["cam_b"] == (720, 1280, 3)

    def test_shapes_empty_when_no_cameras(self):
        model = _make_model_with_cameras([])
        renderer = CameraRenderer(model, [], sim_freq=500.0)
        assert renderer.shapes == {}


class TestRenderEveryNComputation:
    """验证 sim_freq / fps → render_every_n 计算的正确性。"""

    def test_high_fps_low_interval(self):
        """fps=100, sim_freq=500 → every_n=5。"""
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=100),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=100)], sim_freq=500.0)
        assert renderer.should_render(5) is True
        assert renderer.should_render(10) is True
        assert renderer.should_render(3) is False

    def test_fps_exceeds_sim_freq_clamped_to_1(self):
        """fps=1000, sim_freq=500 → every_n=max(1, round(0.5))=1。"""
        model = _make_model_with_cameras([
            CameraConfig(name="cam", mount_type="fixed", fps=1000),
        ])
        renderer = CameraRenderer(model, [CameraConfig(name="cam", fps=1000)], sim_freq=500.0)
        for step in range(3):
            assert renderer.should_render(step) is True
