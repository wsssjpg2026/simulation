"""cameras/injector.py 单元测试。

验证声明式相机配置解析和 MJCF camera 元素注入：
- wrist 相机注入到指定 body 的子元素
- fixed 相机注入到 worldbody 的子元素
- 编译后 MuJoCo 模型中有正确数量的 camera
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from sim_teleop.cameras.injector import CameraConfig, inject_cameras

TEST_ARM = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _make_worldbody_with_arm() -> ET.Element:
    """从 test_arm_6dof.xml 提取 worldbody 子树。"""
    tree = ET.parse(TEST_ARM)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    return wb


class TestCameraConfigParsing:
    def test_from_dict_wrist(self):
        cfg = CameraConfig.from_dict("left_wrist", {
            "mount_type": "wrist",
            "mount_body": "link_6_l",
            "width": 640,
            "height": 480,
            "fps": 30,
        })
        assert cfg.name == "left_wrist"
        assert cfg.mount_type == "wrist"
        assert cfg.mount_body == "link_6_l"
        assert cfg.width == 640
        assert cfg.height == 480

    def test_from_dict_fixed_with_pos_quat(self):
        cfg = CameraConfig.from_dict("external", {
            "mount_type": "fixed",
            "pos": [0.5, 0.0, 1.5],
            "quat": [0.7071, 0.7071, 0.0, 0.0],
        })
        assert cfg.mount_type == "fixed"
        assert cfg.pos == [0.5, 0.0, 1.5]
        assert cfg.quat == [0.7071, 0.7071, 0.0, 0.0]

    def test_from_dict_defaults(self):
        cfg = CameraConfig.from_dict("cam0", {})
        assert cfg.mount_type == "fixed"
        assert cfg.width == 640
        assert cfg.height == 480
        assert cfg.fps == 30.0

    def test_list_from_dict(self):
        configs = CameraConfig.list_from_dict({
            "left": {"mount_type": "wrist", "mount_body": "hand"},
            "right": {"mount_type": "wrist", "mount_body": "hand"},
            "external": {"mount_type": "fixed", "pos": [1, 0, 1]},
        })
        assert len(configs) == 3
        assert configs[0].name == "left"
        assert configs[2].name == "external"


class TestWristCameraInjection:
    def test_camera_is_child_of_body(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(name="wrist_cam", mount_type="wrist", mount_body="hand")
        inject_cameras(wb, [cam])

        hand = None
        for body in wb.iter("body"):
            if body.get("name") == "hand":
                hand = body
                break
        assert hand is not None
        cam_els = hand.findall("camera")
        assert len(cam_els) == 1
        assert cam_els[0].get("name") == "wrist_cam"

    def test_camera_not_in_worldbody_directly(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(name="wrist_cam", mount_type="wrist", mount_body="hand")
        inject_cameras(wb, [cam])

        worldbody_cams = wb.findall("camera")
        assert len(worldbody_cams) == 0

    def test_multiple_wrist_cameras(self):
        wb = _make_worldbody_with_arm()
        cams = [
            CameraConfig(name="cam_l", mount_type="wrist", mount_body="hand"),
            CameraConfig(name="cam_r", mount_type="wrist", mount_body="hand"),
        ]
        inject_cameras(wb, cams)

        hand = None
        for body in wb.iter("body"):
            if body.get("name") == "hand":
                hand = body
                break
        assert len(hand.findall("camera")) == 2

    def test_wrist_camera_position_set(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(
            name="wrist_cam",
            mount_type="wrist",
            mount_body="hand",
            pos=[0.01, 0.02, 0.03],
        )
        inject_cameras(wb, [cam])

        hand = None
        for body in wb.iter("body"):
            if body.get("name") == "hand":
                hand = body
                break
        cam_el = hand.find("camera")
        assert cam_el.get("pos") == "0.01 0.02 0.03"


class TestFixedCameraInjection:
    def test_fixed_camera_in_worldbody(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(
            name="external",
            mount_type="fixed",
            pos=[0.5, 0.0, 1.5],
            quat=[0.7071, 0.7071, 0.0, 0.0],
        )
        inject_cameras(wb, [cam])

        cam_els = wb.findall("camera")
        assert len(cam_els) == 1
        assert cam_els[0].get("name") == "external"
        assert cam_els[0].get("pos") == "0.5 0.0 1.5"


class TestMissingMountBody:
    def test_missing_body_logs_and_skips(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(name="bad", mount_type="wrist", mount_body="nonexistent")
        inject_cameras(wb, [cam])

        assert wb.findall("camera") == []
        for body in wb.iter("body"):
            assert body.findall("camera") == []


class TestCustomMountType:
    def test_custom_mounts_to_worldbody(self):
        wb = _make_worldbody_with_arm()
        cam = CameraConfig(name="custom_cam", mount_type="custom", pos=[0.3, 0.0, 1.0])
        inject_cameras(wb, [cam])

        cam_els = wb.findall("camera")
        assert len(cam_els) == 1
        assert cam_els[0].get("name") == "custom_cam"

    def test_custom_camera_in_compiled_model(self):
        tree = ET.parse(TEST_ARM)
        root = tree.getroot()
        wb = root.find("worldbody")

        cam = CameraConfig(name="custom_cam", mount_type="custom", pos=[0.5, 0.0, 1.0])
        inject_cameras(wb, [cam])

        xml_str = ET.tostring(root, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml_str)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "custom_cam")
        assert cam_id >= 0


class TestCompiledModel:
    """验证注入的相机元素在编译后的 MuJoCo 模型中可找到。"""

    def test_wrist_camera_in_compiled_model(self):
        tree = ET.parse(TEST_ARM)
        root = tree.getroot()
        wb = root.find("worldbody")

        cam = CameraConfig(name="wrist_cam", mount_type="wrist", mount_body="hand")
        inject_cameras(wb, [cam])

        xml_str = ET.tostring(root, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml_str)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        assert cam_id >= 0

    def test_fixed_camera_in_compiled_model(self):
        tree = ET.parse(TEST_ARM)
        root = tree.getroot()
        wb = root.find("worldbody")

        cam = CameraConfig(name="ext", mount_type="fixed", pos=[1.0, 0.0, 1.0])
        inject_cameras(wb, [cam])

        xml_str = ET.tostring(root, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml_str)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ext")
        assert cam_id >= 0

    def test_three_cameras_in_compiled_model(self):
        tree = ET.parse(TEST_ARM)
        root = tree.getroot()
        wb = root.find("worldbody")

        cams = [
            CameraConfig(name="left_wrist", mount_type="wrist", mount_body="hand"),
            CameraConfig(name="right_wrist", mount_type="wrist", mount_body="hand"),
            CameraConfig(name="external", mount_type="fixed", pos=[0.5, 0.0, 1.5]),
        ]
        inject_cameras(wb, cams)

        xml_str = ET.tostring(root, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml_str)
        # 原始 MJCF 没有相机，注入 3 个后 ncam 应为 3
        assert model.ncam == 3
        for name in ("left_wrist", "right_wrist", "external"):
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            assert cam_id >= 0, f"Camera '{name}' not found in compiled model"
