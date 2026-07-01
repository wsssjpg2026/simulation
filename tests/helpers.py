"""共享测试辅助函数。

供 unit 和 integration 测试导入的纯函数（非 pytest fixture）。
pytest fixture 放在 conftest.py 中。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from sim_teleop.cameras.injector import CameraConfig, inject_cameras

TEST_ARM_XML = str(Path(__file__).parent / "assets" / "test_arm_6dof.xml")


def make_model_with_cameras(cameras: list[CameraConfig]) -> mujoco.MjModel:
    """从 test_arm_6dof.xml 注入相机后编译返回 MjModel。"""
    tree = ET.parse(TEST_ARM_XML)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    inject_cameras(wb, cameras)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
