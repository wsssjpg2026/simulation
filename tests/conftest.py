"""共享 pytest fixtures。"""

from __future__ import annotations

import os

# 必须在 mujoco 导入前设置 EGL 后端，否则渲染初始化会选择 GLX 并失败
os.environ.setdefault("MUJOCO_GL", "egl")

import xml.etree.ElementTree as ET  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from sim_teleop.cameras.injector import CameraConfig, inject_cameras  # noqa: E402
from sim_teleop.pose.mock_source import MockPoseSource  # noqa: E402

TEST_ARM_XML = str(Path(__file__).parent / "assets" / "test_arm_6dof.xml")


def make_model_with_cameras(cameras: list[CameraConfig]) -> mujoco.MjModel:
    """从 test_arm_6dof.xml 注入相机后编译返回 MjModel。

    共享辅助函数，供 unit 和 integration 测试使用。
    """
    tree = ET.parse(TEST_ARM_XML)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    inject_cameras(wb, cameras)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _make_mock_trajectory(n_frames=20):
    """生成一个预录位姿轨迹列表。

    每帧是 ((position, rotation), gripper) 格式，
    position 是 xyz (3,)，rotation 是四元数 [w,x,y,z] (4,)。
    """
    traj = []
    for i in range(n_frames):
        t = i / n_frames
        pos = np.array([0.3 * t, 0.1 * t, 0.2])
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        gripper = 0.5 + 0.3 * np.sin(t * 6.28)
        traj.append(((pos, rot), gripper))
    return traj


@pytest.fixture
def mock_pose_source():
    """返回一个已连接的 MockPoseSource，带有 20 帧预录轨迹。"""
    source = MockPoseSource(_make_mock_trajectory(20))
    source.connect()
    return source
