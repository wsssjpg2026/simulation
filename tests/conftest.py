"""共享 pytest fixtures。"""

from __future__ import annotations

import os

# 必须在 mujoco 导入前设置 EGL 后端，否则渲染初始化会选择 GLX 并失败
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from sim_teleop.pose.mock_source import MockPoseSource  # noqa: E402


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
