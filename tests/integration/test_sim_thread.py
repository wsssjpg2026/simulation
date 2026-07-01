"""SimThread 集成测试。

验证后台线程生命周期、原子快照、set_target 响应。
使用真实线程和 MuJoCo 物理仿真，属集成级测试。
"""

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.cameras.injector import CameraConfig, inject_cameras
from sim_teleop.sim.renderer import CameraRenderer
from sim_teleop.sim.sim_thread import SimThread

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def sim_thread():
    """创建并启动 SimThread。"""
    model = mujoco.MjModel.from_xml_path(TEST_ARM_XML)
    sim = SimThread(model, sim_freq=500.0)
    sim.start()
    yield sim
    sim.stop()


@pytest.mark.integration
class TestLifecycle:
    def test_start_creates_thread(self, sim_thread):
        assert sim_thread._thread is not None
        assert sim_thread._thread.is_alive()

    def test_stop_joins_thread(self):
        model = mujoco.MjModel.from_xml_path(TEST_ARM_XML)
        sim = SimThread(model, sim_freq=500.0)
        sim.start()
        assert sim._thread.is_alive()
        sim.stop()
        assert sim._thread is None

    def test_start_idempotent(self, sim_thread):
        thread1 = sim_thread._thread
        sim_thread.start()
        assert sim_thread._thread is thread1


@pytest.mark.integration
class TestSnapshot:
    def test_snapshot_returns_qpos(self, sim_thread):
        snap = sim_thread.get_snapshot()
        assert snap.qpos.shape == (6,)
        assert isinstance(snap.timestamp, float)

    def test_snapshot_returns_qvel(self, sim_thread):
        snap = sim_thread.get_snapshot()
        assert snap.qvel.shape == (6,)

    def test_snapshot_is_copy(self, sim_thread):
        """快照返回的是拷贝，修改不影响内部状态。"""
        snap1 = sim_thread.get_snapshot()
        snap1.qpos[:] = 999.0
        snap2 = sim_thread.get_snapshot()
        assert not np.allclose(snap2.qpos, 999.0)


@pytest.mark.integration
class TestTargetResponse:
    def test_arm_moves_toward_target(self, sim_thread):
        """设置目标后，仿真步进使关节角度向目标靠近。"""
        target = np.array([0.0, 0.3, -0.3, 0.0, 0.0, 0.0])
        sim_thread.set_target_qpos(target)

        time.sleep(0.2)  # 让仿真跑 100+ 步

        snap = sim_thread.get_snapshot()
        movement = np.linalg.norm(snap.qpos - sim_thread.model.qpos0)
        assert movement > 0.01, f"关节角度未明显移动: movement={movement}"

    def test_target_achieved_approximately(self, sim_thread):
        """持续运行后关节角度接近目标（position actuator 收敛）。"""
        target = np.array([0.0, 0.2, -0.2, 0.0, 0.0, 0.0])
        sim_thread.set_target_qpos(target)

        time.sleep(2.0)  # 让仿真充分收敛

        snap = sim_thread.get_snapshot()
        error = np.linalg.norm(snap.qpos - target)
        assert error < 0.08, f"目标未收敛: error={error}"


# ── 相机同步渲染测试 (Issue 004) ──────────────────────────────────────


def _make_model_with_cameras(
    cameras: list[CameraConfig],
) -> mujoco.MjModel:
    """从 test_arm_6dof.xml 注入相机后编译返回 MjModel。"""
    tree = ET.parse(TEST_ARM_XML)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None
    inject_cameras(wb, cameras)
    xml_str = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml_str)


@pytest.fixture
def cam_configs():
    """两路相机配置（小分辨率以加速测试）。"""
    return [
        CameraConfig(name="wrist_cam", mount_type="wrist", mount_body="hand",
                     width=64, height=48, fps=30),
        CameraConfig(name="external", mount_type="fixed", pos=[0.5, 0.0, 1.0],
                     width=64, height=48, fps=30),
    ]


@pytest.fixture
def sim_with_cameras(cam_configs):
    """带相机的 SimThread。"""
    model = _make_model_with_cameras(cam_configs)
    renderer = CameraRenderer(model, cam_configs, sim_freq=500.0)
    sim = SimThread(model, sim_freq=500.0, renderer=renderer)
    sim.start()
    yield sim
    sim.stop()


@pytest.mark.integration
class TestSnapshotWithCameras:
    def test_snapshot_has_images_key(self, sim_with_cameras):
        snap = sim_with_cameras.get_snapshot()
        assert hasattr(snap, "images")
        assert isinstance(snap.images, dict)

    def test_snapshot_contains_camera_names(self, sim_with_cameras):
        time.sleep(0.1)
        snap = sim_with_cameras.get_snapshot()
        assert "wrist_cam" in snap.images
        assert "external" in snap.images

    def test_image_has_correct_shape(self, sim_with_cameras):
        time.sleep(0.1)
        snap = sim_with_cameras.get_snapshot()
        assert snap.images["wrist_cam"].shape == (48, 64, 3)
        assert snap.images["external"].shape == (48, 64, 3)

    def test_image_is_nonempty(self, sim_with_cameras):
        """渲染的图像不是全零（确实有渲染内容）。"""
        time.sleep(0.1)
        snap = sim_with_cameras.get_snapshot()
        assert snap.images["wrist_cam"].sum() > 0


@pytest.mark.integration
class TestTimeSynchronization:
    def test_frozen_qpos_matches_images_not_live(self, sim_with_cameras):
        """qpos 和图像严格来自同一渲染步，不是实时物理步（ADR-0004）。

        策略：移动机械臂后立即取两次快照（间隔极短）。如果 qpos 冻结对正确，
        则两次快照的 qpos 相同（都来自同一个渲染步），即使实时物理状态
        在两次调用之间已改变。如果 qpos 是实时值（错误的实现），则两次
        qpos 会不同。
        """
        time.sleep(0.2)
        # 移动到新位置，让 qpos 开始变化
        target = np.array([0.0, 0.3, -0.3, 0.0, 0.0, 0.0])
        sim_with_cameras.set_target_qpos(target)

        # 连续两次快照——间隔极短，渲染步尚未到来
        snap1 = sim_with_cameras.get_snapshot()
        snap2 = sim_with_cameras.get_snapshot()

        # qpos 应该是冻结值：两次相同（来自同一渲染步）
        assert np.allclose(snap1.qpos, snap2.qpos), (
            "两次连续快照的 qpos 不同——qpos 可能取了实时值而非冻结值"
        )

    def test_no_renderer_freezes_every_step(self, sim_thread):
        """无渲染器时，每步冻结 qpos（step_count 持续递增）。"""
        time.sleep(0.05)
        snap1 = sim_thread.get_snapshot()
        time.sleep(0.05)
        snap2 = sim_thread.get_snapshot()
        assert snap2.step_count > snap1.step_count

    def test_image_changes_with_arm_position(self, sim_with_cameras):
        """移动机械臂后，腕部相机图像发生变化（证明图像反映当前状态）。"""
        # 等待初始渲染
        time.sleep(0.1)
        snap1 = sim_with_cameras.get_snapshot()
        img1 = snap1.images["wrist_cam"].copy()

        # 移动到新位置
        target = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.0])
        sim_with_cameras.set_target_qpos(target)
        time.sleep(1.0)

        snap2 = sim_with_cameras.get_snapshot()
        img2 = snap2.images["wrist_cam"]

        # 关节角度变了
        assert not np.allclose(snap1.qpos, snap2.qpos)
        # 图像也变了（因为是腕部相机，随臂运动）
        diff = np.abs(img1.astype(float) - img2.astype(float)).sum()
        assert diff > 100, f"图像未随机械臂运动变化 (diff={diff})"

    def test_snapshot_images_are_copies(self, sim_with_cameras):
        """快照中的图像是拷贝，修改不影响内部状态。"""
        time.sleep(0.1)
        snap1 = sim_with_cameras.get_snapshot()
        if "wrist_cam" in snap1.images:
            snap1.images["wrist_cam"][:] = 0

        snap2 = sim_with_cameras.get_snapshot()
        assert snap2.images["wrist_cam"].sum() > 0


@pytest.mark.integration
class TestNoRenderer:
    def test_snapshot_without_renderer_has_empty_images(self, sim_thread):
        """没有渲染器时，快照 images 为空字典。"""
        snap = sim_thread.get_snapshot()
        assert snap.images == {}
