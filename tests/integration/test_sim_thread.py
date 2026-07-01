"""SimThread 集成测试。

验证后台线程生命周期、原子快照、set_target 响应。
使用真实线程和 MuJoCo 物理仿真，属集成级测试。
"""

import time

import mujoco
import numpy as np
import pytest

from sim_teleop.cameras.injector import CameraConfig
from sim_teleop.sim.renderer import CameraRenderer
from sim_teleop.sim.sim_thread import SimThread
from tests.helpers import TEST_ARM_XML, make_model_with_cameras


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
    model = make_model_with_cameras(cam_configs)
    renderer = CameraRenderer(model, cam_configs, sim_freq=500.0)
    sim = SimThread(model, sim_freq=500.0, renderer=renderer)
    sim.start()
    yield sim
    sim.stop()
    renderer.close()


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
    def test_frozen_step_count_is_always_render_step(self, sim_with_cameras):
        """冻结的 step_count 始终是渲染步（17 的倍数），证明 qpos+images 冻结在渲染步。

        sim_freq=500, fps=30 → render_every_n=17。如果冻结机制正确，
        snap.step_count 只在渲染步更新，所有快照的 step_count 都是 17 的倍数。
        如果取实时值（错误实现），step_count 会是任意整数，多数不是 17 的倍数。
        """
        time.sleep(0.2)
        render_every_n = 17  # round(500 / 30)

        step_counts = []
        for _ in range(20):
            time.sleep(0.005)
            snap = sim_with_cameras.get_snapshot()
            step_counts.append(snap.step_count)

        # 所有 step_count 必须是渲染步（17 的倍数）
        non_render = [s for s in step_counts if s % render_every_n != 0]
        assert not non_render, (
            f"step_count {non_render} 不是渲染步({render_every_n}的倍数)"
            "——冻结机制可能未生效"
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


# ── reset_state 测试 (Issue 005) ──────────────────────────────────────


@pytest.mark.integration
class TestResetState:
    def test_reset_qpos_reflected_in_snapshot(self, sim_thread):
        """reset_state 写入的 qpos 立即反映在快照中。"""
        new_qpos = np.array([0.1, -0.2, 0.3, -0.1, 0.05, -0.05])
        sim_thread.reset_state(new_qpos)
        snap = sim_thread.get_snapshot()
        np.testing.assert_allclose(snap.qpos, new_qpos, atol=1e-6)

    def test_reset_zeros_qvel_by_default(self, sim_thread):
        """reset_state 不提供 qvel 时归零。"""
        sim_thread.set_target_qpos(np.array([0.0, 0.3, 0.3, 0.0, 0.0, 0.0]))
        time.sleep(0.1)

        sim_thread.reset_state(sim_thread.model.qpos0)
        snap = sim_thread.get_snapshot()
        np.testing.assert_allclose(snap.qvel, 0.0, atol=1e-6)

    def test_reset_holds_position(self, sim_thread):
        """reset_state 后臂保持在新位置附近，不立即漂移（控制目标已同步）。"""
        new_qpos = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        sim_thread.reset_state(new_qpos)
        time.sleep(0.05)

        snap = sim_thread.get_snapshot()
        np.testing.assert_allclose(snap.qpos, new_qpos, atol=0.05)


@pytest.mark.integration
class TestCtrlMappingWithFreeJoints:
    """当模型含 free joint 物体时（nq > nu），ctrl 映射仍正确。"""

    @pytest.fixture
    def sim_with_object(self):
        xml = """
        <mujoco>
          <option gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="ground" type="plane" size="2 2 0.001"/>
            <body name="arm" pos="0 0 0.5">
              <joint name="j1" type="hinge" axis="0 0 1"
                     range="-3.14 3.14" armature="0.1" damping="0.1"/>
              <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.02" mass="0.5"/>
            </body>
            <body name="cube" pos="0.3 0 0.85">
              <joint type="free"/>
              <geom type="box" size="0.04 0.04 0.04" mass="0.1"/>
            </body>
          </worldbody>
          <actuator>
            <position name="a1" joint="j1" kp="200" kv="20"/>
          </actuator>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        sim = SimThread(model, sim_freq=500.0)
        sim.start()
        yield sim
        sim.stop()

    def test_nq_greater_than_nu(self, sim_with_object):
        """hinge(1) + free(7) = 8 DOF, 但只有 1 actuator。"""
        assert sim_with_object.model.nq == 8
        assert sim_with_object.model.nu == 1

    def test_sim_advances_with_free_joint_model(self, sim_with_object):
        """nq > nu 时仿真线程正常运行并推进 step_count。"""
        snap1 = sim_with_object.get_snapshot()
        time.sleep(0.1)
        snap2 = sim_with_object.get_snapshot()
        assert snap2.qpos.shape == (8,)
        assert snap2.step_count > snap1.step_count, "sim thread did not advance"

    def test_set_target_moves_arm_only(self, sim_with_object):
        """set_target_qpos 只影响 actuated joint，不碰 free joint DOF。

        验证 ctrl 正确映射：目标写入后 arm joint 移动（不保持初始零位）。
        free joint DOF 不被 actuator 驱动（受重力影响但非 ctrl 直接控制）。
        """
        target = np.zeros(8)
        target[0] = 1.0  # arm joint 目标
        sim_with_object.set_target_qpos(target)
        time.sleep(1.0)

        snap = sim_with_object.get_snapshot()
        # arm joint 应从 0 移动到非零值（PD 控制器正在驱动它）
        assert abs(snap.qpos[0]) > 0.01, "arm joint 未响应 ctrl 目标"
        # ctrl 值应正确映射到 actuator（不是 free joint DOF）
        assert sim_with_object.data.ctrl[0] == pytest.approx(1.0, abs=1e-6)

    def test_reset_state_with_free_joint(self, sim_with_object):
        """reset_state 能重置 free joint 物体位置。"""
        model = sim_with_object.model
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube")
        adr = model.jnt_qposadr[jid]

        displaced = model.qpos0.copy()
        displaced[adr:adr + 3] = [0.5, 0.5, 0.3]

        sim_with_object.reset_state(displaced)
        snap = sim_with_object.get_snapshot()
        np.testing.assert_allclose(snap.qpos[adr:adr + 3], [0.5, 0.5, 0.3], atol=1e-6)
