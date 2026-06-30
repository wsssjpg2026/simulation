"""SimThread 集成测试。

验证后台线程生命周期、原子快照、set_target 响应。
使用真实线程和 MuJoCo 物理仿真，属集成级测试。
"""

import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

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
