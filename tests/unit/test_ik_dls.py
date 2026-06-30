"""DLS IK Solver 单元测试。

验证策略：给定一个已知笛卡尔目标位姿，IK 解算后用正运动学验证
能回到目标位姿，位置误差 < 1mm（PRD 要求）。
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.ik.base import IKSolver
from sim_teleop.ik.dls import DLSIKSolver

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def arm_model():
    """加载测试机械臂模型。"""
    return mujoco.MjModel.from_xml_path(TEST_ARM_XML)


@pytest.fixture
def arm_data(arm_model):
    return mujoco.MjData(arm_model)


@pytest.fixture
def solver(arm_model):
    """创建 DLS solver，绑定测试机械臂。"""
    return DLSIKSolver(arm_model, site_name="tcp")


class TestDLSInterface:
    def test_is_iksolver(self, solver):
        assert isinstance(solver, IKSolver)

    def test_n_joints(self, solver):
        assert solver.n_joints == 6


class TestDLSPrecision:
    """核心测试：IK 解算后用 FK 验证能回到目标。"""

    def test_reach_home_position(self, solver, arm_model, arm_data):
        """目标 = 当前位置（零位姿），解算后 FK 应在同一位置。"""
        mujoco.mj_forward(arm_model, arm_data)
        tcp_id = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        target_pos = arm_data.site_xpos[tcp_id].copy()
        target_mat = arm_data.site_xmat[tcp_id].reshape(3, 3).copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, target_mat.flatten())

        qpos = solver.solve(target_pos, target_quat, np.zeros(6))

        # FK 验证
        arm_data.qpos[:] = qpos
        mujoco.mj_forward(arm_model, arm_data)
        actual_pos = arm_data.site_xpos[tcp_id]
        pos_error = np.linalg.norm(actual_pos - target_pos)
        assert pos_error < 1e-3, f"位置误差 {pos_error:.6f}m 超过 1mm"

    def test_reach_nearby_target(self, solver, arm_model, arm_data):
        """从微弯位姿出发，目标偏离 2cm，IK 应精确到达。"""
        tcp_id = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

        # 从微弯位姿出发（非奇异全展位姿）
        seed_qpos = np.array([0.0, 0.3, -0.5, 0.0, 0.0, 0.0])
        arm_data.qpos[:] = seed_qpos
        mujoco.mj_forward(arm_model, arm_data)

        # 目标 = 当前 TCP 偏移 2cm
        target_pos = arm_data.site_xpos[tcp_id].copy() + np.array([0.02, 0.01, 0.0])
        target_mat = arm_data.site_xmat[tcp_id].reshape(3, 3).copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, target_mat.flatten())

        qpos = solver.solve(target_pos, target_quat, seed_qpos)

        # FK 验证
        arm_data.qpos[:] = qpos
        mujoco.mj_forward(arm_model, arm_data)
        actual_pos = arm_data.site_xpos[tcp_id]
        pos_error = np.linalg.norm(actual_pos - target_pos)
        assert pos_error < 1e-3, f"位置误差 {pos_error:.6f}m 超过 1mm"

    def test_reach_bent_target(self, solver, arm_model, arm_data):
        """目标在较远的可达位置，IK 仍应精确到达。"""
        tcp_id = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

        # 先放在一个弯曲位姿，计算该处的 TCP 位姿作为目标
        seed_qpos = np.array([0.0, 0.4, -0.6, 0.3, -0.2, 0.1])
        arm_data.qpos[:] = seed_qpos
        mujoco.mj_forward(arm_model, arm_data)
        target_pos = arm_data.site_xpos[tcp_id].copy()
        target_mat = arm_data.site_xmat[tcp_id].reshape(3, 3).copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, target_mat.flatten())

        # 从一个不同起始位姿求解
        start_qpos = np.array([0.1, 0.3, -0.4, 0.1, -0.1, 0.0])
        qpos = solver.solve(target_pos, target_quat, start_qpos)

        # FK 验证
        arm_data.qpos[:] = qpos
        mujoco.mj_forward(arm_model, arm_data)
        actual_pos = arm_data.site_xpos[tcp_id]
        pos_error = np.linalg.norm(actual_pos - target_pos)
        assert pos_error < 1e-3, f"位置误差 {pos_error:.6f}m 超过 1mm"

    def test_convergence_in_few_iterations(self, solver, arm_model, arm_data):
        """验证 DLS 在 5 次迭代内收敛到 < 1mm（PRD 要求 2-5 次）。"""
        tcp_id = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

        # 从微弯位姿出发，目标偏离 1cm（小位移应快速收敛）
        seed_qpos = np.array([0.0, 0.3, -0.5, 0.0, 0.0, 0.0])
        arm_data.qpos[:] = seed_qpos
        mujoco.mj_forward(arm_model, arm_data)
        target_pos = arm_data.site_xpos[tcp_id].copy() + np.array([0.01, 0.005, 0.0])
        target_mat = arm_data.site_xmat[tcp_id].reshape(3, 3).copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, target_mat.flatten())

        qpos, n_iters = solver.solve_with_info(target_pos, target_quat, seed_qpos)

        assert n_iters <= 5, f"迭代次数 {n_iters} 超过 PRD 目标 2-5 次"
        arm_data.qpos[:] = qpos
        mujoco.mj_forward(arm_model, arm_data)
        pos_error = np.linalg.norm(arm_data.site_xpos[tcp_id] - target_pos)
        assert pos_error < 1e-3, f"位置误差 {pos_error:.6f}m"
