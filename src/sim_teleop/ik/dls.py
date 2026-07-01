"""DLS (Damped Least Squares) 逆运动学求解器。

用 mj_jacSite 算 Jacobian，迭代修正关节角度直到收敛。
算法：dq = J^T (J J^T + λ²I)^{-1} * (W·dx)
其中 W 是对角权重矩阵（旋转误差乘以 rot_weight 降权）。
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from sim_teleop.ik.base import IKSolver

logger = logging.getLogger(__name__)


class DLSIKSolver(IKSolver):
    """Damped Least Squares IK 求解器。

    通过迭代修正关节角度，使 TCP site 的笛卡尔位姿逼近目标。

    Args:
        model: MuJoCo MjModel
        site_name: TCP site 名称
        damping: 阻尼系数 λ（越大越稳定，越小越快）
        max_iters: 最大迭代次数
        pos_tol: 位置收敛阈值（m）
        rot_tol: 旋转收敛阈值（rad）
        rot_weight: 旋转误差相对于位置误差的权重（<1 优先位置）
        joint_names: 求解器控制的关节名列表。None 时使用模型全部关节
                    （向后兼容）。场景含 free joint 物体时必须指定，
                     否则 qpos 形状不匹配。
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "tcp",
        damping: float = 0.05,
        max_iters: int = 20,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        rot_weight: float = 0.1,
        joint_names: list[str] | None = None,
    ):
        self._model = model
        self._damping = damping
        self._max_iters = max_iters
        self._pos_tol = pos_tol
        self._rot_tol = rot_tol
        self._rot_weight = rot_weight
        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)

        if joint_names is not None:
            jids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in joint_names
            ]
            self._qpos_adr = np.array(
                [model.jnt_qposadr[jid] for jid in jids]
            )
            self._dof_adr = np.array(
                [model.jnt_dofadr[jid] for jid in jids]
            )
            self._n_joints = len(joint_names)
        else:
            self._qpos_adr = np.arange(model.nq)
            self._dof_adr = np.arange(model.nv)
            self._n_joints = model.nq
        self._nv = model.nv

    @property
    def n_joints(self) -> int:
        return self._n_joints

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        current_qpos: np.ndarray,
    ) -> np.ndarray:
        """求解 IK，返回关节角度。"""
        qpos, _ = self.solve_with_info(target_pos, target_quat, current_qpos)
        return qpos

    def solve_with_info(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        current_qpos: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """求解 IK，返回 (关节角度, 迭代次数)。"""
        data = mujoco.MjData(self._model)
        qpos = current_qpos.copy()

        target_mat = np.zeros(9)
        mujoco.mju_quat2Mat(target_mat, target_quat)
        target_mat = target_mat.reshape(3, 3)

        jacp_full = np.zeros((3, self._nv))
        jacr_full = np.zeros((3, self._nv))

        for iteration in range(self._max_iters):
            data.qpos[:] = self._model.qpos0.copy()
            data.qpos[self._qpos_adr] = qpos
            mujoco.mj_forward(self._model, data)

            cur_pos = data.site_xpos[self._site_id]
            cur_mat = data.site_xmat[self._site_id].reshape(3, 3)

            pos_err = target_pos - cur_pos

            rot_err_mat = target_mat @ cur_mat.T
            rot_err_quat = np.zeros(4)
            mujoco.mju_mat2Quat(rot_err_quat, rot_err_mat.flatten())
            if rot_err_quat[0] < 0:
                rot_err_quat = -rot_err_quat
            rot_err = np.zeros(3)
            mujoco.mju_quat2Vel(rot_err, rot_err_quat, 1.0)

            pos_norm = np.linalg.norm(pos_err)
            rot_norm = np.linalg.norm(rot_err)

            if pos_norm < self._pos_tol and rot_norm < self._rot_tol:
                logger.debug("DLS converged at iteration %d", iteration)
                return qpos, iteration

            err = np.concatenate([pos_err, rot_err * self._rot_weight])

            mujoco.mj_jacSite(self._model, data, jacp_full, jacr_full, self._site_id)
            jacp = jacp_full[:, self._dof_adr]
            jacr = jacr_full[:, self._dof_adr]
            J = np.vstack([jacp, jacr])

            damping_mat = self._damping ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(J @ J.T + damping_mat, err)
            qpos = qpos + dq

        logger.debug(
            "DLS reached max_iters (%d), pos_err=%.6f, rot_err=%.6f",
            self._max_iters,
            pos_norm,
            rot_norm,
        )
        return qpos, self._max_iters
