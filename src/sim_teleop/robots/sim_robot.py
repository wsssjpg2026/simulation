"""SimRobot — LeRobot Robot 适配器（MuJoCo 仿真被控端）。

实现 LeRobot Robot 接口。connect() 加载 MuJoCo 模型、创建 IK Solver、
启动后台仿真线程。send_action(ΔT) 接收笛卡尔增量，内部计算
Result + IK → 关节角度，返回关节角度（ADR-0001, ADR-0002）。

切换机械臂品牌只需改 MJCF 路径和 IK Solver 配置，Teleop 完全不动。
"""

from __future__ import annotations

import logging
from pathlib import Path

import mujoco
import numpy as np

from sim_teleop.ik.base import IKSolver
from sim_teleop.ik.dls import DLSIKSolver
from sim_teleop.math.transforms import compute_result, pose_to_matrix
from sim_teleop.sim.sim_thread import SimThread

logger = logging.getLogger(__name__)


class SimRobot:
    """MuJoCo 仿真机器人适配器。

    实现 LeRobot Robot 接口。模型在 connect() 中加载。

    Args:
        mjcf_path: MJCF 模型文件路径
        joint_names: 关节名称列表（顺序 = qpos 顺序；None 时从模型自动检测）
        site_name: TCP site 名称
        ik_solver: IK 求解器（None 时在 connect() 中自动创建 DLSIKSolver）
        scale: 运动缩放因子（ADR-0002 中的 s）
        r_adjust_rpy: 坐标系对齐旋转 [roll, pitch, yaw]（rad）
        sim_freq: 仿真线程频率（Hz）
    """

    name = "sim_robot"

    def __init__(
        self,
        mjcf_path: str | Path,
        joint_names: list[str] | None = None,
        site_name: str = "tcp",
        ik_solver: IKSolver | None = None,
        scale: float = 1.0,
        r_adjust_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sim_freq: float = 500.0,
    ):
        self._mjcf_path = str(mjcf_path)
        self._joint_names = joint_names
        self._site_name = site_name
        self._ik_solver_arg = ik_solver
        self._scale = scale
        self._r_adjust_rpy = np.array(r_adjust_rpy)
        self._sim_freq = sim_freq

        self._model: mujoco.MjModel | None = None
        self._site_id: int | None = None
        self._qpos_adr: list[int] | None = None
        self._r_adjust: np.ndarray | None = None
        self._ik_solver: IKSolver | None = None
        self._sim_thread: SimThread | None = None
        self._connected = False
        self._T_zero: np.ndarray | None = None

    # ── LeRobot Robot 接口 ────────────────────────────────────────

    @property
    def observation_features(self) -> dict:
        return {f"{name}.pos": float for name in self._joint_names}

    @property
    def action_features(self) -> dict:
        return {f"{name}.pos": float for name in self._joint_names}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self._model = mujoco.MjModel.from_xml_path(self._mjcf_path)
        self._site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, self._site_name)
        self._r_adjust = pose_to_matrix(np.zeros(3), self._r_adjust_rpy)

        if self._joint_names is None:
            self._joint_names = [self._model.joint(i).name for i in range(self._model.njnt)]

        joint_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self._joint_names
        ]
        self._qpos_adr = [self._model.jnt_qposadr[jid] for jid in joint_ids]

        if self._ik_solver_arg is not None:
            self._ik_solver = self._ik_solver_arg
        else:
            self._ik_solver = DLSIKSolver(self._model, site_name=self._site_name)

        self._sim_thread = SimThread(self._model, sim_freq=self._sim_freq)
        self._sim_thread.start()
        self._connected = True
        logger.info("SimRobot connected. Model: %s", self._mjcf_path)

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def disconnect(self) -> None:
        if self._sim_thread is not None:
            self._sim_thread.stop()
            self._sim_thread = None
        self._connected = False
        logger.info("SimRobot disconnected.")

    def get_observation(self) -> dict[str, float]:
        """返回当前关节状态（原子快照）。"""
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")
        snap = self._sim_thread.get_snapshot()
        obs = {}
        for name, adr in zip(self._joint_names, self._qpos_adr):
            obs[f"{name}.pos"] = float(snap.qpos[adr])
        return obs

    def send_action(self, action: dict) -> dict[str, float]:
        """接收 ΔT，内部完成 Result + IK → 关节角度，返回关节角度。

        action 格式（来自 PikaSenseTeleoperator）：
            {"delta_pos": (3,), "delta_quat": (4,), "gripper": float}

        返回值（写入数据集）：
            {"joint1.pos": float, "joint2.pos": float, ...}
        """
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")

        delta_pos = action["delta_pos"]
        delta_quat = action["delta_quat"]

        delta_T = np.eye(4)
        delta_T[:3, 3] = delta_pos
        delta_mat = np.zeros(9)
        mujoco.mju_quat2Mat(delta_mat, delta_quat)
        delta_T[:3, :3] = delta_mat.reshape(3, 3)

        if self._T_zero is None:
            self.reset_reference()

        result_T = compute_result(self._T_zero, delta_T, self._r_adjust, self._scale)
        target_pos = result_T[:3, 3].copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, result_T[:3, :3].flatten())

        snap = self._sim_thread.get_snapshot()
        current_qpos = np.array([snap.qpos[adr] for adr in self._qpos_adr])

        joint_angles = self._ik_solver.solve(target_pos, target_quat, current_qpos)
        self._sim_thread.set_target_qpos(self._full_qpos_from_joints(joint_angles))

        return {f"{name}.pos": float(angle) for name, angle in zip(self._joint_names, joint_angles)}

    # ── 增量控制辅助 ──────────────────────────────────────────────

    def reset_reference(self) -> None:
        """锁定当前 TCP 位姿为 T_zero（episode 开始时调用，ADR-0002）。"""
        data = mujoco.MjData(self._model)
        if self._sim_thread is not None:
            snap = self._sim_thread.get_snapshot()
            data.qpos[:] = snap.qpos

        mujoco.mj_forward(self._model, data)
        self._T_zero = np.eye(4)
        self._T_zero[:3, 3] = data.site_xpos[self._site_id]
        self._T_zero[:3, :3] = data.site_xmat[self._site_id].reshape(3, 3)
        logger.debug("T_zero locked at TCP pos=%s", self._T_zero[:3, 3])

    # ── 内部工具 ──────────────────────────────────────────────────

    def _full_qpos_from_joints(self, joint_angles: np.ndarray) -> np.ndarray:
        """将关节角度列表转换为完整 qpos 向量。"""
        full = self._model.qpos0.copy()
        for adr, angle in zip(self._qpos_adr, joint_angles):
            full[adr] = angle
        return full
