"""SimRobot — LeRobot Robot 适配器（MuJoCo 仿真被控端）。

实现 LeRobot Robot 接口。connect() 加载 MuJoCo 模型、创建 IK Solver、
启动后台仿真线程。send_action(ΔT) 接收笛卡尔增量，内部计算
Result + IK → 关节角度，返回关节角度（ADR-0001, ADR-0002）。

切换机械臂品牌只需改 MJCF 路径和 IK Solver 配置，Teleop 完全不动。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from sim_teleop.ik.base import IKSolver
from sim_teleop.ik.dls import DLSIKSolver
from sim_teleop.math.transforms import compute_result, pose_to_matrix, quat_to_matrix
from sim_teleop.safety.collision_monitor import CollisionMonitor
from sim_teleop.safety.config import SafetyConfig
from sim_teleop.safety.joint_limits import JointLimitMonitor
from sim_teleop.scene.builder import SceneBuilder
from sim_teleop.sim.renderer import CameraRenderer
from sim_teleop.sim.sim_thread import SimThread

if TYPE_CHECKING:
    from sim_teleop.cameras.injector import CameraConfig

logger = logging.getLogger(__name__)


class SimRobot:
    """MuJoCo 仿真机器人适配器。

    实现 LeRobot Robot 接口。模型在 connect() 中加载。

    两种加载方式（二选一）：

    1. **场景配置（推荐）**：传入 ``scene_config``（dict 或 YAML 路径），
       SimRobot 通过 SceneBuilder 自动构建双臂/单臂场景（Issue 003）。
    2. **直连 MJCF**：传入 ``mjcf_path`` 直接加载（向后兼容，用于 tracer bullet）。

    Args:
        mjcf_path: MJCF 模型文件路径（直连模式；与 scene_config 二选一）
        joint_names: 关节名称列表（顺序 = qpos 顺序；None 时自动检测）
        site_name: TCP site 名称
        ik_solver: IK 求解器（None 时在 connect() 中自动创建 DLSIKSolver）
        scale: 运动缩放因子（ADR-0002 中的 s）
        r_adjust_rpy: 坐标系对齐旋转 [roll, pitch, yaw]（rad）
        sim_freq: 仿真线程频率（Hz）
        scene_config: 场景配置（dict 或 YAML 文件路径）。提供时优先使用
                      SceneBuilder 构建（含双臂合并、TCP site、actuator 注入）。
        camera_configs: 相机配置列表。提供时 SimRobot 渲染相机并返回图像；
                       None 时从 scene_config 的 cameras 段自动提取。
        safety_config: 安全监控配置（SafetyConfig 实例或 dict）。
                      None 时从 scene_config 的 robot.safety 段解析，再退回默认。
    """

    name = "sim_robot"

    def __init__(
        self,
        mjcf_path: str | Path | None = None,
        joint_names: list[str] | None = None,
        site_name: str = "tcp",
        ik_solver: IKSolver | None = None,
        scale: float = 1.0,
        r_adjust_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sim_freq: float = 500.0,
        scene_config: dict | str | Path | None = None,
        camera_configs: list[CameraConfig] | None = None,
        safety_config: SafetyConfig | dict | None = None,
    ):
        if mjcf_path is None and scene_config is None:
            raise ValueError("必须提供 mjcf_path 或 scene_config 之一")

        self._mjcf_path = str(mjcf_path) if mjcf_path else None
        self._joint_names = joint_names
        self._site_name = site_name
        self._ik_solver_arg = ik_solver
        self._scale = scale
        self._r_adjust_rpy = np.array(r_adjust_rpy)
        self._sim_freq = sim_freq
        self._scene_config = scene_config
        self._camera_configs = camera_configs
        self._safety_config = self._resolve_safety_config(safety_config)

        self._model: mujoco.MjModel | None = None
        self._site_id: int | None = None
        self._qpos_adr: list[int] | None = None
        self._r_adjust: np.ndarray | None = None
        self._ik_solver: IKSolver | None = None
        self._sim_thread: SimThread | None = None
        self._renderer: CameraRenderer | None = None
        self._camera_shapes: dict[str, tuple[int, int, int]] = {}
        self._connected = False
        self._T_zero: np.ndarray | None = None
        self._initial_full_qpos: np.ndarray | None = None
        self._home_qpos: np.ndarray | None = None
        self._reset_duration_s: float = 3.0

        # 安全监控
        self._joint_limit_monitor: JointLimitMonitor | None = None
        self._collision_monitor: CollisionMonitor | None = None
        self._ik_call_count = 0

    # ── LeRobot Robot 接口 ────────────────────────────────────────

    @property
    def observation_features(self) -> dict[str, type[float] | tuple[int, int, int]]:
        features = {f"{name}.pos": float for name in self._joint_names}
        for cam_name, shape in self._camera_shapes.items():
            features[cam_name] = shape
        return features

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
        if self._scene_config is not None:
            self._model = self._build_from_scene_config()
        else:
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
            self._ik_solver = DLSIKSolver(
                self._model,
                site_name=self._site_name,
                joint_names=self._joint_names,
            )

        if self._camera_configs:
            self._renderer = CameraRenderer(
                self._model, self._camera_configs, sim_freq=self._sim_freq
            )
            self._camera_shapes = self._renderer.shapes

        self._init_safety_monitors()

        self._sim_thread = SimThread(
            self._model,
            sim_freq=self._sim_freq,
            renderer=self._renderer,
            collision_monitor=self._collision_monitor,
            joint_limit_monitor=self._joint_limit_monitor,
            safety_check_interval=self._safety_config.safety_check_interval,
            debug_log_interval=self._safety_config.debug_log_interval,
            debug_qpos_adr=np.array(self._qpos_adr, dtype=int),
        )
        self._initial_full_qpos = self._model.qpos0.copy()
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
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._connected = False
        logger.info("SimRobot disconnected.")

    def _build_from_scene_config(self) -> mujoco.MjModel:
        """通过 SceneBuilder 从场景配置构建 MuJoCo 模型。

        自动提取第一臂的 TCP site 名和关节名（单臂 SimRobot 用）。
        """
        if isinstance(self._scene_config, (str, Path)):
            builder = SceneBuilder.from_yaml(self._scene_config)
        else:
            builder = SceneBuilder(self._scene_config)

        model, meta = builder.build()

        first_side = next(iter(meta.tcp_sites.keys()))
        self._site_name = meta.tcp_sites[first_side]
        if self._joint_names is None:
            self._joint_names = meta.joint_names.get(first_side)

        if self._camera_configs is None:
            self._camera_configs = meta.camera_configs

        reset_cfg = meta.reset_config
        home_qpos_dict = reset_cfg.get("home_qpos", {})
        if first_side in home_qpos_dict:
            self._home_qpos = np.array(home_qpos_dict[first_side], dtype=float)
        elif len(self._joint_names) > 0:
            self._home_qpos = np.zeros(len(self._joint_names))
            logger.warning(
                "reset.home_qpos not configured for '%s'; "
                "falling back to zeros — may not be a safe home pose",
                first_side,
            )
        self._reset_duration_s = float(reset_cfg.get("duration_s", 3.0))

        logger.info(
            "SimRobot scene built via SceneBuilder: side='%s', tcp='%s', joints=%s",
            first_side,
            self._site_name,
            self._joint_names,
        )
        return model

    def _resolve_safety_config(
        self, safety_config: SafetyConfig | dict | None
    ) -> SafetyConfig:
        """解析安全配置：显式参数 → scene_config 的 robot.safety → 默认。

        当 scene_config 是 YAML 文件路径时，读取文件内容提取 safety 段。
        """
        if isinstance(safety_config, SafetyConfig):
            return safety_config
        if isinstance(safety_config, dict):
            return SafetyConfig.from_dict(safety_config)

        scene_dict = self._scene_config
        if scene_dict is not None and not isinstance(scene_dict, dict):
            import yaml
            with open(scene_dict) as f:
                scene_dict = yaml.safe_load(f)

        if scene_dict is not None:
            robot_cfg = scene_dict.get("robot", {})
            safety_dict = robot_cfg.get("safety")
            if safety_dict is not None:
                return SafetyConfig.from_dict(safety_dict)
        return SafetyConfig()

    def _init_safety_monitors(self) -> None:
        """在 connect() 中创建安全监控器（关节限位 + 碰撞穿透）。"""
        if self._safety_config.joint_limits_enabled:
            self._joint_limit_monitor = JointLimitMonitor(
                self._model,
                self._joint_names,
                custom_limits=self._safety_config.joint_custom_limits or None,
            )
            logger.info("Joint limit monitor enabled")
        if self._safety_config.collision_enabled:
            self._collision_monitor = CollisionMonitor(
                self._model,
                warning_threshold=self._safety_config.penetration_warning_threshold,
            )
            logger.info(
                "Collision monitor enabled: threshold=%.4fm",
                self._safety_config.penetration_warning_threshold,
            )

    def get_observation(self) -> dict[str, float | np.ndarray]:
        """返回当前关节状态和相机图像（原子快照）。

        关节角度和图像严格来自同一次 mj_step 后的状态（ADR-0004）。
        图像 key 为相机配置名（如 ``left_wrist``、``external``）。
        """
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")
        snap = self._sim_thread.get_snapshot()
        obs: dict[str, float | np.ndarray] = {}
        for name, adr in zip(self._joint_names, self._qpos_adr):
            obs[f"{name}.pos"] = float(snap.qpos[adr])
        for cam_name, img in snap.images.items():
            obs[cam_name] = img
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

        delta_T = quat_to_matrix(delta_pos, delta_quat)

        if self._T_zero is None:
            self.reset_reference()

        result_T = compute_result(self._T_zero, delta_T, self._r_adjust, self._scale)
        target_pos = result_T[:3, 3].copy()
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, result_T[:3, :3].flatten())

        snap = self._sim_thread.get_snapshot()
        current_qpos = np.array([snap.qpos[adr] for adr in self._qpos_adr])

        t0 = time.perf_counter()
        joint_angles = self._ik_solver.solve(target_pos, target_quat, current_qpos)
        ik_dt_ms = (time.perf_counter() - t0) * 1000.0

        # IK 求解时间（可配置采样频率）
        self._ik_call_count += 1
        if self._ik_call_count % self._safety_config.ik_log_interval == 0:
            logger.debug(
                "IK solve: %.2fms | target_pos=%s | target_quat=%s | joints=%s",
                ik_dt_ms,
                target_pos,
                target_quat,
                joint_angles,
            )

        # 关节超限检测（即时预检，sim 线程也定期检测）
        if self._joint_limit_monitor is not None:
            violations = self._joint_limit_monitor.check(joint_angles)
            for v in violations:
                logger.warning(
                    "Joint limit (IK output): %s value=%.4f %s limit=%.4f",
                    v.joint_name, v.value, v.kind, v.limit,
                )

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

    def reset(self, duration_s: float | None = None) -> None:
        """Episode 间重置：机械臂平滑归位 + 物体回到初始位置 + 重锁 T_zero。

        两阶段重置：
        1. 平滑归位——按控制频率逐步插值目标 qpos 从当前值到 home_qpos，
           PD 控制器跟踪变化（duration_s 内完成）。
        2. 硬重置——物体自由度写回初始 qpos、所有速度归零，
           确保下一 episode 从干净状态开始。

        Args:
            duration_s: 归位时长（秒）；None 时使用配置中的 reset.duration_s
        """
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")

        dur = duration_s if duration_s is not None else self._reset_duration_s
        home = (
            self._home_qpos
            if self._home_qpos is not None
            else np.zeros(len(self._qpos_adr))
        )

        snap = self._sim_thread.get_snapshot()
        current_arm = np.array([snap.qpos[adr] for adr in self._qpos_adr])

        n_steps = max(int(dur * self._sim_freq), 1)
        dt = 1.0 / self._sim_freq
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            interp = current_arm + (home - current_arm) * alpha
            self._sim_thread.set_target_qpos(self._full_qpos_from_joints(interp))
            time.sleep(dt)

        reset_qpos = self._initial_full_qpos.copy()
        for adr, val in zip(self._qpos_adr, home):
            reset_qpos[adr] = val
        self._sim_thread.reset_state(reset_qpos, np.zeros(self._model.nv))

        self.reset_reference()
        logger.info("SimRobot reset complete (duration=%.1fs)", dur)

    # ── 内部工具 ──────────────────────────────────────────────────

    def _full_qpos_from_joints(self, joint_angles: np.ndarray) -> np.ndarray:
        """将关节角度列表转换为完整 qpos 向量。"""
        full = self._model.qpos0.copy()
        for adr, angle in zip(self._qpos_adr, joint_angles):
            full[adr] = angle
        return full
