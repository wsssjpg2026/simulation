"""SimRobot — LeRobot Robot 适配器（MuJoCo 仿真被控端）。

实现 LeRobot Robot 接口。connect() 加载 MuJoCo 模型、创建 IK Solver、
启动后台仿真线程。send_action(ΔT) 接收笛卡尔增量，内部计算
Result + IK → 关节角度，返回关节角度（ADR-0001, ADR-0002）。

切换机械臂品牌只需改 MJCF 路径和 IK Solver 配置，Teleop 完全不动。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from sim_teleop.ik.base import IKSolver
from sim_teleop.ik.dls import DLSIKSolver
from sim_teleop.math.transforms import pose_to_matrix
from sim_teleop.safety.collision_monitor import CollisionMonitor
from sim_teleop.safety.config import SafetyConfig
from sim_teleop.safety.joint_limits import JointLimitMonitor
from sim_teleop.scene.builder import SceneBuilder
from sim_teleop.sim.renderer import CameraRenderer
from sim_teleop.sim.sim_thread import SimThread

if TYPE_CHECKING:
    from sim_teleop.cameras.injector import CameraConfig

logger = logging.getLogger(__name__)


@dataclass
class _ArmChannel:
    """单臂控制状态（多臂场景中每臂一个实例）。

    Attributes:
        side: 臂标识（"left"/"right"/"primary"）
        joint_names: 该臂的关节名列表
        qpos_adr: 该臂关节的 qpos 地址列表
        site_id: TCP site 的 MuJoCo id
        site_name: TCP site 名称
        ik_solver: IK 求解器
        r_adjust: 坐标系对齐旋转矩阵 (4×4)
        scale: 运动缩放因子
        home_qpos: 归位关节角度
        T_zero: 增量控制基准位姿 (4×4)，None 时首次 send_action 自动锁定
        ik_call_count: IK 调用计数（用于采样日志）
    """

    side: str
    joint_names: list[str]
    qpos_adr: list[int]
    site_id: int
    site_name: str
    ik_solver: IKSolver
    r_adjust: np.ndarray
    scale: float = 1.0
    home_qpos: np.ndarray | None = None
    T_zero: np.ndarray | None = None
    ik_call_count: int = 0
    smoothed_qpos: np.ndarray | None = None
    joint_limits: list[tuple[float, float]] | None = None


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
        target_smoothing_alpha: float = 0.3,
        position_deadband: float = 0.001,
        workspace_radius: float = 0.3,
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
        self._target_smoothing_alpha = target_smoothing_alpha
        self._position_deadband = position_deadband
        self._workspace_radius = workspace_radius

        self._model: mujoco.MjModel | None = None
        self._qpos_adr: list[int] | None = None
        self._ik_solver: IKSolver | None = None
        self._sim_thread: SimThread | None = None
        self._renderer: CameraRenderer | None = None
        self._camera_shapes: dict[str, tuple[int, int, int]] = {}
        self._connected = False
        self._initial_full_qpos: np.ndarray | None = None
        self._home_qpos: np.ndarray | None = None
        self._reset_duration_s: float = 3.0

        # 多臂控制状态
        self._arms: dict[str, _ArmChannel] = {}
        # 场景元数据（_build_from_scene_config 填充）
        self._scene_meta: dict | None = None

        # 安全监控
        self._joint_limit_monitor: JointLimitMonitor | None = None
        self._collision_monitor: CollisionMonitor | None = None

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

        self._setup_arm_channels(self._model)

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
        logger.info(
            "SimRobot connected (%d arm(s): %s).",
            len(self._arms),
            list(self._arms.keys()),
        )

    def _setup_arm_channels(self, model: mujoco.MjModel) -> None:
        """根据模型和场景元数据创建所有臂的控制通道。

        单臂模式（直连 MJCF 或单臂场景）创建一个 "primary" 通道；
        双臂场景创建 "left"/"right" 两个通道。

        同时填充扁平的 ``_joint_names`` / ``_qpos_adr``（所有臂合并）。
        """
        self._arms = {}
        all_joints: list[str] = []
        all_adr: list[int] = []

        if self._scene_meta is not None:
            sides = list(self._scene_meta["tcp_sites"].keys())
            for idx, side in enumerate(sides):
                tcp_name = self._scene_meta["tcp_sites"][side]
                joints = self._scene_meta["joint_names"][side]
                arm_cfg = self._scene_meta.get("arms_cfg", {}).get(side, {})
                channel = self._make_channel(
                    model, side, tcp_name, joints, arm_cfg, is_primary=(idx == 0)
                )
                self._arms[side] = channel
                all_joints.extend(joints)
                all_adr.extend(channel.qpos_adr)
        else:
            joints = self._joint_names or [
                model.joint(i).name for i in range(model.njnt)
                if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
            ]
            channel = self._make_channel(
                model, "primary", self._site_name, joints, {}, is_primary=True
            )
            self._arms["primary"] = channel
            all_joints = joints
            all_adr = channel.qpos_adr

        self._joint_names = all_joints
        self._qpos_adr = all_adr
        # 保持 _home_qpos 为第一臂的归位（reset 内部按臂处理）
        first_ch = next(iter(self._arms.values()))
        self._home_qpos = first_ch.home_qpos

    def _make_channel(
        self,
        model: mujoco.MjModel,
        side: str,
        tcp_name: str,
        joints: list[str],
        arm_cfg: dict,
        is_primary: bool = False,
    ) -> _ArmChannel:
        """创建单个臂的控制通道。

        Args:
            is_primary: 是否为主臂（首臂）。仅主臂可复用构造器传入的自定义 ik_solver。
        """
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_name)
        if site_id < 0:
            raise ValueError(f"TCP site '{tcp_name}' not found in model")

        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in joints
        ]
        qpos_adr = [model.jnt_qposadr[jid] for jid in joint_ids]

        if self._ik_solver_arg is not None and is_primary:
            ik_solver = self._ik_solver_arg
        else:
            ik_solver = DLSIKSolver(
                model, site_name=tcp_name, joint_names=joints
            )

        scale = float(arm_cfg.get("motion_scale", self._scale))
        r_adjust_rpy = arm_cfg.get("r_adjust")
        if r_adjust_rpy is not None:
            r_adjust = pose_to_matrix(np.zeros(3), np.array(r_adjust_rpy))
        else:
            r_adjust = pose_to_matrix(np.zeros(3), self._r_adjust_rpy)

        home = arm_cfg.get("home_qpos")
        home_qpos = np.array(home, dtype=float) if home is not None else None

        joint_limits = []
        for name in joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0 and model.jnt_limited[jid]:
                joint_limits.append(
                    (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
                )
            else:
                joint_limits.append(None)

        return _ArmChannel(
            side=side,
            joint_names=list(joints),
            qpos_adr=qpos_adr,
            site_id=site_id,
            site_name=tcp_name,
            ik_solver=ik_solver,
            r_adjust=r_adjust,
            scale=scale,
            home_qpos=home_qpos,
            joint_limits=joint_limits,
        )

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

        填充 ``_scene_meta`` 供 ``_setup_arm_channels`` 创建每臂控制通道。
        同时保留第一臂的属性（向后兼容）。
        """
        if isinstance(self._scene_config, (str, Path)):
            import yaml

            with open(self._scene_config) as f:
                config = yaml.safe_load(f)
        else:
            config = self._scene_config

        builder = SceneBuilder(config)
        model, meta = builder.build()

        if self._camera_configs is None:
            self._camera_configs = meta.camera_configs

        robot_cfg = config.get("robot", {})
        arms_yaml = robot_cfg.get("arms", {})
        reset_cfg = meta.reset_config
        home_qpos_dict = reset_cfg.get("home_qpos", {})

        # 合并每臂配置：YAML arms 段 + reset.home_qpos → _make_channel 可用
        arms_cfg: dict[str, dict] = {}
        for side in meta.tcp_sites:
            arm = dict(arms_yaml.get(side, {}))
            if side in home_qpos_dict:
                arm["home_qpos"] = home_qpos_dict[side]
            arms_cfg[side] = arm

        self._scene_meta = {
            "tcp_sites": meta.tcp_sites,
            "joint_names": meta.joint_names,
            "arms_cfg": arms_cfg,
        }
        self._reset_duration_s = float(reset_cfg.get("duration_s", 3.0))

        # 遥操平滑参数（可在 YAML robot 段覆盖）
        self._target_smoothing_alpha = float(
            robot_cfg.get("target_smoothing_alpha", self._target_smoothing_alpha)
        )
        self._position_deadband = float(
            robot_cfg.get("position_deadband", self._position_deadband)
        )
        # workspace_radius 支持：绝对值（米）或百分比（如 "80%" = 臂展的80%）
        ws_cfg = robot_cfg.get("workspace_radius", self._workspace_radius)
        if isinstance(ws_cfg, str) and ws_cfg.endswith("%"):
            pct = float(ws_cfg.rstrip("%")) / 100.0
            first_side = next(iter(meta.tcp_sites))
            # 计算 home 位姿下的 TCP 距基座的距离作为臂展参考
            calc_data = mujoco.MjData(model)
            first_joints = meta.joint_names.get(first_side, [])
            first_home = arms_cfg.get(first_side, {}).get("home_qpos")
            if first_home and first_joints:
                for jn, jv in zip(first_joints, first_home):
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                    if jid >= 0:
                        calc_data.qpos[model.jnt_qposadr[jid]] = jv
            mujoco.mj_forward(model, calc_data)
            tcp_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites[first_side]
            )
            base_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"base_{first_side[0]}"
            )
            tcp_dist = float(np.linalg.norm(
                calc_data.site_xpos[tcp_id] - model.body_pos[base_id]
            ))
            self._workspace_radius = pct * tcp_dist
            logger.info(
                "workspace_radius = %.0f%% of reach %.3fm = %.3fm",
                pct * 100, tcp_dist, self._workspace_radius,
            )
        else:
            self._workspace_radius = float(ws_cfg)

        # 向后兼容：保留第一臂属性
        first_side = next(iter(meta.tcp_sites.keys()))
        self._site_name = meta.tcp_sites[first_side]
        first_joints = meta.joint_names.get(first_side, [])
        if first_side in home_qpos_dict:
            self._home_qpos = np.array(home_qpos_dict[first_side], dtype=float)
        elif first_joints:
            self._home_qpos = np.zeros(len(first_joints))
            logger.warning(
                "reset.home_qpos not configured for '%s'; "
                "falling back to zeros — may not be a safe home pose",
                first_side,
            )

        logger.info(
            "SimRobot scene built via SceneBuilder: arms=%s, tcp=%s",
            list(meta.tcp_sites.keys()),
            meta.tcp_sites,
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

        单臂 action 格式（向后兼容）：
            {"delta_pos": (3,), "delta_quat": (4,), "gripper": float}

        多臂 action 格式：
            {"left": {"delta_pos":..., "delta_quat":..., "gripper":...},
             "right": {...}}

        返回值（写入数据集）：
            {"joint1.pos": float, "joint2.pos": float, ...}（所有臂的关节）
        """
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")

        snap = self._sim_thread.get_snapshot()
        full_target = self._model.qpos0.copy()
        result: dict[str, float] = {}

        for side, channel in self._arms.items():
            arm_action = action[side] if side in action else action
            delta_pos = arm_action["delta_pos"]
            delta_quat = arm_action["delta_quat"]

            # 死区滤波：ΔT 平移小于阈值时保持上一帧目标，过滤静止噪声
            if (
                channel.smoothed_qpos is not None
                and np.linalg.norm(delta_pos) < self._position_deadband
            ):
                joint_angles = channel.smoothed_qpos
            else:
                if channel.T_zero is None:
                    self.reset_reference()

                # 位置：R_adjust 将 base_link 位移对齐到 MuJoCo world
                r_adj = channel.r_adjust[:3, :3]
                adjusted_pos = r_adj @ np.asarray(delta_pos)

                # 工作空间钳制：限制目标偏移量，防止 IK 发散
                norm = np.linalg.norm(adjusted_pos)
                if norm > self._workspace_radius:
                    adjusted_pos = adjusted_pos * (self._workspace_radius / norm)

                target_pos = channel.T_zero[:3, 3] + channel.scale * adjusted_pos

                # 旋转：相对旋转经 R_adjust 对齐后叠加到 T_zero 方向
                delta_R = np.zeros(9)
                mujoco.mju_quat2Mat(delta_R, np.asarray(delta_quat))
                delta_R = delta_R.reshape(3, 3)
                adjusted_R = r_adj @ delta_R @ r_adj.T
                target_R = channel.T_zero[:3, :3] @ adjusted_R
                target_quat = np.zeros(4)
                mujoco.mju_mat2Quat(target_quat, target_R.flatten())

                current_qpos = np.array([snap.qpos[adr] for adr in channel.qpos_adr])

                t0 = time.perf_counter()
                joint_angles = channel.ik_solver.solve(
                    target_pos, target_quat, current_qpos
                )
                ik_dt_ms = (time.perf_counter() - t0) * 1000.0

                # 关节限位钳制：防止 IK 发散产生超限角度
                if channel.joint_limits is not None:
                    for i, limits in enumerate(channel.joint_limits):
                        if limits is not None:
                            joint_angles[i] = np.clip(joint_angles[i], limits[0], limits[1])
                ik_dt_ms = (time.perf_counter() - t0) * 1000.0

                channel.ik_call_count += 1
                if channel.ik_call_count % self._safety_config.ik_log_interval == 0:
                    logger.debug(
                        "IK solve [%s]: %.2fms | target_pos=%s | target_quat=%s | joints=%s",
                        side, ik_dt_ms, target_pos, target_quat, joint_angles,
                    )

                # EMA 平滑：抑制帧间 IK 目标跳变
                if channel.smoothed_qpos is not None:
                    a = self._target_smoothing_alpha
                    joint_angles = a * joint_angles + (1.0 - a) * channel.smoothed_qpos

            channel.smoothed_qpos = joint_angles.copy()

            for adr, angle in zip(channel.qpos_adr, joint_angles):
                full_target[adr] = float(angle)

            result.update(
                {f"{name}.pos": float(a) for name, a in zip(channel.joint_names, joint_angles)}
            )

        # 关节超限检测（所有臂的关节角度一起检查）
        if self._joint_limit_monitor is not None:
            all_angles = np.array([result[f"{name}.pos"] for name in self._joint_names])
            for v in self._joint_limit_monitor.check(all_angles):
                logger.warning(v.format_warning("IK"))

        self._sim_thread.set_target_qpos(full_target)
        return result

    # ── 增量控制辅助 ──────────────────────────────────────────────

    @property
    def _T_zero(self) -> np.ndarray | None:
        """向后兼容：返回第一臂的 T_zero。"""
        first = next(iter(self._arms.values()), None)
        return first.T_zero if first is not None else None

    def reset_reference(self) -> None:
        """锁定所有臂的当前 TCP 位姿为 T_zero（episode 开始时调用，ADR-0002）。"""
        data = mujoco.MjData(self._model)
        if self._sim_thread is not None:
            snap = self._sim_thread.get_snapshot()
            data.qpos[:] = snap.qpos

        mujoco.mj_forward(self._model, data)

        for channel in self._arms.values():
            T_zero = np.eye(4)
            T_zero[:3, 3] = data.site_xpos[channel.site_id]
            T_zero[:3, :3] = data.site_xmat[channel.site_id].reshape(3, 3)
            channel.T_zero = T_zero
            logger.debug("T_zero [%s] locked at pos=%s", channel.side, T_zero[:3, 3])

    def align_reference_orientations_to_pika(self, pika_rotations: dict) -> None:
        """把各臂 T_zero 朝向覆盖为 r_adjust @ R_pika（re-center 时让臂匹配 pika 朝向）。

        R_pika 是 tracker 在 base_link 中的朝向；r_adjust 将 base_link 旋转到
        MuJoCo world，故 r_adjust @ R_pika = tracker 在 MuJoCo 中的朝向。re-center
        后立即 target_R = T_zero.R（delta=I），臂 IK 到该朝向，肉眼上与 pika 对齐。

        Args:
            pika_rotations: {side: quat[w,x,y,z]}，来自 MultiHand.get_latest_rotations
        """
        for side, quat in pika_rotations.items():
            channel = self._arms.get(side)
            if channel is None or channel.T_zero is None:
                continue
            r_pika_flat = np.zeros(9)
            mujoco.mju_quat2Mat(r_pika_flat, np.asarray(quat))
            r_pika = r_pika_flat.reshape(3, 3)
            channel.T_zero[:3, :3] = channel.r_adjust[:3, :3] @ r_pika
            logger.debug("T_zero.R [%s] aligned to pika orientation", side)

    def align_reference_spacing_to_pika(self, pika_positions: dict) -> None:
        """让两臂 TCP 的 y 间距（关于 y=0 中线对称）匹配 pika 的 y 间距。

        pika 间距向量 (right-left) 经 r_adjust 映射到 MuJoCo 后取 y 分量 d；
        左臂 TCP.y = +d/2、右臂 TCP.y = -d/2（x/z 保持当前）。这样两夹爪的左右
        跨距与双手一致——home 默认 ~0.6m 比双手宽，缩到双手间距后才能夹爪间递物。

        Args:
            pika_positions: {side: position[3]}（base_link 坐标）
        """
        arms = self._arms
        if "left" not in arms or "right" not in arms:
            return  # 非双臂，无需对齐间距
        if "left" not in pika_positions or "right" not in pika_positions:
            return
        r_adj = arms["left"].r_adjust[:3, :3]  # 两臂 r_adjust 相同
        s_base = np.asarray(pika_positions["right"]) - np.asarray(
            pika_positions["left"]
        )
        s_mujoco = r_adj @ s_base
        d = abs(float(s_mujoco[1]))  # y 跨距（取绝对值，对称分配）
        if arms["left"].T_zero is not None:
            arms["left"].T_zero[1, 3] = +d / 2.0
        if arms["right"].T_zero is not None:
            arms["right"].T_zero[1, 3] = -d / 2.0
        logger.debug("TCP y-spacing aligned to pika: ±%.3f m", d / 2.0)

    def reset_smoothing(self) -> None:
        """清除所有臂的平滑状态（re-center 后调用）。

        send_action 的死区在 ``delta_pos < deadband 且 smoothed_qpos 非空`` 时直接
        复用上一帧目标。re-center 改了 T_zero 后 pika 通常静止（delta≈0），若不清
        smoothed_qpos，死区会把臂锁在旧目标、新 T_zero 不生效（"re-center 没反应"）。
        清掉后下一帧强制走 IK 重算到新 T_zero。
        """
        for channel in self._arms.values():
            channel.smoothed_qpos = None

    def recenter_to_pika(
        self,
        pika_rotations: dict,
        pika_positions: dict | None = None,
        align_spacing: bool = True,
    ) -> None:
        """把各臂 T_zero 重锁并对齐到当前 pika 位姿（re-center 的 Robot 侧）。

        固定三步：(1) reset_reference（T_zero = 当前 TCP，臂不挪）；(2) 朝向同步
        到 ``r_adjust @ R_pika``；(3) reset_smoothing（绕开死区锁死）。

        Args:
            pika_rotations: ``{side: quat[w,x,y,z]}``，来自 MultiHand.get_latest_rotations。
            pika_positions: ``{side: position[3]}``（base_link 坐标）；仅 align_spacing=True 时用。
            align_spacing: True（full）→ 额外把两臂 TCP 的 y 间距对称匹配 pika 双手间距
                （便于夹爪间递物，会**移动** T_zero.y）。False（orient-only）→ **不动位置**，
                只同步朝向。

        说明：``reset_reference`` 把 T_zero.pos 锁到**当前** TCP（臂不移动），故 orient-only
        模式下位置参考 = 当前 TCP、逐字不变；只有 align_spacing=True 才会改写 y。
        """
        self.reset_reference()
        self.align_reference_orientations_to_pika(pika_rotations)
        if align_spacing and pika_positions is not None:
            self.align_reference_spacing_to_pika(pika_positions)
        self.reset_smoothing()

    def reset(self, duration_s: float | None = None) -> None:
        """Episode 间重置：所有臂平滑归位 + 物体回到初始位置 + 重锁 T_zero。

        两阶段重置：
        1. 平滑归位——按仿真频率逐步插值每臂目标 qpos 从当前值到各自 home_qpos。
        2. 硬重置——物体自由度写回初始 qpos、所有速度归零。

        Args:
            duration_s: 归位时长（秒）；None 时使用配置中的 reset.duration_s
        """
        if not self._connected or self._sim_thread is None:
            raise RuntimeError("SimRobot not connected")

        dur = duration_s if duration_s is not None else self._reset_duration_s

        snap = self._sim_thread.get_snapshot()
        arm_data: list[tuple[_ArmChannel, np.ndarray, np.ndarray]] = []
        for channel in self._arms.values():
            current = np.array([snap.qpos[adr] for adr in channel.qpos_adr])
            home = (
                channel.home_qpos
                if channel.home_qpos is not None
                else np.zeros(len(channel.qpos_adr))
            )
            arm_data.append((channel, current, home))

        n_steps = max(int(dur * self._sim_freq), 1)
        dt = 1.0 / self._sim_freq
        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            full_target = self._model.qpos0.copy()
            for channel, current, home in arm_data:
                interp = current + (home - current) * alpha
                for adr, val in zip(channel.qpos_adr, interp):
                    full_target[adr] = val
            self._sim_thread.set_target_qpos(full_target)
            time.sleep(dt)

        reset_qpos = self._initial_full_qpos.copy()
        for channel, _, home in arm_data:
            for adr, val in zip(channel.qpos_adr, home):
                reset_qpos[adr] = val
        self._sim_thread.reset_state(reset_qpos, np.zeros(self._model.nv))

        # 清除平滑状态，使 reset 后从 home 位姿重新开始
        for channel in self._arms.values():
            channel.smoothed_qpos = None

        self.reset_reference()
        logger.info("SimRobot reset complete (duration=%.1fs)", dur)

    # ── 内部工具 ──────────────────────────────────────────────────

    def _full_qpos_from_joints(self, joint_angles: np.ndarray) -> np.ndarray:
        """将关节角度列表转换为完整 qpos 向量。"""
        full = self._model.qpos0.copy()
        for adr, angle in zip(self._qpos_adr, joint_angles):
            full[adr] = angle
        return full
