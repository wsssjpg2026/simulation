"""MuJoCo 后台仿真线程（ADR-0003）。

守护线程按指定频率（默认 500Hz）持续 mj_step 物理仿真。
主控制线程通过 send_action() 写目标、get_snapshot() 读原子快照，
两者均非阻塞，通过同一锁保护数据一致性。

当配置了相机渲染器时（ADR-0004），mj_step 之后在同一锁内渲染所有相机。
qpos 和 images 在渲染步**同时冻结**，保证快照中两者严格来自同一物理状态。
帧降频期间（两次渲染之间），快照保留上一次渲染步的冻结状态——qpos 与 images
始终配对，不会错配。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from sim_teleop.safety.collision_monitor import CollisionMonitor
    from sim_teleop.safety.joint_limits import JointLimitMonitor
    from sim_teleop.sim.renderer import CameraRenderer

logger = logging.getLogger(__name__)


@dataclass
class SimSnapshot:
    """某一物理时刻的原子状态快照。

    qpos、qvel 和 images 严格来自同一次 mj_step 后的物理状态。
    有渲染器时，它们在渲染步被冻结；无渲染器时，每步冻结（= 当前状态）。

    Attributes:
        qpos: 关节位置拷贝（与 images 同源）
        qvel: 关节速度拷贝（与 images 同源）
        timestamp: 快照时间戳
        images: 相机名 → 图像数组（无相机时为空字典）
        step_count: 快照冻结时的 sim 线程步计数
    """

    qpos: np.ndarray
    qvel: np.ndarray
    timestamp: float
    images: dict[str, np.ndarray] = field(default_factory=dict)
    step_count: int = 0


class SimThread:
    """后台 MuJoCo 仿真线程。

    线程以 ``sim_freq`` Hz 持续步进 mj_step。外部通过 set_target_qpos()
    写入目标关节角度（控制线程调用），通过 get_snapshot() 读取当前状态
    （原子快照）。所有操作通过 threading.Lock 保护。

    快照同步策略（ADR-0004）：有渲染器时，qpos+images 在渲染步同时冻结，
    保证严格时间同步；无渲染器时，每步冻结 qpos（= 当前状态）。

    Args:
        model: MuJoCo MjModel
        sim_freq: 仿真步进频率（Hz）
        renderer: 可选的 CameraRenderer，提供同步渲染
        collision_monitor: 可选的穿透检测器，sim 线程定期调用
        joint_limit_monitor: 可选的关节超限检测器，sim 线程定期调用
        safety_check_interval: 安全检测间隔（步数，默认 1 = 每步检查）
        debug_log_interval: DEBUG 关节角度日志间隔（步数，默认 100）
        debug_qpos_adr: DEBUG 日志用的 qpos 地址索引（独立于 safety monitor）
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        sim_freq: float = 500.0,
        renderer: CameraRenderer | None = None,
        collision_monitor: CollisionMonitor | None = None,
        joint_limit_monitor: JointLimitMonitor | None = None,
        safety_check_interval: int = 1,
        debug_log_interval: int = 100,
        debug_qpos_adr: np.ndarray | None = None,
    ):
        self._model = model
        self._data = mujoco.MjData(model)
        self._sim_freq = sim_freq
        self._dt = 1.0 / sim_freq
        self._renderer = renderer
        self._collision_monitor = collision_monitor
        self._joint_limit_monitor = joint_limit_monitor
        self._safety_check_interval = max(1, safety_check_interval)
        self._debug_log_interval = max(1, debug_log_interval)
        # DEBUG qpos 日志用的地址索引（独立于 joint_limit_monitor）
        self._debug_qpos_adr = debug_qpos_adr

        self._lock = threading.Lock()
        self._target_qpos = model.qpos0.copy()
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._step_count = 0

        # 当场景含自由度物体（free joint）时，nq > nu。需要从完整 qpos
        # 中提取 actuator 对应的关节角度写入 ctrl，否则会形状不匹配。
        # 仅处理关节传动（trntype=joint）；其他传动类型（tendon/muscle）
        # 的 trnid 为 -1，需跳过。
        if model.nu > 0:
            ctrl_adrs = []
            for i in range(model.nu):
                jid = model.actuator_trnid[i, 0]
                if jid >= 0:
                    ctrl_adrs.append(model.jnt_qposadr[jid])
            self._ctrl_qpos_adr = np.array(ctrl_adrs, dtype=int)
        else:
            self._ctrl_qpos_adr = np.array([], dtype=int)

        self._frozen_qpos = model.qpos0.copy()
        self._frozen_qvel = np.zeros(model.nv)
        self._last_images: dict[str, np.ndarray] = {}
        self._frozen_step = 0

    @property
    def data(self) -> mujoco.MjData:
        """直接访问 MjData（仅在无竞争时使用，如初始化）。"""
        return self._data

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    def start(self) -> None:
        """启动后台仿真线程。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown_event.clear()
        self._step_count = 0
        self._frozen_qpos = self._model.qpos0.copy()
        self._frozen_qvel = np.zeros(self._model.nv)
        self._last_images = {}
        self._frozen_step = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="sim-thread")
        self._thread.start()
        logger.info("SimThread started at %.0f Hz", self._sim_freq)

    def stop(self, timeout: float = 2.0) -> None:
        """停止后台仿真线程。"""
        self._shutdown_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        logger.info("SimThread stopped.")

    def set_target_qpos(self, target: np.ndarray) -> None:
        """写入目标关节角度（控制线程调用，非阻塞）。"""
        with self._lock:
            self._target_qpos = target.copy()

    def reset_state(
        self, qpos: np.ndarray, qvel: np.ndarray | None = None
    ) -> None:
        """在锁内直接写入完整 qpos/qvel，刷新控制目标和冻结快照。

        用于 episode 重置：机械臂归位 + 物体回到初始位置。
        调用后立即执行 mj_forward 以更新派生量（site_xpos 等）。

        Args:
            qpos: 完整 qpos 向量（长度 = model.nq）
            qvel: 完整 qvel 向量；None 时归零
        """
        with self._lock:
            self._data.qpos[:] = qpos
            if qvel is not None:
                self._data.qvel[:] = qvel
            else:
                self._data.qvel[:] = 0.0
            if len(self._ctrl_qpos_adr) > 0:
                self._data.ctrl[:] = qpos[self._ctrl_qpos_adr]
            mujoco.mj_forward(self._model, self._data)
            self._target_qpos = qpos.copy()
            self._frozen_qpos = self._data.qpos.copy()
            self._frozen_qvel = self._data.qvel.copy()
            self._frozen_step = self._step_count
        logger.debug("reset_state: qpos written, nq=%d", self._model.nq)

    def get_snapshot(self) -> SimSnapshot:
        """读取冻结的原子快照（控制线程调用，非阻塞）。

        返回的 qpos、qvel 和 images 严格来自同一次 mj_step 后的物理状态
        （ADR-0004）。有渲染器时在渲染步冻结；无渲染器时每步冻结。
        """
        with self._lock:
            images = {name: img.copy() for name, img in self._last_images.items()}
            return SimSnapshot(
                qpos=self._frozen_qpos.copy(),
                qvel=self._frozen_qvel.copy(),
                timestamp=time.time(),
                images=images,
                step_count=self._frozen_step,
            )

    def _run(self) -> None:
        """后台线程主循环。

        每步：锁内推进物理 + 冻结快照 + 安全检测 + DEBUG 日志，
        锁外记录 WARNING（避免 I/O 阻塞物理线程），再按频率睡眠。
        """
        step_dt = self._dt
        next_wakeup = time.perf_counter()

        while not self._shutdown_event.is_set():
            with self._lock:
                self._step_and_freeze()
                penetration_violations, joint_violations = self._run_safety_checks()
                self._log_debug_qpos()
                self._step_count += 1

            self._warn_violations(penetration_violations, joint_violations)

            next_wakeup += step_dt
            sleep_time = next_wakeup - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_wakeup = time.perf_counter()

    def _step_and_freeze(self) -> None:
        """锁内：写 ctrl → mj_step → 冻结 qpos/qvel/images 快照（含渲染降频）。"""
        if len(self._ctrl_qpos_adr) > 0:
            self._data.ctrl[:] = self._target_qpos[self._ctrl_qpos_adr]
        mujoco.mj_step(self._model, self._data)

        if self._renderer is not None:
            if self._renderer.should_render(self._step_count):
                self._last_images = self._renderer.render_all(self._data)
                self._frozen_qpos = self._data.qpos.copy()
                self._frozen_qvel = self._data.qvel.copy()
                self._frozen_step = self._step_count
        else:
            self._frozen_qpos = self._data.qpos.copy()
            self._frozen_qvel = self._data.qvel.copy()
            self._frozen_step = self._step_count

    def _run_safety_checks(self) -> tuple[list, list]:
        """锁内：按 ``safety_check_interval`` 运行穿透/关节超限检测。

        Returns:
            (penetration_violations, joint_violations)；非检测步返回 ([], [])。
        """
        if self._step_count % self._safety_check_interval != 0:
            return [], []
        penetration_violations = []
        joint_violations = []
        if self._collision_monitor is not None:
            penetration_violations = self._collision_monitor.check(self._data)
        if self._joint_limit_monitor is not None:
            joint_violations = self._joint_limit_monitor.check_full(self._data.qpos)
        return penetration_violations, joint_violations

    def _log_debug_qpos(self) -> None:
        """锁内：按 ``debug_log_interval`` 记录 DEBUG 关节角度 + 目标位姿。"""
        debug_adr = self._debug_qpos_adr
        if debug_adr is not None and self._step_count % self._debug_log_interval == 0:
            debug_qpos = self._data.qpos[debug_adr]
            debug_target = self._target_qpos[debug_adr]
            logger.debug(
                "Sim qpos (step %d): %s | target: %s",
                self._step_count,
                np.array2string(debug_qpos, precision=4),
                np.array2string(debug_target, precision=4),
            )

    def _warn_violations(
        self, penetration_violations: list, joint_violations: list
    ) -> None:
        """锁外：记录安全违规 WARNING（避免 I/O 阻塞物理线程）。"""
        for v in penetration_violations:
            logger.warning(v.format_warning())
        for v in joint_violations:
            logger.warning(v.format_warning("sim"))
