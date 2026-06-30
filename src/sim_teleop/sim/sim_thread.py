"""MuJoCo 后台仿真线程（ADR-0003）。

守护线程按指定频率（默认 500Hz）持续 mj_step 物理仿真。
主控制线程通过 send_action() 写目标、get_snapshot() 读原子快照，
两者均非阻塞，通过同一锁保护数据一致性。

当配置了相机渲染器时（ADR-0004），mj_step 之后在同一锁内渲染所有相机，
保证三路相机之间的图像严格时间同步。由于帧降频，图像的物理状态与 qpos
可能相差最多一个渲染间隔。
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
    from sim_teleop.sim.renderer import CameraRenderer

logger = logging.getLogger(__name__)


@dataclass
class SimSnapshot:
    """某一物理时刻的原子状态快照。

    Attributes:
        qpos: 关节位置拷贝
        qvel: 关节速度拷贝
        timestamp: 快照时间戳
        images: 相机名 → 图像数组（无相机时为空字典）
        step_count: 该快照对应的 sim 线程步计数
        last_render_step: 最后一次渲染时的步计数（无渲染器时等于 step_count）
    """

    qpos: np.ndarray
    qvel: np.ndarray
    timestamp: float
    images: dict[str, np.ndarray] = field(default_factory=dict)
    step_count: int = 0
    last_render_step: int = 0


class SimThread:
    """后台 MuJoCo 仿真线程。

    线程以 ``sim_freq`` Hz 持续步进 mj_step。外部通过 set_target_qpos()
    写入目标关节角度（控制线程调用），通过 get_snapshot() 读取当前状态
    （原子快照）。所有操作通过 threading.Lock 保护。

    当 ``renderer`` 不为 None 时，mj_step 后在同一锁内渲染所有相机，
    图像与关节角度保证来自同一物理状态。

    Args:
        model: MuJoCo MjModel
        sim_freq: 仿真步进频率（Hz）
        renderer: 可选的 CameraRenderer，提供同步渲染
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        sim_freq: float = 500.0,
        renderer: CameraRenderer | None = None,
    ):
        self._model = model
        self._data = mujoco.MjData(model)
        self._sim_freq = sim_freq
        self._dt = 1.0 / sim_freq
        self._renderer = renderer

        self._lock = threading.Lock()
        self._target_qpos = model.qpos0.copy()
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._step_count = 0
        self._last_images: dict[str, np.ndarray] = {}
        self._last_render_step = 0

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

    def get_snapshot(self) -> SimSnapshot:
        """读取当前状态原子快照（控制线程调用，非阻塞）。

        qpos 始终来自当前物理步。图像来自最近一次渲染步（``last_render_step``）；
        由于帧降频，图像的物理状态可能与 qpos 相差最多 ``render_every_n`` 步。
        三路相机之间的图像严格同步（同一次渲染）。
        """
        with self._lock:
            images = {name: img.copy() for name, img in self._last_images.items()}
            return SimSnapshot(
                qpos=self._data.qpos.copy(),
                qvel=self._data.qvel.copy(),
                timestamp=time.time(),
                images=images,
                step_count=self._step_count,
                last_render_step=self._last_render_step,
            )

    def _run(self) -> None:
        """后台线程主循环。"""
        step_dt = self._dt
        next_wakeup = time.perf_counter()

        while not self._shutdown_event.is_set():
            with self._lock:
                self._data.ctrl[:] = self._target_qpos
                mujoco.mj_step(self._model, self._data)

                if self._renderer is not None and self._renderer.should_render(self._step_count):
                    self._last_images = self._renderer.render_all(self._data, self._step_count)
                    self._last_render_step = self._step_count

                self._step_count += 1

            next_wakeup += step_dt
            sleep_time = next_wakeup - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_wakeup = time.perf_counter()
