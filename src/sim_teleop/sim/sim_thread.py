"""MuJoCo 后台仿真线程（ADR-0003）。

守护线程按指定频率（默认 500Hz）持续 mj_step 物理仿真。
主控制线程通过 send_action() 写目标、get_snapshot() 读原子快照，
两者均非阻塞，通过同一锁保护数据一致性。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import mujoco
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SimSnapshot:
    """某一物理时刻的原子状态快照。"""

    qpos: np.ndarray
    qvel: np.ndarray
    timestamp: float


class SimThread:
    """后台 MuJoCo 仿真线程。

    线程以 `sim_freq` Hz 持续步进 mj_step。外部通过 set_target_qpos()
    写入目标关节角度（控制线程调用），通过 get_snapshot() 读取当前状态
    （原子快照）。所有操作通过 threading.Lock 保护。

    Args:
        model: MuJoCo MjModel
        sim_freq: 仿真步进频率（Hz）
    """

    def __init__(self, model: mujoco.MjModel, sim_freq: float = 500.0):
        self._model = model
        self._data = mujoco.MjData(model)
        self._sim_freq = sim_freq
        self._dt = 1.0 / sim_freq

        self._lock = threading.Lock()
        self._target_qpos = model.qpos0.copy()
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None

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
        """读取当前状态原子快照（控制线程调用，非阻塞）。"""
        with self._lock:
            return SimSnapshot(
                qpos=self._data.qpos.copy(),
                qvel=self._data.qvel.copy(),
                timestamp=time.time(),
            )

    def _run(self) -> None:
        """后台线程主循环。"""
        step_dt = self._dt
        next_wakeup = time.perf_counter()

        while not self._shutdown_event.is_set():
            with self._lock:
                self._data.ctrl[:] = self._target_qpos
                mujoco.mj_step(self._model, self._data)

            next_wakeup += step_dt
            sleep_time = next_wakeup - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_wakeup = time.perf_counter()
