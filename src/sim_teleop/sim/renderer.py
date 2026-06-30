"""统一相机渲染管理（ADR-0004）。

在 sim 线程内、物理步进后、同一把锁保护范围内渲染所有相机。
``CameraRenderer`` 接受一组 ``CameraConfig``，为每个相机创建独立的
``mujoco.Renderer`` 实例（支持不同分辨率），并在调用 ``render_all()`` 时
从同一个 ``mjData`` 状态渲染全部相机——保证三路相机之间严格时间同步。

渲染频率通过帧计数降频实现：sim 线程按 ``sim_freq`` 步进物理，
``render_all`` 仅在 ``step_count % render_every_n == 0`` 时执行实际渲染。
``should_render()`` 让 SimThread 在持有锁时检查是否需要渲染。

``mujoco.Renderer`` 实例延迟到首次 ``render_all()`` 调用时创建，
确保 GL 上下文绑定到 sim 线程（EGL/GLX 上下文有线程亲和性）。
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from sim_teleop.cameras.injector import CameraConfig

logger = logging.getLogger(__name__)


class CameraRenderer:
    """统一相机渲染器。

    为每个相机创建独立的 ``mujoco.Renderer``（因为不同相机可能分辨率不同）。
    所有渲染从调用者提供的同一个 ``mjData`` 状态执行。

    ``mujoco.Renderer`` 实例延迟创建（首次 ``render_all`` 时），确保
    GL 上下文在 sim 线程中初始化——避免跨线程 EGL/GLX context 错误。

    Args:
        model: MuJoCo MjModel（已注入 camera 元素）
        camera_configs: 相机配置列表
        sim_freq: 仿真步进频率（Hz），用于计算降频间隔
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_configs: list[CameraConfig],
        sim_freq: float = 500.0,
    ):
        self._model = model
        self._renderers: dict[str, mujoco.Renderer] = {}
        self._cam_ids: dict[str, int] = {}
        self._shapes: dict[str, tuple[int, int, int]] = {}
        self._render_every_n: dict[str, int] = {}
        self._last_images: dict[str, np.ndarray | None] = {}
        self._configs: dict[str, CameraConfig] = {}
        self._initialized = False

        for cfg in camera_configs:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cfg.name)
            if cam_id < 0:
                logger.error("Camera '%s' not found in model, skipping", cfg.name)
                continue

            self._cam_ids[cfg.name] = cam_id
            self._shapes[cfg.name] = (cfg.height, cfg.width, 3)
            self._render_every_n[cfg.name] = max(1, int(round(sim_freq / cfg.fps)))
            self._last_images[cfg.name] = None
            self._configs[cfg.name] = cfg

        logger.info(
            "CameraRenderer configured: %d cameras, render intervals=%s",
            len(self._cam_ids),
            self._render_every_n,
        )

    def _init_renderers(self) -> None:
        """在 sim 线程中创建 mujoco.Renderer 实例。"""
        for name, cfg in self._configs.items():
            self._renderers[name] = mujoco.Renderer(self._model, cfg.height, cfg.width)
        self._initialized = True
        logger.debug("Renderers lazily initialized in sim thread")

    @property
    def shapes(self) -> dict[str, tuple[int, int, int]]:
        """各相机图像 shape，如 ``{"left_wrist": (480, 640, 3)}``。"""
        return dict(self._shapes)

    def should_render(self, step_count: int) -> bool:
        """根据帧计数判断当前步是否需要渲染（任一相机到期即渲染）。"""
        for every_n in self._render_every_n.values():
            if step_count % every_n == 0:
                return True
        return False

    def render_all(self, data: mujoco.MjData, step_count: int) -> dict[str, np.ndarray]:
        """从同一 mjData 状态渲染**所有**相机。

        始终渲染全部相机（非仅到期相机），保证所有图像严格来自同一物理状态。
        ``should_render`` 控制渲染频率；一旦触发，所有相机一起渲染。

        Args:
            data: MuJoCo MjData（调用者保证同一物理状态）
            step_count: sim 线程当前步计数

        Returns:
            相机名 → 图像数组字典
        """
        if not self._initialized:
            self._init_renderers()

        for name, cfg in self._configs.items():
            renderer = self._renderers[name]
            cam_id = self._cam_ids[name]
            renderer.update_scene(data, cam_id)
            self._last_images[name] = renderer.render()

        return {name: img for name, img in self._last_images.items()}

    def close(self) -> None:
        """释放渲染器 GL 上下文，允许后续 start() 重新初始化。"""
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self._initialized = False
        logger.debug("CameraRenderer closed, GL contexts released")
