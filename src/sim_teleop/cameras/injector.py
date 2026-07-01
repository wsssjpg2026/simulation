"""声明式相机配置 + MJCF 注入。

用户通过 YAML 声明相机（名称、mount_type、挂载目标、宽高、fps），
框架程序化注入 ``<camera>`` 元素到场景 XML，无需手写 XML。

mount_type 行为：
- ``wrist``：相机挂载到指定 body 的局部坐标系（作为 body 子元素），跟随运动
- ``fixed``：相机挂载到 worldbody（世界坐标系固定位置），不跟随任何 body
- ``custom``：与 ``fixed`` 相同（挂载到 worldbody）；预留未来自定义挂载逻辑

配合 SceneBuilder 使用：SceneBuilder 在 ``_inject_environment`` 阶段调用
``inject_cameras`` 将相机元素注入 XML 树。
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """单个相机的声明式配置。

    Attributes:
        name: 相机名称（同时也是 MJCF camera name 和 observation key）
        mount_type: 挂载类型 — ``"wrist"``、``"fixed"`` 或 ``"custom"``
        mount_body: wrist 模式下挂载到的 body 名称（必须存在于场景中）
        pos: 相机位置。wrist 模式为 body 局部坐标；fixed 模式为世界坐标
        quat: 相机朝向四元数 [w, x, y, z]
        width: 图像宽度（像素）
        height: 图像高度（像素）
        fps: 期望渲染帧率（Hz），用于 sim 线程降频
    """

    name: str
    mount_type: str = "fixed"
    mount_body: str | None = None
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    width: int = 640
    height: int = 480
    fps: float = 30.0

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> CameraConfig:
        return cls(
            name=name,
            mount_type=d.get("mount_type", "fixed"),
            mount_body=d.get("mount_body"),
            pos=list(d.get("pos", [0.0, 0.0, 0.0])),
            quat=list(d.get("quat", [1.0, 0.0, 0.0, 0.0])),
            width=int(d.get("width", 640)),
            height=int(d.get("height", 480)),
            fps=float(d.get("fps", 30.0)),
        )

    @classmethod
    def list_from_dict(cls, cameras_dict: dict[str, Any]) -> list[CameraConfig]:
        """从 YAML ``cameras:`` 段解析出 CameraConfig 列表。"""
        configs = [cls.from_dict(name, cfg) for name, cfg in cameras_dict.items()]
        logger.info("Parsed %d camera configs: %s", len(configs), [c.name for c in configs])
        return configs


def inject_cameras(worldbody: ET.Element, cameras: list[CameraConfig]) -> None:
    """将 camera 元素注入 worldbody XML 子树。

    wrist 相机挂载为指定 body 的子元素；fixed 相机挂载为 worldbody 的子元素。

    Args:
        worldbody: MJCF worldbody XML 元素
        cameras: 相机配置列表
    """
    for cam in cameras:
        if cam.mount_type == "wrist":
            _inject_wrist_camera(worldbody, cam)
        elif cam.mount_type in ("fixed", "custom"):
            _inject_fixed_camera(worldbody, cam)
        else:
            logger.warning(
                "Camera '%s' has unknown mount_type '%s', skipping",
                cam.name,
                cam.mount_type,
            )


def _make_camera_element(cam: CameraConfig) -> ET.Element:
    """创建 ``<camera>`` XML 元素。"""
    el = ET.Element("camera")
    el.set("name", cam.name)
    el.set("pos", " ".join(str(v) for v in cam.pos))
    el.set("quat", " ".join(str(v) for v in cam.quat))
    el.set("mode", "fixed")
    return el


def _inject_wrist_camera(worldbody: ET.Element, cam: CameraConfig) -> None:
    """将 wrist 相机注入为 mount_body 的子元素。"""
    if cam.mount_body is None:
        logger.warning("Wrist camera '%s' has no mount_body, skipping", cam.name)
        return

    target_body = _find_body(worldbody, cam.mount_body)
    if target_body is None:
        logger.warning(
            "Camera '%s': mount_body '%s' not found in scene, skipping",
            cam.name,
            cam.mount_body,
        )
        return

    cam_el = _make_camera_element(cam)
    target_body.append(cam_el)
    logger.debug(
        "Injected wrist camera '%s' onto body '%s'",
        cam.name,
        cam.mount_body,
    )


def _inject_fixed_camera(worldbody: ET.Element, cam: CameraConfig) -> None:
    """将 fixed 相机注入为 worldbody 的子元素。"""
    cam_el = _make_camera_element(cam)
    worldbody.append(cam_el)
    logger.debug(
        "Injected fixed camera '%s' at pos=%s",
        cam.name,
        cam.pos,
    )


def _find_body(parent: ET.Element, name: str) -> ET.Element | None:
    """在 XML 树中按 name 查找 body 元素。"""
    for body in parent.iter("body"):
        if body.get("name") == name:
            return body
    return None
