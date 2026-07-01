"""声明式场景物体定义。

用户通过 YAML 声明任务物体（box/sphere/cylinder/mesh + 位置 + 颜色 + 摩擦），
框架程序化生成 MJCF，无需手写 XML。

配合 SceneBuilder 使用：SceneBuilder 读取 YAML → SceneConfig
→ to_xml() / to_asset_xml() → 合入场景。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SceneObject:
    """单个任务物体的声明式定义。

    Attributes:
        name: 物体名称（同时也是 MJCF body name 和 mesh asset name）
        type: 几何类型（box / sphere / cylinder / mesh）
        size: 尺寸参数（box=[hx,hy,hz], sphere=[r], cylinder=[r,hh]）；mesh 时忽略
        pos: 世界坐标位置 [x, y, z]（米）
        color: RGBA 颜色，范围 [0, 1]
        friction: MuJoCo friction 参数 [sliding, torsional, rolling]；None 表示用默认
        mesh_path: mesh 文件路径（仅 type=mesh 时需要）
        scale: mesh 缩放 [sx, sy, sz]（仅 type=mesh 时使用）
        dynamic: 是否可移动（True=添加 free joint，物体可被推动并在重置时回到初始位置）
    """

    name: str
    type: str
    size: list[float]
    pos: list[float]
    color: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 1.0])
    friction: list[float] | None = None
    mesh_path: str | None = None
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    dynamic: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SceneObject:
        return cls(
            name=d["name"],
            type=d["type"],
            size=list(d.get("size", [])),
            pos=list(d["pos"]),
            color=list(d.get("color", [0.5, 0.5, 0.5, 1.0])),
            friction=list(d["friction"]) if "friction" in d else None,
            mesh_path=d.get("mesh_path"),
            scale=list(d.get("scale", [1.0, 1.0, 1.0])),
            dynamic=d.get("dynamic", True),
        )

    def to_xml(self) -> str:
        """生成该物体的 MJCF body+geom XML 片段。"""
        pos_str = " ".join(str(p) for p in self.pos)
        color_str = " ".join(str(c) for c in self.color)

        if self.type == "mesh":
            geom_line = f'        <geom type="mesh" mesh="{self.name}" rgba="{color_str}"'
        else:
            size_str = " ".join(str(s) for s in self.size)
            geom_line = f'        <geom type="{self.type}" size="{size_str}" rgba="{color_str}"'

        if self.friction is not None:
            fric_str = " ".join(str(f) for f in self.friction)
            geom_line += f' friction="{fric_str}"'

        parts = [f'      <body name="{self.name}" pos="{pos_str}">']
        if self.dynamic:
            parts.append('        <joint type="free"/>')
        parts.append(geom_line + " />")
        parts.append("      </body>")
        xml = "\n".join(parts)
        logger.debug("SceneObject '%s' XML generated (dynamic=%s)", self.name, self.dynamic)
        return xml

    def to_asset_xml(self) -> str:
        """生成该物体的 MJCF mesh asset 声明（仅 type=mesh 时非空）。"""
        if self.type != "mesh" or self.mesh_path is None:
            return ""
        scale_str = " ".join(str(s) for s in self.scale)
        return f'    <mesh name="{self.name}" file="{self.mesh_path}" scale="{scale_str}"/>'


@dataclass
class TableConfig:
    """桌面配置。"""

    enabled: bool = False
    size: list[float] = field(default_factory=lambda: [0.8, 1.0, 0.02])
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.75])

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TableConfig:
        return cls(
            enabled=d.get("enabled", False),
            size=list(d.get("size", [0.8, 1.0, 0.02])),
            pos=list(d.get("pos", [0.0, 0.0, 0.75])),
        )

    def to_xml(self) -> str:
        """生成桌面 body+geom XML。"""
        size_str = " ".join(str(s) for s in self.size)
        pos_str = " ".join(str(p) for p in self.pos)
        return (
            f'      <body name="table" pos="{pos_str}">\n'
            f'        <geom type="box" size="{size_str}" rgba="0.6 0.5 0.4 1"/>\n'
            f"      </body>"
        )


@dataclass
class SceneConfig:
    """场景物体层配置（不含机械臂）。

    对应 YAML 中 ``scene:`` 段。
    """

    table: TableConfig = field(default_factory=TableConfig)
    objects: list[SceneObject] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SceneConfig:
        cfg = cls(
            table=TableConfig.from_dict(d.get("table", {})),
            objects=[SceneObject.from_dict(o) for o in d.get("objects", [])],
        )
        logger.info(
            "SceneConfig parsed: table=%s, %d objects",
            cfg.table.enabled,
            len(cfg.objects),
        )
        return cfg

    def to_xml(self) -> str:
        """生成场景物体层 XML 片段（桌面 + 所有任务物体）。"""
        parts = []
        if self.table.enabled:
            parts.append(self.table.to_xml())
        for obj in self.objects:
            parts.append(obj.to_xml())
        return "\n".join(parts)

    def to_asset_xml(self) -> str:
        """生成所有 mesh 物体的 asset 声明（无 mesh 时返回空字符串）。"""
        parts = [obj.to_asset_xml() for obj in self.objects if obj.type == "mesh"]
        return "\n".join(p for p in parts if p)
