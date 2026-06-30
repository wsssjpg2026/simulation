"""声明式场景物体定义。

用户通过 YAML 声明任务物体（box/sphere/cylinder + 位置 + 颜色 + 摩擦），
框架程序化生成 MJCF，无需手写 XML。

配合 SceneBuilder 使用：SceneBuilder 读取 YAML → SceneConfig → to_xml() → 合入场景。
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
        name: 物体名称（同时也是 MJCF body name）
        type: 几何类型（box / sphere / cylinder）
        size: 尺寸参数（box=[hx,hy,hz], sphere=[r], cylinder=[r,hh]）
        pos: 世界坐标位置 [x, y, z]（米）
        color: RGBA 颜色，范围 [0, 1]
        friction: MuJoCo friction 参数 [sliding, torsional, rolling]；None 表示用默认
    """

    name: str
    type: str
    size: list[float]
    pos: list[float]
    color: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 1.0])
    friction: list[float] | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SceneObject:
        return cls(
            name=d["name"],
            type=d["type"],
            size=list(d["size"]),
            pos=list(d["pos"]),
            color=list(d.get("color", [0.5, 0.5, 0.5, 1.0])),
            friction=list(d["friction"]) if "friction" in d else None,
        )

    def to_xml(self) -> str:
        """生成该物体的 MJCF body+geom XML 片段。"""
        size_str = " ".join(str(s) for s in self.size)
        pos_str = " ".join(str(p) for p in self.pos)
        color_str = " ".join(str(c) for c in self.color)
        parts = [
            f'      <body name="{self.name}" pos="{pos_str}">',
            f'        <geom type="{self.type}" size="{size_str}" rgba="{color_str}"',
        ]
        if self.friction is not None:
            fric_str = " ".join(str(f) for f in self.friction)
            parts.append(f'          friction="{fric_str}"')
        parts.append("        />")
        parts.append("      </body>")
        xml = "\n".join(parts)
        logger.debug("SceneObject '%s' XML generated", self.name)
        return xml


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
        return cls(
            table=TableConfig.from_dict(d.get("table", {})),
            objects=[SceneObject.from_dict(o) for o in d.get("objects", [])],
        )

    def to_xml(self) -> str:
        """生成场景物体层 XML 片段（桌面 + 所有任务物体）。"""
        parts = []
        if self.table.enabled:
            parts.append(self.table.to_xml())
        for obj in self.objects:
            parts.append(obj.to_xml())
        return "\n".join(parts)
