"""物体穿透检测（Issue 008）。

检测 MuJoCo 物理仿真中的物体穿透（contact penetration depth）。
sim 线程每步（或可配置频率）调用 check()，超过阈值返回穿透物体对列表。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mujoco

logger = logging.getLogger(__name__)


@dataclass
class PenetrationViolation:
    """单对物体的穿透违规。

    Attributes:
        geom1_name: 第一个几何体名称
        geom2_name: 第二个几何体名称
        depth: 穿透深度（米，正值 = 实际穿透量）
    """

    geom1_name: str
    geom2_name: str
    depth: float

    def format_warning(self) -> str:
        """生成统一的穿透 WARNING 文本。

        Returns:
            形如 ``Penetration: box_a <-> box_b, depth=0.0123m``
        """
        return f"Penetration: {self.geom1_name} <-> {self.geom2_name}, depth={self.depth:.4f}m"


class CollisionMonitor:
    """物体穿透检测器。

    遍历 MuJoCo 的 contact 列表，检查穿透深度是否超过警告阈值。

    Args:
        model: MuJoCo MjModel
        warning_threshold: 穿透深度警告阈值（米）。contact.dist 为负值
            表示穿透；|dist| 超过阈值时记录为违规。
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        warning_threshold: float = 0.001,
    ):
        if warning_threshold < 0:
            raise ValueError(
                f"warning_threshold must be non-negative, got {warning_threshold}"
            )
        self._model = model
        self._warning_threshold = warning_threshold
        logger.debug(
            "CollisionMonitor initialized: threshold=%.4fm", warning_threshold
        )

    def check(self, data: mujoco.MjData) -> list[PenetrationViolation]:
        """检查当前 MjData 中的接触穿透。

        Args:
            data: MuJoCo MjData（需已执行 mj_step 或 mj_forward）

        Returns:
            穿透违规列表（空列表表示无超阈值穿透）
        """
        violations: list[PenetrationViolation] = []
        for i in range(data.ncon):
            contact = data.contact[i]
            dist = contact.dist
            if dist < -self._warning_threshold:
                penetration = -dist
                g1, g2 = contact.geom1, contact.geom2
                name1 = self._model.geom(g1).name or f"geom_{g1}"
                name2 = self._model.geom(g2).name or f"geom_{g2}"
                violations.append(
                    PenetrationViolation(name1, name2, penetration)
                )
        return violations
