"""安全监控配置数据类（Issue 008）。

从 YAML ``safety:`` 段解析为类型安全的 dataclass。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SafetyConfig:
    """安全监控配置。

    Attributes:
        joint_limits_enabled: 是否启用关节超限检测
        joint_custom_limits: 每关节自定义限位 {joint_name: (low, high) | None}；
            None 表示从 MJCF joint range 自动读取
        collision_enabled: 是否启用穿透检测
        penetration_warning_threshold: 穿透深度警告阈值（米）
        safety_check_interval: sim 线程安全检测间隔（步数，最小为 1）
        debug_log_interval: sim 线程 DEBUG 关节角度日志间隔（步数，最小为 1）
        ik_log_interval: IK 求解时间记录间隔（send_action 调用次数，最小为 1）
    """

    joint_limits_enabled: bool = True
    joint_custom_limits: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    collision_enabled: bool = True
    penetration_warning_threshold: float = 0.001
    safety_check_interval: int = 1
    debug_log_interval: int = 100
    ik_log_interval: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> SafetyConfig:
        """从 YAML ``safety:`` 段解析。

        支持双臂结构（left/right 子字典）和单臂直接键。
        """
        if d is None:
            return cls()

        jl = d.get("joint_limits", {})
        col = d.get("collision_monitor", {})

        custom: dict[str, tuple[float, float] | None] = {}
        for key, val in jl.items():
            if key == "enabled":
                continue
            if isinstance(val, dict):
                for jname, jlimit in val.items():
                    custom[jname] = tuple(jlimit) if jlimit is not None else None
            elif isinstance(val, (list, tuple)):
                custom[key] = tuple(val)
            elif val is None:
                custom[key] = None

        return cls(
            joint_limits_enabled=jl.get("enabled", True),
            joint_custom_limits=custom,
            collision_enabled=col.get("enabled", True),
            penetration_warning_threshold=float(
                col.get("penetration_warning_threshold", 0.001)
            ),
            safety_check_interval=max(1, int(d.get("safety_check_interval", 1))),
            debug_log_interval=max(1, int(d.get("debug_log_interval", 100))),
            ik_log_interval=max(1, int(d.get("ik_log_interval", 30))),
        )
