"""关节超限检测（Issue 008）。

每个关节可配置安全范围；``None`` 时从 MJCF joint range 自动读取。
sim 线程或 send_action 每步（或可配置频率）调用 check()，
超限返回违规关节列表。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mujoco
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class JointLimitViolation:
    """单个关节的超限违规。

    Attributes:
        joint_name: 关节名称
        value: 当前关节角度值
        limit: 被违反的限位值（lower 或 upper）
        kind: 违规类型 — ``"lower"`` 或 ``"upper"``
    """

    joint_name: str
    value: float
    limit: float
    kind: str  # "lower" | "upper"


class JointLimitMonitor:
    """关节超限检测器。

    初始化时读取 MJCF joint range（或使用自定义限位覆盖），
    之后每次 check() 比较关节角度值是否超限。

    Args:
        model: MuJoCo MjModel
        joint_names: 关节名称列表（顺序与 qpos 值数组对应）
        custom_limits: 自定义限位 {joint_name: (low, high) | None}；
            None 表示从 MJCF 自动读取
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: list[str],
        custom_limits: dict[str, tuple[float, float] | None] | None = None,
    ):
        self._joint_names = list(joint_names)
        custom_limits = custom_limits or {}
        self._limits: dict[str, tuple[float, float]] = {}

        qpos_adr: list[int] = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' not found in model")
            qpos_adr.append(int(model.jnt_qposadr[jid]))
            if name in custom_limits and custom_limits[name] is not None:
                self._limits[name] = custom_limits[name]
            else:
                low = float(model.jnt_range[jid, 0])
                high = float(model.jnt_range[jid, 1])
                self._limits[name] = (low, high)

        self._qpos_adr = np.array(qpos_adr, dtype=int)

        logger.debug(
            "JointLimitMonitor initialized for %d joints: %s",
            len(self._joint_names),
            {n: self._limits[n] for n in self._joint_names},
        )

    @property
    def limits(self) -> dict[str, tuple[float, float]]:
        """已解析的关节限位字典（自定义覆盖 + MJCF 自动读取后）。"""
        return dict(self._limits)

    @property
    def qpos_adr(self) -> np.ndarray:
        """各关节在完整 qpos 向量中的地址索引。"""
        return self._qpos_adr

    def check(self, qpos_values: np.ndarray) -> list[JointLimitViolation]:
        """检查关节角度是否超限。

        Args:
            qpos_values: 关节角度数组，顺序与构造时传入的 joint_names 一致

        Returns:
            违规列表（空列表表示全部在限位内）

        Raises:
            ValueError: qpos_values 长度与 joint_names 不一致
        """
        if len(qpos_values) != len(self._joint_names):
            raise ValueError(
                f"qpos_values length {len(qpos_values)} != "
                f"joint_names length {len(self._joint_names)}"
            )
        violations: list[JointLimitViolation] = []
        for name, value in zip(self._joint_names, qpos_values):
            low, high = self._limits[name]
            val = float(value)
            if val < low:
                violations.append(
                    JointLimitViolation(name, val, low, "lower")
                )
            elif val > high:
                violations.append(
                    JointLimitViolation(name, val, high, "upper")
                )
        return violations
