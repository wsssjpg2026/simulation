"""关节超限检测（Issue 008）。

每个关节可配置安全范围；``None`` 时从 MJCF joint range 自动读取。
sim 线程或 send_action 每步（或可配置频率）调用 check()，
超限返回违规关节列表。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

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
    kind: Literal["lower", "upper"]

    def format_warning(self, tag: str) -> str:
        """生成统一的超限 WARNING 文本。

        Args:
            tag: 来源标签，区分触发点（如 ``"sim"`` 线程 / ``"IK"`` 预检）

        Returns:
            形如 ``Joint limit [sim]: joint1 value=4.0000 upper limit=3.1400``
        """
        return (
            f"Joint limit [{tag}]: {self.joint_name} "
            f"value={self.value:.4f} {self.kind} limit={self.limit:.4f}"
        )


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
        self._skip: set[str] = set()

        qpos_adr: list[int] = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' not found in model")
            qpos_adr.append(int(model.jnt_qposadr[jid]))
            if name in custom_limits and custom_limits[name] is not None:
                self._limits[name] = custom_limits[name]
            elif model.jnt_limited[jid]:
                low = float(model.jnt_range[jid, 0])
                high = float(model.jnt_range[jid, 1])
                self._limits[name] = (low, high)
            else:
                logger.warning(
                    "Joint '%s' is unlimited (no MJCF range); "
                    "skipping limit checks for it",
                    name,
                )
                self._skip.add(name)

        self._qpos_adr = np.array(qpos_adr, dtype=int)

        logger.debug(
            "JointLimitMonitor initialized for %d joints: %s",
            len(self._joint_names),
            self._limits,
        )

    @property
    def limits(self) -> dict[str, tuple[float, float]]:
        """已解析的关节限位字典（自定义覆盖 + MJCF 自动读取后）。

        未声明 ``limited`` 的关节不在此字典中（其限位检测被跳过）。
        """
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
            if name in self._skip:
                continue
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

    def check_full(self, full_qpos: np.ndarray) -> list[JointLimitViolation]:
        """从完整 qpos 向量中提取受监控关节并检查超限。

        封装 ``qpos_adr`` 索引细节，避免调用方深入 monitor 内部
        （Feature Envy 修复）。等价于 ``check(full_qpos[qpos_adr])``。

        Args:
            full_qpos: 完整 qpos 向量（长度 = model.nq）
        """
        return self.check(full_qpos[self._qpos_adr])
