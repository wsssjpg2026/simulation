"""IKSolver 抽象基类 — 可插拔逆运动学求解器。

所有 IK 实现（DLS、MuJoCo minimize、厂商原生等）通过实现此接口接入框架。
通过配置文件选择具体的 solver 类型。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class IKSolver(ABC):
    """逆运动学求解器抽象接口。

    将目标笛卡尔位姿（位置 + 四元数）转换为关节角度。

    实现包括：
    - DLSIKSolver：Damped Least Squares，用 mj_jacSite 算 Jacobian
    - 后续：MuJoCoMinimizeSolver、厂商原生 IK
    """

    @abstractmethod
    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        current_qpos: np.ndarray,
    ) -> np.ndarray:
        """求解逆运动学。

        Args:
            target_pos: 目标位置 [x, y, z]，shape (3,)
            target_quat: 目标四元数 [w, x, y, z]，shape (4,)
            current_qpos: 当前关节角度，shape (n_joints,)

        Returns:
            解算后的关节角度，shape (n_joints,)
        """

    @property
    @abstractmethod
    def n_joints(self) -> int:
        """该 solver 负责的关节数量。"""
