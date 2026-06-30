"""SE3 坐标变换和增量控制公式。

提供齐次变换矩阵的操作：xyzrpy↔matrix 转换、矩阵乘法、逆矩阵、
增量 ΔT 计算、运动缩放、Result 公式（ADR-0002）。

约定：
- 四元数格式 [w, x, y, z]（MuJoCo / Pika SDK 约定）
- rpy = roll-pitch-yaw，按 Rz * Ry * Rx 外旋顺序
"""

from __future__ import annotations

import mujoco
import numpy as np


def _mat_to_rpy(R: np.ndarray) -> np.ndarray:
    """从 3×3 旋转矩阵提取 [roll, pitch, yaw]（Rz·Ry·Rx 外旋顺序）。"""
    pitch = np.arctan2(-R[2, 0], np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def quat_to_matrix(position: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """从 position + quaternion [w,x,y,z] 直接构建 4×4 齐次变换矩阵。"""
    T = np.eye(4)
    T[:3, 3] = position
    mat_flat = np.zeros(9)
    mujoco.mju_quat2Mat(mat_flat, quat)
    T[:3, :3] = mat_flat.reshape(3, 3)
    return T


def quat_to_rpy(quat: np.ndarray) -> np.ndarray:
    """将四元数 [w,x,y,z] 转为 rpy [roll, pitch, yaw]。

    用 MuJoCo 函数做 quat→matrix，再从旋转矩阵提取 rpy
    （Rz·Ry·Rx 外旋顺序），确保与 pose_to_matrix 的约定一致。
    """
    mat_flat = np.zeros(9)
    mujoco.mju_quat2Mat(mat_flat, quat)
    return _mat_to_rpy(mat_flat.reshape(3, 3))


def pose_to_matrix(
    position: np.ndarray,
    rpy: np.ndarray,
) -> np.ndarray:
    """将 xyz + rpy 转为 4×4 齐次变换矩阵。

    Args:
        position: [x, y, z] 平移
        rpy: [roll, pitch, yaw] 欧拉角（rad），按 Rz * Ry * Rx 外旋

    Returns:
        4×4 齐次变换矩阵
    """
    rx, ry, rz = rpy
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    # Rz * Ry * Rx
    R = np.array([
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ])

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = position
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将 4×4 齐次变换矩阵转为 xyz + rpy。

    Args:
        T: 4×4 齐次变换矩阵

    Returns:
        position: [x, y, z]
        rpy: [roll, pitch, yaw]（rad）
    """
    position = T[:3, 3].copy()
    rpy = _mat_to_rpy(T[:3, :3])
    return position, rpy


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """齐次变换矩阵乘法 A * B。"""
    return A @ B


def invert(T: np.ndarray) -> np.ndarray:
    """齐次变换矩阵的逆（旋转用转置，避免通用求逆的数值问题）。"""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def compute_delta(T_begin: np.ndarray, T_end: np.ndarray) -> np.ndarray:
    """计算增量 ΔT = inv(T_begin) * T_end（ADR-0002）。

    这是纯 Pika 侧增量，机械臂无关。常量偏移在增量中自动消去。
    """
    return matmul(invert(T_begin), T_end)


def apply_scale(T: np.ndarray, scale: float) -> np.ndarray:
    """对变换矩阵的平移部分施加缩放因子，旋转不变。"""
    T_scaled = T.copy()
    T_scaled[:3, 3] *= scale
    return T_scaled


def compute_result(
    T_zero: np.ndarray,
    delta_T: np.ndarray,
    R_adjust: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """计算目标位姿 Result = T_zero * inv(R_adjust) * Scale(ΔT, s) * R_adjust（ADR-0002）。

    Args:
        T_zero: episode 开始时机械臂末端位姿（世界坐标系）
        delta_T: Pika 侧增量 ΔT = inv(T_begin) * T_end
        R_adjust: 坐标系对齐旋转矩阵
        scale: 运动缩放因子

    Returns:
        目标笛卡尔位姿（4×4 齐次变换矩阵）
    """
    scaled_delta = apply_scale(delta_T, scale)
    adjusted = matmul(matmul(invert(R_adjust), scaled_delta), R_adjust)
    return matmul(T_zero, adjusted)
