"""SE3 变换和增量控制公式的单元测试。

验证数学正确性，不依赖 MuJoCo。
覆盖：xyzrpy↔matrix 转换、矩阵乘法/逆、增量 ΔT 计算、Result 公式。
"""

import numpy as np

from sim_teleop.math.transforms import (
    apply_scale,
    compute_delta,
    compute_result,
    invert,
    matmul,
    matrix_to_pose,
    pose_to_matrix,
    quat_to_rpy,
)

# ── pose_to_matrix / matrix_to_pose ──────────────────────────────


class TestPoseToMatrix:
    def test_identity_pose(self):
        """零位姿 → 单位矩阵。"""
        pos = np.array([0.0, 0.0, 0.0])
        rpy = np.array([0.0, 0.0, 0.0])
        T = pose_to_matrix(pos, rpy)
        np.testing.assert_allclose(T, np.eye(4))

    def test_pure_translation(self):
        """纯平移 → 矩阵左上角 3x3 单位、平移列正确。"""
        pos = np.array([1.0, 2.0, 3.0])
        rpy = np.array([0.0, 0.0, 0.0])
        T = pose_to_matrix(pos, rpy)
        np.testing.assert_allclose(T[:3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(T[:3, :3], np.eye(3))

    def test_pure_rotation_z(self):
        """绕 z 轴旋转 90°。"""
        pos = np.array([0.0, 0.0, 0.0])
        rpy = np.array([0.0, 0.0, np.pi / 2])
        T = pose_to_matrix(pos, rpy)
        expected_rot = np.array([
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        np.testing.assert_allclose(T[:3, :3], expected_rot, atol=1e-10)

    def test_round_trip(self):
        """pose → matrix → pose 往返一致。"""
        pos = np.array([0.3, -0.1, 0.5])
        rpy = np.array([0.2, -0.3, 0.4])
        T = pose_to_matrix(pos, rpy)
        pos2, rpy2 = matrix_to_pose(T)
        np.testing.assert_allclose(pos2, pos, atol=1e-10)
        np.testing.assert_allclose(rpy2, rpy, atol=1e-6)


# ── matmul / invert ──────────────────────────────────────────────


class TestMatmulInvert:
    def test_matmul_identity(self):
        """T * I = T。"""
        T = pose_to_matrix([1, 2, 3], [0.1, 0.2, 0.3])
        result = matmul(T, np.eye(4))
        np.testing.assert_allclose(result, T)

    def test_matmul_two_translations(self):
        """两次平移叠加。"""
        T1 = pose_to_matrix([1, 0, 0], [0, 0, 0])
        T2 = pose_to_matrix([0, 2, 0], [0, 0, 0])
        T12 = matmul(T1, T2)
        np.testing.assert_allclose(T12[:3, 3], [1, 2, 0])

    def test_invert_identity(self):
        """inv(I) = I。"""
        np.testing.assert_allclose(invert(np.eye(4)), np.eye(4))

    def test_invert_is_inverse(self):
        """inv(T) * T = I。"""
        T = pose_to_matrix([0.5, -0.2, 0.3], [0.1, -0.2, 0.3])
        T_inv = invert(T)
        np.testing.assert_allclose(matmul(T, T_inv), np.eye(4), atol=1e-10)
        np.testing.assert_allclose(matmul(T_inv, T), np.eye(4), atol=1e-10)

    def test_invert_pure_translation(self):
        """纯平移的逆 = 反向平移。"""
        T = pose_to_matrix([1, 2, 3], [0, 0, 0])
        T_inv = invert(T)
        np.testing.assert_allclose(T_inv[:3, 3], [-1, -2, -3])


# ── compute_delta (增量 ΔT = inv(T_begin) * T_end) ────────────────


class TestComputeDelta:
    def test_identity_when_begin_equals_end(self):
        """T_begin == T_end → ΔT = I。"""
        T_begin = pose_to_matrix([0.3, 0.1, 0.2], [0.1, 0.2, 0.3])
        T_end = T_begin.copy()
        dT = compute_delta(T_begin, T_end)
        np.testing.assert_allclose(dT, np.eye(4), atol=1e-10)

    def test_pure_translation_delta(self):
        """纯平移增量。T_begin 在原点，T_end 平移 [0.1, 0, 0] → ΔT 平移 [0.1, 0, 0]。"""
        T_begin = np.eye(4)
        T_end = pose_to_matrix([0.1, 0, 0], [0, 0, 0])
        dT = compute_delta(T_begin, T_end)
        np.testing.assert_allclose(dT[:3, 3], [0.1, 0, 0], atol=1e-10)

    def test_constant_offset_cancels(self):
        """常量偏移在增量中消去：T_end = T_begin * R → ΔT = R。"""
        offset = pose_to_matrix([0.172, 0, 0], [0, 0, 0])
        movement = pose_to_matrix([0.05, 0, 0], [0, 0, 0])
        T_begin = matmul(offset, np.eye(4))
        T_end = matmul(offset, movement)
        dT = compute_delta(T_begin, T_end)
        np.testing.assert_allclose(dT, movement, atol=1e-10)


# ── apply_scale ──────────────────────────────────────────────────


class TestApplyScale:
    def test_scale_translation(self):
        """缩放因子只作用于平移部分，旋转不变。"""
        T = pose_to_matrix([0.1, 0.2, 0.3], [0, 0, np.pi / 4])
        s = 2.0
        T_scaled = apply_scale(T, s)
        np.testing.assert_allclose(T_scaled[:3, 3], [0.2, 0.4, 0.6])
        np.testing.assert_allclose(T_scaled[:3, :3], T[:3, :3])

    def test_scale_identity(self):
        """缩放单位矩阵 = 单位矩阵。"""
        T_scaled = apply_scale(np.eye(4), 3.0)
        np.testing.assert_allclose(T_scaled, np.eye(4))


# ── compute_result (Result = T_zero * inv(R_adjust) * Scale(ΔT, s) * R_adjust) ─


class TestComputeResult:
    def test_identity_result_when_delta_is_identity(self):
        """ΔT = I → Result = T_zero。"""
        T_zero = pose_to_matrix([0.4, 0.0, 0.3], [0, 0, 0])
        dT = np.eye(4)
        R_adjust = np.eye(4)
        result = compute_result(T_zero, dT, R_adjust, scale=1.0)
        np.testing.assert_allclose(result, T_zero, atol=1e-10)

    def test_result_uses_t_zero_as_base(self):
        """Result 的旋转部分 = T_zero 的旋转（当 ΔT 纯平移、R_adjust=I 时）。"""
        T_zero = pose_to_matrix([0.4, 0.0, 0.3], [0, 0, np.pi / 2])
        dT = pose_to_matrix([0.1, 0, 0], [0, 0, 0])
        R_adjust = np.eye(4)
        result = compute_result(T_zero, dT, R_adjust, scale=1.0)
        np.testing.assert_allclose(result[:3, :3], T_zero[:3, :3])

    def test_result_applies_scale(self):
        """scale=2.0 → 平移增量翻倍。"""
        T_zero = pose_to_matrix([0.0, 0.0, 0.0], [0, 0, 0])
        dT = pose_to_matrix([0.1, 0.0, 0.0], [0, 0, 0])
        R_adjust = np.eye(4)
        result = compute_result(T_zero, dT, R_adjust, scale=2.0)
        np.testing.assert_allclose(result[:3, 3], [0.2, 0.0, 0.0], atol=1e-10)

    def test_result_with_r_adjust_identity_equals_simple_formula(self):
        """R_adjust=I 时 Result = T_zero * Scale(ΔT, s)。"""
        T_zero = pose_to_matrix([0.3, 0.1, 0.2], [0.1, 0.2, 0.3])
        dT = pose_to_matrix([0.05, -0.03, 0.01], [0.01, -0.02, 0.03])
        R_adjust = np.eye(4)
        s = 1.5

        result = compute_result(T_zero, dT, R_adjust, s)
        expected = matmul(T_zero, apply_scale(dT, s))
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_result_with_nontrivial_r_adjust_translation(self):
        """非平凡 R_adjust 时，平移增量在调整坐标系中变换。

        R_adjust 绕 z 旋转 90°，ΔT 纯 x 平移 → Result 中增量变为 y 方向。
        """
        T_zero = pose_to_matrix([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        dT = pose_to_matrix([0.1, 0.0, 0.0], [0.0, 0.0, 0.0])
        R_adjust = pose_to_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2])
        result = compute_result(T_zero, dT, R_adjust, scale=1.0)
        # inv(Rz(90°)) * [0.1,0,0] → [0, -0.1, 0]
        np.testing.assert_allclose(result[:3, 3], [0.0, -0.1, 0.0], atol=1e-10)

    def test_result_with_nontrivial_r_adjust_preserves_formula(self):
        """验证 Result = T_zero * inv(R) * Scale(ΔT, s) * R 数学正确性。

        用数值方式构造期望值，独立于 compute_result 的实现。
        """
        T_zero = pose_to_matrix([0.3, 0.1, 0.2], [0.1, 0.0, 0.0])
        dT = pose_to_matrix([0.05, 0.0, 0.0], [0.0, 0.2, 0.0])
        R_adjust = pose_to_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 4])
        s = 2.0

        result = compute_result(T_zero, dT, R_adjust, s)

        # 手动构建期望值
        scaled = apply_scale(dT, s)
        expected = matmul(
            T_zero,
            matmul(matmul(invert(R_adjust), scaled), R_adjust),
        )
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_r_adjust_rotation_changes_result(self):
        """R_adjust 旋转和单位矩阵给出不同结果。"""
        T_zero = pose_to_matrix([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        dT = pose_to_matrix([0.1, 0.0, 0.0], [0.0, 0.0, 0.0])
        R_identity = np.eye(4)
        R_rotated = pose_to_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 3])

        result_id = compute_result(T_zero, dT, R_identity, scale=1.0)
        result_rot = compute_result(T_zero, dT, R_rotated, scale=1.0)

        assert not np.allclose(result_id, result_rot)


class TestQuatToRpy:
    def test_identity_quat(self):
        """单位四元数 → rpy 全零。"""
        rpy = quat_to_rpy(np.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(rpy, [0.0, 0.0, 0.0], atol=1e-10)

    def test_pure_roll(self):
        """绕 x 轴旋转 90° → roll=π/2。"""
        angle = np.pi / 2
        quat = np.array([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0])
        rpy = quat_to_rpy(quat)
        np.testing.assert_allclose(rpy[0], angle, atol=1e-6)

    def test_pure_pitch(self):
        """绕 y 轴旋转 90° → pitch=π/2。"""
        angle = np.pi / 2
        quat = np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])
        rpy = quat_to_rpy(quat)
        np.testing.assert_allclose(rpy[1], angle, atol=1e-6)

    def test_pure_yaw(self):
        """绕 z 轴旋转 90° → yaw=π/2。"""
        angle = np.pi / 2
        quat = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
        rpy = quat_to_rpy(quat)
        np.testing.assert_allclose(rpy[2], angle, atol=1e-6)

    def test_round_trip_with_pose_to_matrix(self):
        """quat → rpy → matrix → rpy 往返一致。"""
        quat = np.array([0.8, 0.1, -0.2, 0.3])
        quat = quat / np.linalg.norm(quat)
        rpy1 = quat_to_rpy(quat)
        T = pose_to_matrix(np.zeros(3), rpy1)
        _, rpy2 = matrix_to_pose(T)
        np.testing.assert_allclose(rpy1, rpy2, atol=1e-6)
