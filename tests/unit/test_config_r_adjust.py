"""配置 r_adjust 的结构不变量测试（与具体标定值无关）。

设计原则：**不绑定某次标定的具体数值**。r_adjust 会随基站物理安装、数据源
（get_code vs pika_double_locator）变化而重做标定；硬编码某次标定的 rpy /
捕获增量，会让测试在合法重标定后误红——标定结果本就该允许变。

方向映射正确性（"推前 → +x"、"左移 → +y"、"上抬 → +z"）本质是一次硬件测量，
没有当次真实捕获数据就无法检验。它在标定时刻由 ``scripts/calibrate_r_adjust.py``
**当场**用当次捕获的增量验证（打印 ``R_adjust @ 前 = ... (期望 +x)``），属
标定/硬件时刻的检查，不是单元测试应当锁的东西。

本文件只测与标定值无关的结构不变量：
1. r_adjust 解析为合法旋转矩阵（正交 + 右手系）—— 防拼写错误 / 退化值 / 长度错
2. r_adjust 不等于未经验证的旧默认 [0, 0, π/2]（get_code 下导致"推前→偏左"）——
   任何针对 get_code base_link 的真实重标定都会偏离此值，故此断言对合法重标定
   鲁棒，只在有人改回未验证旧默认时变红
3. 左右臂 r_adjust 一致（共用同一 base_link，标定脚本对两臂写同一值）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_teleop.math.transforms import pose_to_matrix

_CONFIG = Path(__file__).parent.parent.parent / "configs" / "jaka_dual_table.yaml"
# 未经验证的旧默认（给 pika_double_locator 调的，从未拿 get_code 真机验证，
# 在 get_code 下造成"推前→偏左"）。见 ADR-0007、Issue 11。
_LEGACY_UNVERIFIED = np.array([0.0, 0.0, np.pi / 2])


def _load_r_adjust(side: str) -> np.ndarray:
    """从 JAKA config 读取指定臂的 r_adjust [roll, pitch, yaw]。"""
    import yaml

    with open(_CONFIG) as f:
        cfg = yaml.safe_load(f)
    return np.array(cfg["robot"]["arms"][side]["r_adjust"], dtype=float)


def _to_rotation(rpy: np.ndarray) -> np.ndarray:
    """rpy → 3x3 旋转矩阵（与 SimRobot 用同一 pose_to_matrix）。"""
    return pose_to_matrix(np.zeros(3), rpy)[:3, :3]


class TestConfigRAdjustInvariants:
    """与具体标定值无关的 r_adjust 结构不变量。"""

    def test_r_adjust_is_valid_rotation(self):
        """r_adjust 必须解析为正交 + 右手系旋转矩阵。

        防御：拼写错误、列表长度不对、NaN、退化值（如全零）、反射（det=-1）。
        与标定值无关——任何合法标定结果都是合法旋转。
        """
        for side in ("left", "right"):
            R = _to_rotation(_load_r_adjust(side))
            np.testing.assert_allclose(
                R @ R.T, np.eye(3), atol=1e-6,
                err_msg=f"{side} r_adjust not orthonormal",
            )
            assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6), (
                f"{side} r_adjust det={np.linalg.det(R):.6f}, expected +1 "
                "(reflection / left-handed)"
            )

    def test_r_adjust_not_legacy_unverified_default(self):
        """r_adjust 不得等于未经验证的旧默认 [0, 0, π/2]。

        旧 [0,0,π/2] 是给 pika_double_locator（IMU 融合）调的，从未拿 get_code
        真机验证，在 get_code 下导致"推前→偏左"（ADR-0007、Issue 11）。

        本断言对合法重标定鲁棒：任何针对 get_code base_link 的真实标定都会得到
        不同值（base_link 朝向由基站物理安装决定，恰好等于 [0,0,π/2] 的概率为
        零）。它只在有人把 r_adjust 改回这个未验证旧默认时变红——这正是原始
        test_r_adjust_calibrated 想保护的真实回归。
        """
        for side in ("left", "right"):
            rpy = _load_r_adjust(side)
            assert not np.allclose(rpy, _LEGACY_UNVERIFIED, atol=1e-3), (
                f"{side} r_adjust == 未验证旧默认 [0,0,π/2]；若用 get_code，请跑 "
                "scripts/calibrate_r_adjust.py 针对 base_link 重新标定"
            )

    def test_both_arms_share_r_adjust(self):
        """左右臂共用同一 base_link，r_adjust 必须一致。

        标定脚本对两臂写同一组值（两臂基站在同一固定帧下）。若仅改了一臂，
        往往是手误编辑。
        """
        left = _load_r_adjust("left")
        right = _load_r_adjust("right")
        np.testing.assert_allclose(
            left, right, atol=1e-6,
            err_msg="left/right r_adjust drifted apart (should share base_link)",
        )
