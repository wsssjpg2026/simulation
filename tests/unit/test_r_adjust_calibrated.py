"""回归测试：R_adjust 标定值锁到真实捕获数据。

标定来源：scripts/calibrate_r_adjust.py 对 get_code 的 base_link 做 3 个正交
运动捕获，得到 r_adjust=[0.0162, 0.2047, 0.9766]（yaw≈56° 为主）。

这是 test_r_adjust_mapping.py（硬编码 Pika -y→+x 假设、构造上自证）所缺失的
"正确测试缝"——锁到真实硬件数据。若有人把 r_adjust 改回旧的 [0,0,π/2]（导致
"推前→偏左" bug），本测试变红。

捕获的 base_link 增量（米，2026-07-03 标定）：
  前 = [+0.1091, -0.1646, +0.0253]
  左 = [+0.1375, +0.1344, +0.0264]
  上 = [+0.0309, -0.0208, +0.2220]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_teleop.math.transforms import pose_to_matrix

# ── 真实标定数据（必须与 configs/jaka_dual_table.yaml 的 r_adjust 一致）──
_CAL_FWD = np.array([0.1091, -0.1646, 0.0253])
_CAL_LEFT = np.array([0.1375, 0.1344, 0.0264])
_CAL_UP = np.array([0.0309, -0.0208, 0.2220])
_CAL_RPY = np.array([0.0162, 0.2047, 0.9766])  # [roll, pitch, yaw]

_CONFIG = Path(__file__).parent.parent.parent / "configs" / "jaka_dual_table.yaml"


def _r_adjust() -> np.ndarray:
    """从标定 rpy 构建 R_adjust（与 SimRobot 用同一 pose_to_matrix）。"""
    return pose_to_matrix(np.zeros(3), _CAL_RPY)[:3, :3]


# ── 映射主分量正确（容忍手部运动的非正交泄漏）───────────────────


def test_forward_maps_to_mujoco_x():
    """真实"向前推"经 R_adjust 后应主分量为 +x。"""
    m = _r_adjust() @ _CAL_FWD
    assert m[0] > 0.15, f"forward should dominate +x, got {m}"
    assert abs(m[1]) < 0.05, f"forward y-leak too large: {m}"
    assert abs(m[2]) < 0.05, f"forward z-leak too large: {m}"


def test_left_maps_to_mujoco_y():
    """真实"向左"经 R_adjust 后应主分量为 +y。"""
    m = _r_adjust() @ _CAL_LEFT
    assert m[1] > 0.15, f"left should dominate +y, got {m}"
    assert abs(m[0]) < 0.08, f"left x-leak too large: {m}"
    assert abs(m[2]) < 0.05, f"left z-leak too large: {m}"


def test_up_maps_to_mujoco_z():
    """真实"向上抬"经 R_adjust 后应主分量为 +z。"""
    m = _r_adjust() @ _CAL_UP
    assert m[2] > 0.15, f"up should dominate +z, got {m}"
    assert abs(m[0]) < 0.10, f"up x-leak too large: {m}"
    assert abs(m[1]) < 0.08, f"up y-leak too large: {m}"


# ── config 一致性（防止 r_adjust 被改回旧值）────────────────────


def test_config_r_adjust_matches_calibration():
    """configs 中的 r_adjust 必须与标定值一致。"""
    import yaml

    with open(_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for side in ("left", "right"):
        rpy = np.array(cfg["robot"]["arms"][side]["r_adjust"])
        np.testing.assert_allclose(
            rpy, _CAL_RPY, atol=1e-4,
            err_msg=f"{side} r_adjust drifted from calibrated value",
        )
