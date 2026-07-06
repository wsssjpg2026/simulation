#!/usr/bin/env python
"""R_adjust 标定脚本 — 为 get_code 的 TF base_link 坐标系校准 R_adjust。

背景：configs 里的 r_adjust=[0,0,π/2] 是给 pika_double_locator（IMU 融合）
调的、且从未拿真机验证过。改用 get_code（纯光学 /tf）后，base_link 的轴朝向
不同，导致"推前→臂左"。本脚本通过 3 个正交运动捕获 base_link 增量，算出把
   base_link 前/左/上  →  MuJoCo +x/+y/+z
的 R_adjust（[roll, pitch, yaw]），并**自动写回** configs/...yaml（保留注释、
备份 .bak）。

用法（需先启动 start_pika_sim.sh，get_code 在发 /tf）：
    conda activate mujoco
    python scripts/calibrate_r_adjust.py            # 默认左手 (pika_L_code)，写默认 config
    python scripts/calibrate_r_adjust.py right      # 右手
    python scripts/calibrate_r_adjust.py --config PATH  # 自定义 config

流程：每个方向都"在起点静止按回车 → 做动作后静止按回车"，脚本取两帧位移差。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

try:
    import rospy
    import tf2_ros
except ImportError as e:  # pragma: no cover
    print(f"需要 ROS 环境: {e}", file=sys.stderr)
    sys.exit(1)

from sim_teleop.calibration import write_r_adjust  # noqa: E402
from sim_teleop.math.transforms import _mat_to_rpy, pose_to_matrix  # noqa: E402

_PARENT = "base_link"
_ENV_VAR = {"left": "pika_L_code", "right": "pika_R_code"}
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "jaka_dual_table.yaml"


def _get_pos(buffer: tf2_ros.Buffer, child: str) -> np.ndarray:
    tf = buffer.lookup_transform(_PARENT, child, rospy.Time(0))
    t = tf.transform.translation
    return np.array([t.x, t.y, t.z])


def _capture_delta(buffer: tf2_ros.Buffer, child: str, label: str) -> np.ndarray:
    """捕获一个方向的位移：起点静止 → 动作 → 终点静止。"""
    input(f"\n[{label}] 把 pika 放在【起点】并保持静止，然后按回车 ...")
    p0 = _get_pos(buffer, child)
    input(f"[{label}] 现在【做该动作】并保持静止，完成后按回车 ...")
    p1 = _get_pos(buffer, child)
    d = p1 - p0
    print(f"  base_link delta = [{d[0]:+.4f}, {d[1]:+.4f}, {d[2]:+.4f}]  "
          f"(幅值 {np.linalg.norm(d):.4f} m)")
    return d


def _orthonormalize(d_fwd: np.ndarray, d_left: np.ndarray, d_up: np.ndarray) -> np.ndarray:
    """Gram-Schmidt 正交化 [前, 左, 上] 为列的正交矩阵 Q；保证右手系。"""
    q1 = d_fwd / np.linalg.norm(d_fwd)
    v2 = d_left - np.dot(d_left, q1) * q1
    q2 = v2 / np.linalg.norm(v2)
    v3 = d_up - np.dot(d_up, q1) * q1 - np.dot(d_up, q2) * q2
    q3 = v3 / np.linalg.norm(v3)
    Q = np.column_stack([q1, q2, q3])
    if np.linalg.det(Q) < 0:  # 左手系 → 翻转第三轴
        Q[:, 2] = -Q[:, 2]
        print("  (warn: 检测到左手系，已翻转 up 轴；请确认 左/上 方向没做反)")
    return Q


def main() -> None:
    parser = argparse.ArgumentParser(description="R_adjust 标定 + 写回 config")
    parser.add_argument("side", nargs="?", default="left", choices=["left", "right"])
    parser.add_argument("--config", default=str(_DEFAULT_CONFIG),
                        help=f"目标 config 路径（默认 {_DEFAULT_CONFIG}）")
    args = parser.parse_args()

    side = args.side
    child = os.environ.get(_ENV_VAR[side])
    if not child:
        print(f"未设置环境变量 {_ENV_VAR[side]}（tracker 序列号）", file=sys.stderr)
        sys.exit(1)
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"配置文件不存在: {config_path}", file=sys.stderr)
        sys.exit(1)

    rospy.init_node("calibrate_r_adjust", anonymous=True)
    buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(buffer)
    print(f"等待 TF: {_PARENT} -> {child} ...")
    if not buffer.can_transform(
        _PARENT, child, rospy.Time(), timeout=rospy.Duration(5.0)
    ):
        print("TF 不可用：确认 start_pika_sim.sh 已启动且 get_code 完成标定。",
              file=sys.stderr)
        sys.exit(1)
    print("TF 就绪。请按提示做 3 个正交运动（尽量直、尽量沿单轴）。")

    d_fwd = _capture_delta(buffer, child, "向前推（远离身体）")
    d_left = _capture_delta(buffer, child, "向左平移")
    d_up = _capture_delta(buffer, child, "向上抬")

    Q = _orthonormalize(d_fwd, d_left, d_up)
    R_adjust = Q.T  # base_link -> MuJoCo（Q 列为 base_link 中 mujoco 各轴方向）
    rpy = _mat_to_rpy(R_adjust)  # [roll, pitch, yaw]，与 configs 约定一致

    # round-trip 校验：用输出 rpy 重建矩阵，确认一致
    R_rebuild = pose_to_matrix(np.zeros(3), rpy)[:3, :3]

    print("\n==================== 标定结果 ====================")
    print("base_link 前/左/上 (归一化, 正交化后):")
    print(f"  前 = {Q[:, 0]}")
    print(f"  左 = {Q[:, 1]}")
    print(f"  上 = {Q[:, 2]}")
    print(f"\n>>> r_adjust: [{rpy[0]:.4f}, {rpy[1]:.4f}, {rpy[2]:.4f}]  "
          f"# [roll, pitch, yaw] (rad)")
    print(f"    (度: [{np.degrees(rpy[0]):.1f}, "
          f"{np.degrees(rpy[1]):.1f}, {np.degrees(rpy[2]):.1f}])")
    print(f"\nround-trip 重建误差: "
          f"{np.max(np.abs(R_rebuild - R_adjust)):.2e} (应 ~0)")

    print("\n-------------------- 验证 --------------------")
    print(f"R_adjust @ 前  = {R_adjust @ d_fwd}   (期望 +x)")
    print(f"R_adjust @ 左  = {R_adjust @ d_left}  (期望 +y)")
    print(f"R_adjust @ 上  = {R_adjust @ d_up}    (期望 +z)")

    # ── 写回 config（保留注释，备份 .bak）──
    print(f"\n写入 {config_path}（备份 {config_path.name}.bak）...")
    write_r_adjust(config_path, rpy)
    print("完成。现在可运行 run_teleop.sh（会读取新的 r_adjust）。")


if __name__ == "__main__":
    main()
