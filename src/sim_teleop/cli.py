"""CLI 入口点。

两个命令对应 pyproject.toml 中的 entry points:
- sim-teleop-record: 数据采集录制
- sim-teleop-teleoperate: 纯遥操（不录制）

当前为骨架，后续 issue 填充实际逻辑。
"""

from __future__ import annotations


def record():
    """启动数据采集录制。后续 issue 实现。"""
    raise NotImplementedError("sim-teleop-record 将在后续 issue 中实现")


def teleoperate():
    """启动纯遥操（不录制）。后续 issue 实现。"""
    raise NotImplementedError("sim-teleop-teleoperate 将在后续 issue 中实现")
