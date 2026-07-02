"""CLI 入口点。

两个命令对应 pyproject.toml 中的 entry points:
- sim-teleop-record: 数据采集录制
- sim-teleop-teleoperate: 纯遥操（不录制）

当前为骨架，后续 issue 填充实际逻辑。
"""

from __future__ import annotations

import sys
from pathlib import Path

from sim_teleop.logging_config import setup_logging


def _init_logging(dataset_name: str | None = None, log_dir: str | Path | None = None) -> None:
    """初始化结构化日志（文件 + 终端双输出）。

    默认日志目录为 data/<dataset>/logs/，按 Issue 008 spec 要求。
    """
    if log_dir is None:
        name = dataset_name or "default"
        log_dir = Path("data") / name / "logs"
    setup_logging(log_dir=log_dir)


def record():
    """启动数据采集录制。后续 issue 实现。"""
    _init_logging()
    raise NotImplementedError("sim-teleop-record 将在后续 issue 中实现")


def teleoperate():
    """启动纯遥操（不录制）。后续 issue 实现。"""
    _init_logging()
    raise NotImplementedError("sim-teleop-teleoperate 将在后续 issue 中实现")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "record"
    if cmd == "record":
        record()
    elif cmd == "teleoperate":
        teleoperate()
    else:
        print(f"Unknown command: {cmd}. Use 'record' or 'teleoperate'.")
        sys.exit(1)
