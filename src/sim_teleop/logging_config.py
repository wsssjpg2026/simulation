"""结构化日志配置（Issue 008）。

文件 + 终端双输出，按模块和级别过滤。
日志文件路径：``data/<dataset>/logs/<timestamp>.log``

使用方式::

    from sim_teleop.logging_config import setup_logging

    log_path = setup_logging(log_dir="data/my_dataset/logs")
    # ... 运行采集 ...
    teardown_logging()
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

LOG_FORMAT = "%(asctime)s [%(levelname)-7s] [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _parse_level(level_name: str) -> int:
    """将级别名称转为 logging 常量，无效时 raise ValueError。"""
    level = getattr(logging, level_name.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid log level: '{level_name}'")
    return level


def setup_logging(
    log_dir: str | Path | None = None,
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    root_level: str = "DEBUG",
    module_levels: dict[str, str] | None = None,
) -> Path | None:
    """配置结构化日志（文件 + 终端双输出，按模块和级别过滤）。

    Args:
        log_dir: 日志文件目录。None 时不创建文件 handler。
            通常为 ``data/<dataset>/logs/``。
        console_level: 终端输出级别（DEBUG/INFO/WARNING/ERROR）
        file_level: 文件输出级别（建议 DEBUG，保留完整记录）
        root_level: root logger 级别（需 <= min(console, file) 以放行所有消息）
        module_levels: 按模块名设置级别，覆盖全局设置。
            例如 ``{"sim_teleop.sim": "WARNING", "rospy": "WARNING"}``
            可在调试 IK 时降低 sim 线程噪声，或抑制第三方库日志。

    Returns:
        日志文件路径，或 None（未配置文件输出时）

    Raises:
        ValueError: 任何级别名称无效时
    """
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(_parse_level(root_level))

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 终端 handler
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(_parse_level(console_level))
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # 文件 handler
    log_path: Path | None = None
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"{timestamp}.log"

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(_parse_level(file_level))
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

        logging.getLogger(__name__).info(
            "Logging initialized: file=%s (level=%s), console level=%s",
            log_path,
            file_level,
            console_level,
        )
    else:
        logging.getLogger(__name__).info(
            "Logging initialized: console only (level=%s)", console_level
        )

    # 按模块设置级别（覆盖全局 handler 级别）
    if module_levels:
        for module_name, level_name in module_levels.items():
            mod_logger = logging.getLogger(module_name)
            mod_logger.setLevel(_parse_level(level_name))

    return log_path


def teardown_logging() -> None:
    """清理 root logger 的所有 handler，重置 per-module 级别。

    用于程序退出或测试清理。
    """
    root = logging.getLogger()
    for handler in root.handlers:
        handler.close()
    root.handlers.clear()

    # 重置被 setup_logging(module_levels=...) 显式设置过级别的子 logger，
    # 使其 level 回到 NOTSET（重新继承 root），避免跨测试/跨运行的状态泄漏。
    # 此处遍历 root.manager.loggerDict——这是 logging 模块的内部注册表，
    # 持有所有曾被 getLogger() 获取过的子 logger（含 Placeholder 占位项，
    # 故用 isinstance 过滤出真正的 Logger）。属对 logging 内部结构的合理依赖，
    # 标准库未提供「重置全部子 logger 级别」的公开 API。
    manager = root.manager
    for name, logger_obj in manager.loggerDict.items():
        if isinstance(logger_obj, logging.Logger):
            logger_obj.level = logging.NOTSET
