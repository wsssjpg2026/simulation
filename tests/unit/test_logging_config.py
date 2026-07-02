"""结构化日志配置单元测试（Issue 008）。"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from sim_teleop.logging_config import setup_logging, teardown_logging


def log_path_content(tmp_path: Path) -> str:
    """Read the first .log file in tmp_path and return its content."""
    log_files = list(tmp_path.glob("*.log"))
    assert log_files, "No log file found"
    for h in logging.getLogger().handlers:
        h.flush()
    return log_files[0].read_text()


@pytest.fixture
def clean_logging():
    """每个测试前后清理 root logger，避免 handler 堆积。"""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    root.handlers.clear()
    yield root
    root.handlers.clear()
    root.handlers.extend(saved_handlers)
    root.setLevel(saved_level)


class TestSetupLogging:
    def test_returns_log_file_path(self, tmp_path, clean_logging):
        log_path = setup_logging(log_dir=tmp_path)
        assert log_path is not None
        assert log_path.parent == tmp_path
        assert log_path.suffix == ".log"

    def test_creates_log_dir_if_not_exists(self, tmp_path, clean_logging):
        log_dir = tmp_path / "data" / "test_dataset" / "logs"
        log_path = setup_logging(log_dir=log_dir)
        assert log_path is not None
        assert log_dir.exists()

    def test_log_file_has_timestamp(self, tmp_path, clean_logging):
        log_path = setup_logging(log_dir=tmp_path)
        assert re.match(r"\d{8}_\d{6}\.log", log_path.name), (
            f"文件名 {log_path.name} 不符合 YYYYMMDD_HHMMSS.log 格式"
        )

    def test_console_and_file_handlers_added(self, tmp_path, clean_logging):
        setup_logging(log_dir=tmp_path)
        root = logging.getLogger()
        handler_types = {type(h) for h in root.handlers}
        assert logging.FileHandler in handler_types or any(
            issubclass(t, logging.FileHandler) for t in handler_types
        )
        assert logging.StreamHandler in handler_types or any(
            issubclass(t, logging.StreamHandler) for t in handler_types
        )

    def test_root_level_set_to_debug(self, tmp_path, clean_logging):
        setup_logging(log_dir=tmp_path, root_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

    def test_invalid_console_level_raises(self, tmp_path, clean_logging):
        with pytest.raises(ValueError, match="Invalid log level"):
            setup_logging(log_dir=tmp_path, console_level="VERBOSE")

    def test_invalid_file_level_raises(self, tmp_path, clean_logging):
        with pytest.raises(ValueError, match="Invalid log level"):
            setup_logging(log_dir=tmp_path, file_level="TRACE")

    def test_invalid_module_level_raises(self, tmp_path, clean_logging):
        with pytest.raises(ValueError, match="Invalid log level"):
            setup_logging(
                log_dir=tmp_path,
                module_levels={"some.module": "Bogus"},
            )


class TestLogOutput:
    def test_message_written_to_file(self, tmp_path, clean_logging):
        log_path = setup_logging(log_dir=tmp_path)
        test_logger = logging.getLogger("test_module")
        test_logger.info("test message 12345")
        # flush file handler
        for h in logging.getLogger().handlers:
            h.flush()
        content = log_path.read_text()
        assert "test message 12345" in content

    def test_message_has_level(self, tmp_path, clean_logging):
        log_path = setup_logging(log_dir=tmp_path)
        logging.getLogger("test_module").warning("warn msg")
        for h in logging.getLogger().handlers:
            h.flush()
        content = log_path.read_text()
        assert "WARNING" in content

    def test_message_has_module_name(self, tmp_path, clean_logging):
        log_path = setup_logging(log_dir=tmp_path)
        logging.getLogger("my_special_module").info("hello")
        for h in logging.getLogger().handlers:
            h.flush()
        content = log_path.read_text()
        assert "my_special_module" in content

    def test_debug_filtered_on_console(self, tmp_path, clean_logging):
        """console_level=INFO 时，DEBUG 消息不应出现在终端 handler。"""
        setup_logging(log_dir=tmp_path, console_level="INFO")
        root = logging.getLogger()
        console_handlers = [
            h for h in root.handlers
            if isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
        ]
        assert all(h.level == logging.INFO for h in console_handlers)

    def test_file_captures_debug(self, tmp_path, clean_logging):
        """file_level=DEBUG 时，DEBUG 消息应出现在文件中。"""
        log_path = setup_logging(log_dir=tmp_path, file_level="DEBUG")
        logging.getLogger("test_debug_mod").debug("debug detail xyz")
        for h in logging.getLogger().handlers:
            if isinstance(h, logging.FileHandler):
                h.flush()
        content = log_path.read_text()
        assert "debug detail xyz" in content


class TestTeardown:
    def test_teardown_removes_handlers(self, tmp_path, clean_logging):
        setup_logging(log_dir=tmp_path)
        assert len(logging.getLogger().handlers) > 0
        teardown_logging()
        assert len(logging.getLogger().handlers) == 0


class TestModuleLevelFilter:
    def test_module_level_overrides_root(self, tmp_path, clean_logging):
        """module_levels 设置的模块级别应覆盖 root 级别。"""
        setup_logging(
            log_dir=tmp_path,
            root_level="DEBUG",
            module_levels={"noisy.module": "WARNING"},
        )
        assert logging.getLogger("noisy.module").level == logging.WARNING

    def test_module_level_allows_warning_through(self, tmp_path, clean_logging):
        """被设为 WARNING 的模块，其 INFO 消息不应写入文件。"""
        setup_logging(
            log_dir=tmp_path,
            root_level="DEBUG",
            module_levels={"chatty.lib": "WARNING"},
        )
        chatty = logging.getLogger("chatty.lib")
        chatty.info("chatty info that should be suppressed")
        chatty.warning("chatty warning that should appear")
        for h in logging.getLogger().handlers:
            h.flush()
        content = log_path_content(tmp_path)
        assert "should appear" in content
        assert "should be suppressed" not in content

    def test_other_modules_unaffected(self, tmp_path, clean_logging):
        """一个模块的级别不应影响其他模块。"""
        setup_logging(
            log_dir=tmp_path,
            root_level="DEBUG",
            module_levels={"noisy.module": "WARNING"},
        )
        assert logging.getLogger("noisy.module").level == logging.WARNING
        assert logging.getLogger("other.module").level == logging.NOTSET

    def test_teardown_resets_module_levels(self, tmp_path, clean_logging):
        """teardown 后 per-module 级别应重置。"""
        setup_logging(
            log_dir=tmp_path,
            module_levels={"temp.module": "ERROR"},
        )
        assert logging.getLogger("temp.module").level == logging.ERROR
        teardown_logging()
        assert logging.getLogger("temp.module").level == logging.NOTSET
