"""record_loop 辅助函数 + cli._init_logging 测试（Issue 008 review 修复）。"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from sim_teleop.cli import _init_logging
from sim_teleop.logging_config import teardown_logging
from sim_teleop.record.record_loop import _check_pose_health


@pytest.fixture
def clean_logging():
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    root.handlers.clear()
    yield root
    root.handlers.clear()
    root.handlers.extend(saved_handlers)
    root.setLevel(saved_level)


# ── _check_pose_health 测试 ──────────────────────────────────


class TestCheckPoseHealth:
    def test_calls_check_health_when_available(self):
        """teleop 有 check_health 方法时应调用。"""
        mock_source = MagicMock()
        mock_source.check_health = MagicMock(return_value={})
        teleop = MagicMock()
        teleop._pose_source = mock_source

        _check_pose_health(teleop)

        mock_source.check_health.assert_called_once()

    def test_no_error_when_pose_source_missing(self):
        """teleop 无 _pose_source 属性时不报错。"""
        teleop = MagicMock(spec=[])  # 无任何属性

        _check_pose_health(teleop)  # should not raise

    def test_no_error_when_check_health_missing(self):
        """pose_source 无 check_health 方法时不报错。"""
        mock_source = MagicMock(spec=["get_latest_pose"])
        teleop = MagicMock()
        teleop._pose_source = mock_source

        _check_pose_health(teleop)  # should not raise

    def test_no_error_when_pose_source_is_none(self):
        """pose_source 为 None 时不报错。"""
        teleop = MagicMock()
        teleop._pose_source = None

        _check_pose_health(teleop)  # should not raise


# ── cli._init_logging 测试 ──────────────────────────────────


class TestInitLogging:
    def test_creates_log_file_in_dataset_dir(self, tmp_path, clean_logging):
        """_init_logging 应在 data/<dataset>/logs/ 下创建日志文件。"""
        _init_logging(dataset_name="test_run", log_dir=tmp_path)
        log_files = list(tmp_path.glob("*.log"))
        assert len(log_files) == 1

    def test_default_dataset_name(self, tmp_path, clean_logging):
        """不传 dataset_name 时使用 'default'。"""
        _init_logging(log_dir=tmp_path / "default" / "logs")
        assert (tmp_path / "default" / "logs").exists()

    def test_setup_logging_called_with_log_dir(self, tmp_path, clean_logging):
        """_init_logging 应调用 setup_logging 并传入 log_dir。"""
        with patch("sim_teleop.cli.setup_logging") as mock_setup:
            _init_logging(dataset_name="my_ds", log_dir=tmp_path)
            mock_setup.assert_called_once_with(log_dir=tmp_path)

    def test_handlers_added_after_init(self, tmp_path, clean_logging):
        """_init_logging 后应有 FileHandler（说明日志文件输出已启用）。"""
        _init_logging(log_dir=tmp_path)
        file_handlers = [
            h for h in logging.getLogger().handlers
            if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) > 0, "No FileHandler added"
        teardown_logging()
