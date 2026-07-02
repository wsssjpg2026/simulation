"""record_loop 辅助函数 + cli._init_logging 测试（Issue 008 review 修复）。"""

from __future__ import annotations

import logging
import time
from unittest.mock import MagicMock, patch

import pytest

from sim_teleop.cli import LoggingOptions, _init_logging
from sim_teleop.logging_config import teardown_logging
from sim_teleop.pose.base import HealthStatus
from sim_teleop.record.record_loop import _check_pose_health, _log_fps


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
    def test_calls_check_health_and_logs_status(self):
        """_check_pose_health 调用 teleop.check_health()（PikaSenseTeleoperator 必含）。"""
        teleop = MagicMock()
        teleop.check_health = MagicMock(return_value=HealthStatus())

        _check_pose_health(teleop)

        teleop.check_health.assert_called_once()


# ── cli._init_logging 测试 ──────────────────────────────────


class TestInitLogging:
    def test_creates_log_file_in_dataset_dir(self, tmp_path, clean_logging):
        """_init_logging 应在 data/<dataset>/logs/ 下创建日志文件。"""
        _init_logging(LoggingOptions(dataset_name="test_run"), log_dir=tmp_path)
        log_files = list(tmp_path.glob("*.log"))
        assert len(log_files) == 1

    def test_default_dataset_name(self, tmp_path, clean_logging):
        """不传 dataset_name 时使用 'default'。"""
        _init_logging(LoggingOptions(), log_dir=tmp_path / "default" / "logs")
        assert (tmp_path / "default" / "logs").exists()

    def test_setup_logging_called_with_log_dir(self, tmp_path, clean_logging):
        """_init_logging 应调用 setup_logging 并传入 log_dir（module_levels 透传 None）。"""
        with patch("sim_teleop.cli.setup_logging") as mock_setup:
            _init_logging(LoggingOptions(dataset_name="my_ds"), log_dir=tmp_path)
            mock_setup.assert_called_once_with(log_dir=tmp_path, module_levels=None)

    def test_handlers_added_after_init(self, tmp_path, clean_logging):
        """_init_logging 后应有 FileHandler（说明日志文件输出已启用）。"""
        _init_logging(LoggingOptions(), log_dir=tmp_path)
        file_handlers = [
            h for h in logging.getLogger().handlers
            if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) > 0, "No FileHandler added"
        teardown_logging()


class TestInitLoggingDefaults:
    """Issue 008 review 修复：覆盖 _init_logging 默认分支（log_dir=None）。"""

    def test_default_branch_creates_default_dataset_logs(
        self, tmp_path, monkeypatch, clean_logging
    ):
        """_init_logging(LoggingOptions(), log_dir=None) → data/default/logs。"""
        monkeypatch.chdir(tmp_path)
        _init_logging(LoggingOptions())
        assert (tmp_path / "data" / "default" / "logs").exists()
        teardown_logging()

    def test_default_dataset_name_from_arg(self, tmp_path, monkeypatch, clean_logging):
        """_init_logging(LoggingOptions(dataset_name='run42')) → data/run42/logs。"""
        monkeypatch.chdir(tmp_path)
        _init_logging(LoggingOptions(dataset_name="run42"))
        assert (tmp_path / "data" / "run42" / "logs").exists()
        teardown_logging()


class TestModuleLevelsPassthrough:
    """Issue 008 spec 第 17 行「按模块过滤」生产路径接线（E1）。"""

    def test_module_levels_passed_to_setup_logging(self, tmp_path, clean_logging):
        """_init_logging 应将 opts.module_levels 透传给 setup_logging。"""
        levels = {"sim_teleop.sim": "WARNING", "rospy": "WARNING"}
        with patch("sim_teleop.cli.setup_logging") as mock_setup:
            _init_logging(LoggingOptions(module_levels=levels), log_dir=tmp_path)
            mock_setup.assert_called_once_with(log_dir=tmp_path, module_levels=levels)

    def test_module_levels_actually_filters_logger_level(
        self, tmp_path, clean_logging
    ):
        """module_levels 应实际设置目标 logger 级别（端到端验证）。"""
        import logging as _logging

        noisy = _logging.getLogger("sim_teleop.sim")
        _init_logging(
            LoggingOptions(module_levels={"sim_teleop.sim": "WARNING"}), log_dir=tmp_path
        )
        assert noisy.level == _logging.WARNING
        teardown_logging()


# ── _log_fps 测试（Issue 008 review: fps 日志重复提取） ─────────


class TestLogFps:
    """_log_fps 统一 fixed/event 两循环的 fps 日志（消除重复）。"""

    def test_log_fps_with_total_shows_progress(self, caplog):
        loop_start = time.perf_counter()
        with caplog.at_level("INFO"):
            _log_fps(0, 30, loop_start, total_frames=100)

        rec = [r for r in caplog.records if "frame" in r.message]
        assert len(rec) == 1
        assert "30/100" in rec[0].message
        assert "Hz" in rec[0].message
        assert "Episode 1" in rec[0].message  # episode_idx + 1

    def test_log_fps_without_total_no_progress(self, caplog):
        loop_start = time.perf_counter()
        with caplog.at_level("INFO"):
            _log_fps(2, 60, loop_start)

        rec = [r for r in caplog.records if "frame" in r.message]
        assert len(rec) == 1
        assert "Episode 3" in rec[0].message
        assert "60" in rec[0].message
        assert "/" not in rec[0].message  # 无总数，不显示进度
