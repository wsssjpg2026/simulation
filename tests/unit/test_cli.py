"""CLI 入口测试。

验证 pyproject.toml 注册的两个 entry point 行为：
- 可导入（冒烟）
- record/teleoperate 无 scene_path 时 raise ValueError（Issue 009 实现）
- console_scripts 入口（record_entry/teleoperate_entry）从 sys.argv 真实解析
- ``_main`` 命令派发分支（record / teleoperate / 默认 / 未知）
- ``_parse_record_config`` 点分参数解析（Issue 009）
"""

from unittest.mock import patch

import pytest

from sim_teleop.cli import (
    LoggingOptions,
    RecordConfig,
    _main,
    _parse_module_levels,
    _parse_record_config,
    _RecenterTrigger,
    record,
    record_entry,
    teleoperate,
    teleoperate_entry,
)


def test_record_is_callable():
    """record 函数可以被导入且是可调用的。"""
    assert callable(record)


def test_teleoperate_is_callable():
    """teleoperate 函数可以被导入且是可调用的。"""
    assert callable(teleoperate)


class TestRequiresScenePath:
    """record/teleoperate 无 scene_path 时 raise ValueError（Issue 009）。"""

    def test_record_raises_without_scene_path(self):
        with patch("sim_teleop.cli._init_logging"):
            with pytest.raises(ValueError, match="scene_path"):
                record(RecordConfig(scene_path=None))

    def test_teleoperate_raises_without_scene_path(self):
        with patch("sim_teleop.cli._init_logging"):
            with pytest.raises(ValueError, match="scene_path"):
                teleoperate(RecordConfig(scene_path=None))

    def test_record_initializes_logging(self):
        """record 在检查 scene_path 前初始化日志。"""
        with patch("sim_teleop.cli._init_logging") as mock_init:
            with pytest.raises(ValueError):
                record(RecordConfig(scene_path=None))
            mock_init.assert_called_once()


class TestProductionWiring:
    """Issue 008 spec (a).1/(a).2: 经 console_scripts 入口从 sys.argv 真实贯通。

    pyproject [project.scripts] 指向 record_entry/teleoperate_entry（setuptools
    零参调用），故 --dataset/--module-level 必须由 entry 从 sys.argv 解析。
    此前测试经 _main([]) 绕过生产入口 —— 自欺；现经真实 entry + sys.argv 验证。
    """

    def test_record_entry_parses_argv_and_dispatches(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["sim-teleop-record", "--dataset", "my_ds",
             "--module-level", "rospy:WARNING"],
        )
        with patch("sim_teleop.cli.record") as mock_record:
            record_entry()
            mock_record.assert_called_once_with(
                LoggingOptions(dataset_name="my_ds", module_levels={"rospy": "WARNING"})
            )

    def test_teleoperate_entry_parses_argv_and_dispatches(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["sim-teleop-teleoperate", "--dataset", "live",
             "--module-level", "sim:DEBUG"],
        )
        with patch("sim_teleop.cli.teleoperate") as mock_tele:
            teleoperate_entry()
            mock_tele.assert_called_once_with(
                LoggingOptions(dataset_name="live", module_levels={"sim": "DEBUG"})
            )

    def test_record_entry_multiple_module_levels_merge(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["sim-teleop-record", "--module-level", "rospy:WARNING",
             "--module-level", "sim_teleop.sim:DEBUG"],
        )
        with patch("sim_teleop.cli.record") as mock_record:
            record_entry()
            mock_record.assert_called_once_with(
                LoggingOptions(
                    dataset_name=None,
                    module_levels={"rospy": "WARNING", "sim_teleop.sim": "DEBUG"},
                )
            )

    def test_record_entry_no_options_passes_defaults(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["sim-teleop-record"])
        with patch("sim_teleop.cli.record") as mock_record:
            record_entry()
            mock_record.assert_called_once_with(LoggingOptions())


class TestParseModuleLevels:
    """_parse_module_levels 解析 module:LEVEL 重复选项。"""

    def test_none_returns_none(self):
        assert _parse_module_levels(None) is None

    def test_empty_returns_none(self):
        assert _parse_module_levels([]) is None

    def test_parse_pairs_to_dict(self):
        result = _parse_module_levels(["rospy:WARNING", "sim:DEBUG"])
        assert result == {"rospy": "WARNING", "sim": "DEBUG"}

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="module:LEVEL"):
            _parse_module_levels(["bad"])


class TestMainDispatch:
    """``_main`` 命令派发分支（Issue 008 review: 此前无测试覆盖）。"""

    def test_dispatch_record(self):
        with patch("sim_teleop.cli.record") as mock_record:
            _main(["record"])
            mock_record.assert_called_once()

    def test_dispatch_teleoperate(self):
        with patch("sim_teleop.cli.teleoperate") as mock_tele:
            _main(["teleoperate"])
            mock_tele.assert_called_once()

    def test_default_command_is_record(self):
        """无参数时默认派发到 record。"""
        with patch("sim_teleop.cli.record") as mock_record:
            _main([])
            mock_record.assert_called_once()

    def test_unknown_command_exits_with_message(self, capsys):
        with pytest.raises(SystemExit) as exc:
            _main(["bogus"])
        assert exc.value.code == 1
        assert "Unknown command" in capsys.readouterr().out


class TestParseRecordConfig:
    """``_parse_record_config`` 点分参数解析（Issue 009）。"""

    def test_parses_scene_path(self):
        cfg = _parse_record_config(["--robot.scene_path=configs/jaka.yaml"])
        assert cfg.scene_path == "configs/jaka.yaml"

    def test_parses_pose_source_type(self):
        cfg = _parse_record_config(["--teleop.pose_source.type=mock"])
        assert cfg.pose_source_type == "mock"

    def test_default_pose_source_is_config_driven(self):
        cfg = _parse_record_config([])
        assert cfg.pose_source_type is None  # None → build_teleop 从 config 解析

    def test_parses_full_command(self):
        opts = [
            "--robot.scene_path=configs/jaka.yaml",
            "--teleop.pose_source.type=mock",
            "--fps=15",
            "--n-frames=50",
            "--n-episodes=3",
            "--task=pick_place",
        ]
        cfg = _parse_record_config(opts)
        assert cfg.scene_path == "configs/jaka.yaml"
        assert cfg.pose_source_type == "mock"
        assert cfg.fps == 15
        assert cfg.n_frames == 50
        assert cfg.n_episodes == 3
        assert cfg.task == "pick_place"

    def test_ignores_unknown_args(self):
        """点分参数与其他参数共存时，未知参数被忽略。"""
        cfg = _parse_record_config([
            "--robot.scene_path=configs/jaka.yaml",
            "--dataset=my_ds",
            "--some-unknown-flag",
        ])
        assert cfg.scene_path == "configs/jaka.yaml"

    def test_no_videos_flag(self):
        cfg = _parse_record_config(["--no-videos"])
        assert cfg.use_videos is False

    def test_confirm_flag(self):
        cfg = _parse_record_config(["--confirm"])
        assert cfg.confirm is True


# ── re-center watcher ────────────────────────────────────────────


class TestStdinRecenterWatcher:
    """re-center 触发器模式跟踪（不测 start() 的 stdin/ROS I/O）。

    consume() 返回触发的模式："full" / "orient" / None。
    - full:   /sim_teleop/recenter       （重锁 + 朝向 + y 间距对齐）
    - orient: /sim_teleop/recenter_orient（重锁 + 朝向，位置不变）
    """

    def test_no_request_returns_none(self):
        w = _RecenterTrigger()
        assert w.consume() is None

    def test_request_full_then_consume(self):
        w = _RecenterTrigger()
        w.request("full")
        assert w.consume() == "full"
        assert w.consume() is None  # 已清，不重复触发

    def test_request_orient_then_consume(self):
        w = _RecenterTrigger()
        w.request("orient")
        assert w.consume() == "orient"
        assert w.consume() is None

    def test_request_defaults_to_full(self):
        """request() 无参默认 full（向后兼容：ROS 回调等显式 full）。"""
        w = _RecenterTrigger()
        w.request()
        assert w.consume() == "full"

    def test_multiple_requests_last_mode_wins(self):
        """连续不同模式触发，最后一次为准，合并为一次 consume。"""
        w = _RecenterTrigger()
        w.request("full")
        w.request("orient")
        assert w.consume() == "orient"
        assert w.consume() is None

    def test_eof_line_does_not_fire(self):
        """EOF（readline 返回 ''，如默认 conda run 不转发 stdin）不得触发。"""
        w = _RecenterTrigger()
        assert w._on_line("") is False  # EOF → 不触发，返回 False（停止监听）
        assert w.consume() is None

    def test_newline_line_fires_stdin_mode(self):
        """真实回车（含纯 '\\n'）触发 stdin_mode（默认 orient）。"""
        w = _RecenterTrigger()
        assert w._on_line("\n") is True
        assert w.consume() == "orient"

    def test_stdin_mode_configurable(self):
        """stdin_mode 可配置（如需把回车映射到 full）。"""
        w = _RecenterTrigger(stdin_mode="full")
        assert w._on_line("\n") is True
        assert w.consume() == "full"

    def test_ros_full_callback_via_request(self):
        """full topic 回调等价于 request('full')。"""
        w = _RecenterTrigger()
        w.request("full")
        assert w.consume() == "full"
