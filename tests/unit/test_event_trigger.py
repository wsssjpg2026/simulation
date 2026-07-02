"""EventTrigger 抽象层单元测试。

测试范围（缝隙 3 — 纯单元测试，无 MuJoCo）：
- EventTrigger ABC 契约（不可实例化、抽象方法）
- start_delay_s 倒计时逻辑
- Post-episode 确认逻辑（mock stdin）
- MockEventTrigger 行为
- KeyboardEventTrigger 基本行为（headless 安全）
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from sim_teleop.events.base import EventTrigger
from sim_teleop.events.keyboard_trigger import KeyboardEventTrigger
from sim_teleop.events.mock_trigger import MockEventTrigger

# ── EventTrigger ABC 契约 ──────────────────────────────────────────


class TestEventTriggerABC:
    """EventTrigger 是抽象基类，不能直接实例化。"""

    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError):
            EventTrigger()

    def test_poll_is_abstract(self):
        assert hasattr(EventTrigger.poll, "__isabstractmethod__")

    def test_connect_is_abstract(self):
        assert hasattr(EventTrigger.connect, "__isabstractmethod__")

    def test_disconnect_is_abstract(self):
        assert hasattr(EventTrigger.disconnect, "__isabstractmethod__")

    def test_default_delay_config(self):
        """默认参数：无延迟、不确认。"""
        trigger = MockEventTrigger([])
        assert trigger.start_delay_s == 0.0
        assert trigger.end_delay_s == 0.0
        assert trigger.confirm is False

    def test_custom_delay_config(self):
        trigger = MockEventTrigger([], start_delay_s=3.0, end_delay_s=2.0, confirm=True)
        assert trigger.start_delay_s == 3.0
        assert trigger.end_delay_s == 2.0
        assert trigger.confirm is True


# ── start_delay_s 倒计时 ────────────────────────────────────────────


class TestStartCountdown:
    """start_delay_s 倒计时逻辑。"""

    def test_zero_delay_produces_no_output(self, capsys):
        """start_delay_s=0 时不产生任何输出。"""
        trigger = MockEventTrigger([], start_delay_s=0.0)
        trigger.run_start_countdown()
        captured = capsys.readouterr()
        assert captured.out == ""

    @patch("sim_teleop.events.base.time.sleep")
    def test_countdown_displays_numbers(self, mock_sleep, capsys):
        """start_delay_s=3 时终端显示 3...2...1... 倒计时。"""
        trigger = MockEventTrigger([], start_delay_s=3.0)
        trigger.run_start_countdown()
        captured = capsys.readouterr()
        assert "3" in captured.out
        assert "2" in captured.out
        assert "1" in captured.out

    @patch("sim_teleop.events.base.time.sleep")
    def test_countdown_calls_sleep_correctly(self, mock_sleep):
        """倒计时每秒调用一次 time.sleep(1.0)。"""
        trigger = MockEventTrigger([], start_delay_s=3.0)
        trigger.run_start_countdown()
        assert mock_sleep.call_count == 3
        for call in mock_sleep.call_args_list:
            assert call[0][0] == pytest.approx(1.0)

    @patch("sim_teleop.events.base.time.sleep")
    def test_fractional_delay_sleeps_remainder(self, mock_sleep):
        """start_delay_s=2.7 时倒计时 2 秒 + 额外 0.7 秒。"""
        trigger = MockEventTrigger([], start_delay_s=2.7)
        trigger.run_start_countdown()
        sleep_args = [c[0][0] for c in mock_sleep.call_args_list]
        assert sleep_args == [pytest.approx(1.0), pytest.approx(1.0), pytest.approx(0.7)]


# ── end_delay_s 缓冲 ──────────────────────────────────────────────


class TestEndBuffer:
    """end_delay_s 缓冲逻辑（base.py 方法）。"""

    def test_is_done_returns_false_before_start(self):
        """未调用 start_end_buffer() 时 is_end_buffer_done() 返回 False。"""
        trigger = MockEventTrigger([], end_delay_s=1.0)
        assert trigger.is_end_buffer_done() is False

    def test_is_done_true_immediately_when_zero_delay(self):
        """end_delay_s=0 时 start_end_buffer() 后 is_end_buffer_done() 立即 True。"""
        trigger = MockEventTrigger([], end_delay_s=0.0)
        trigger.start_end_buffer()
        assert trigger.is_end_buffer_done() is True

    @patch("sim_teleop.events.base.time.perf_counter")
    def test_is_done_false_during_buffer(self, mock_perf):
        """缓冲期间 is_end_buffer_done() 返回 False。"""
        trigger = MockEventTrigger([], end_delay_s=2.0)
        mock_perf.return_value = 100.0
        trigger.start_end_buffer()

        mock_perf.return_value = 101.0  # 1s 后，未到 2s
        assert trigger.is_end_buffer_done() is False

    @patch("sim_teleop.events.base.time.perf_counter")
    def test_is_done_true_after_delay(self, mock_perf):
        """缓冲超时后 is_end_buffer_done() 返回 True。"""
        trigger = MockEventTrigger([], end_delay_s=2.0)
        mock_perf.return_value = 100.0
        trigger.start_end_buffer()

        mock_perf.return_value = 102.5  # 2.5s 后，超过 2s
        assert trigger.is_end_buffer_done() is True

    def test_reset_clears_buffer(self):
        """reset_end_buffer() 清除缓冲状态。"""
        trigger = MockEventTrigger([], end_delay_s=0.0)
        trigger.start_end_buffer()
        assert trigger.is_end_buffer_done() is True

        trigger.reset_end_buffer()
        assert trigger.is_end_buffer_done() is False


# ── Post-episode 确认 ──────────────────────────────────────────────


class TestConfirm:
    """Post-episode 确认逻辑。"""

    def test_confirm_false_auto_keeps(self):
        """confirm=False 时自动保留，不提示。"""
        trigger = MockEventTrigger([], confirm=False)
        result = trigger.ask_confirm()
        assert result is True

    def test_confirm_false_no_prompt(self):
        """confirm=False 时不读取 stdin。"""
        trigger = MockEventTrigger([], confirm=False)
        with patch("builtins.input", side_effect=AssertionError("should not call input")):
            result = trigger.ask_confirm()
        assert result is True

    def test_confirm_yes(self):
        """confirm=True, 输入 'y' → 保留。"""
        trigger = MockEventTrigger([], confirm=True)
        with patch("builtins.input", return_value="y"):
            result = trigger.ask_confirm()
        assert result is True

    def test_confirm_no(self):
        """confirm=True, 输入 'n' → 丢弃。"""
        trigger = MockEventTrigger([], confirm=True)
        with patch("builtins.input", return_value="n"):
            result = trigger.ask_confirm()
        assert result is False

    def test_confirm_empty_defaults_yes(self):
        """confirm=True, 直接回车 → 保留（默认 Y）。"""
        trigger = MockEventTrigger([], confirm=True)
        with patch("builtins.input", return_value=""):
            result = trigger.ask_confirm()
        assert result is True

    def test_confirm_yes_uppercase(self):
        """大小写不敏感。"""
        trigger = MockEventTrigger([], confirm=True)
        with patch("builtins.input", return_value="Y"):
            result = trigger.ask_confirm()
        assert result is True

    def test_confirm_eof_returns_true(self):
        """EOFError（非交互环境）时默认保留。"""
        trigger = MockEventTrigger([], confirm=True)
        with patch("builtins.input", side_effect=EOFError):
            result = trigger.ask_confirm()
        assert result is True


# ── MockEventTrigger 行为 ──────────────────────────────────────────


class TestMockEventTrigger:
    """MockEventTrigger 回放预录事件序列。"""

    def test_is_event_trigger(self):
        assert issubclass(MockEventTrigger, EventTrigger)

    def test_returns_scripted_events_in_order(self):
        """poll() 按顺序返回预录事件。"""
        trigger = MockEventTrigger(["start", "end", "stop"])
        trigger.connect()
        assert trigger.poll() == "start"
        assert trigger.poll() == "end"
        assert trigger.poll() == "stop"

    def test_returns_none_after_exhausted(self):
        """事件序列耗尽后 poll() 返回 None。"""
        trigger = MockEventTrigger(["start"])
        trigger.connect()
        trigger.poll()
        assert trigger.poll() is None
        assert trigger.poll() is None

    def test_empty_sequence_returns_none(self):
        """空序列立即返回 None。"""
        trigger = MockEventTrigger([])
        trigger.connect()
        assert trigger.poll() is None

    def test_connect_resets_index(self):
        """connect 重置回放索引到开头。"""
        trigger = MockEventTrigger(["start", "end"])
        trigger.connect()
        trigger.poll()
        trigger.poll()
        assert trigger.poll() is None

        trigger.connect()
        assert trigger.poll() == "start"

    def test_disconnect_resets_index(self):
        trigger = MockEventTrigger(["start", "end"])
        trigger.connect()
        trigger.poll()

        trigger.disconnect()
        trigger.connect()
        assert trigger.poll() == "start"


# ── KeyboardEventTrigger 基本行为 ──────────────────────────────────


class TestKeyboardEventTrigger:
    """KeyboardEventTrigger 基本行为。

    用 mock init_keyboard_listener 替代真实 pynput 监听器，
    验证 events dict → poll() 的映射逻辑。
    """

    @staticmethod
    def _mock_listener(events_dict):
        """返回假的 (listener, events) 对，模拟 init_keyboard_listener。"""

        class FakeListener:
            def stop(self):
                pass

        return FakeListener(), events_dict

    def test_is_event_trigger(self):
        assert issubclass(KeyboardEventTrigger, EventTrigger)

    @patch("sim_teleop.events.keyboard_trigger.init_keyboard_listener")
    def test_poll_returns_none_initially(self, mock_init):
        """刚 connect 后无按键时 poll() 返回 None。"""
        mock_init.return_value = self._mock_listener(
            {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
        )
        trigger = KeyboardEventTrigger()
        trigger.connect()
        try:
            assert trigger.poll() is None
        finally:
            trigger.disconnect()

    @patch("sim_teleop.events.keyboard_trigger.init_keyboard_listener")
    def test_exit_early_maps_to_end(self, mock_init):
        """LeRobot exit_early → 'end'。"""
        events = {"exit_early": True, "rerecord_episode": False, "stop_recording": False}
        mock_init.return_value = self._mock_listener(events)
        trigger = KeyboardEventTrigger()
        trigger.connect()
        assert trigger.poll() == "end"
        # flag 被消费后再次 poll 返回 None
        assert trigger.poll() is None
        trigger.disconnect()

    @patch("sim_teleop.events.keyboard_trigger.init_keyboard_listener")
    def test_rerecord_maps_to_start(self, mock_init):
        """LeRobot rerecord_episode → 'start'。"""
        events = {"exit_early": True, "rerecord_episode": True, "stop_recording": False}
        mock_init.return_value = self._mock_listener(events)
        trigger = KeyboardEventTrigger()
        trigger.connect()
        assert trigger.poll() == "start"
        trigger.disconnect()

    @patch("sim_teleop.events.keyboard_trigger.init_keyboard_listener")
    def test_stop_maps_to_stop(self, mock_init):
        """LeRobot stop_recording → 'stop'（优先级最高）。"""
        events = {"exit_early": True, "rerecord_episode": True, "stop_recording": True}
        mock_init.return_value = self._mock_listener(events)
        trigger = KeyboardEventTrigger()
        trigger.connect()
        assert trigger.poll() == "stop"
        trigger.disconnect()

    @patch("sim_teleop.events.keyboard_trigger.init_keyboard_listener")
    def test_headless_fallback(self, mock_init):
        """listener=None（headless）时优雅降级。"""
        mock_init.return_value = (
            None,
            {"exit_early": False, "rerecord_episode": False, "stop_recording": False},
        )
        trigger = KeyboardEventTrigger()
        trigger.connect()
        assert trigger.poll() is None
        trigger.disconnect()
