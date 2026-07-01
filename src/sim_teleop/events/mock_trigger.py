"""MockEventTrigger — 测试用 EventTrigger 实现。

回放预录事件序列。poll() 按顺序返回事件，耗尽后返回 None。
"""

from __future__ import annotations

from sim_teleop.events.base import EventTrigger


class MockEventTrigger(EventTrigger):
    """回放预录事件序列的 EventTrigger。

    Args:
        events: 预录事件列表，如 ["start", "end", "stop"]
        start_delay_s: 传给基类的开始延迟
        end_delay_s: 传给基类的结束延迟
        confirm: 传给基类的确认标志
    """

    def __init__(
        self,
        events: list[str | None],
        start_delay_s: float = 0.0,
        end_delay_s: float = 0.0,
        confirm: bool = False,
    ):
        super().__init__(start_delay_s, end_delay_s, confirm)
        self._events = list(events)
        self._idx = 0

    def connect(self) -> None:
        self._idx = 0

    def disconnect(self) -> None:
        self._idx = 0

    def poll(self) -> str | None:
        if self._idx >= len(self._events):
            return None
        event = self._events[self._idx]
        self._idx += 1
        return event
