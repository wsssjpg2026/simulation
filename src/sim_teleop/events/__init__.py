"""EventTrigger 抽象层 — Episode 控制。

可插拔的 episode 控制触发器。通过实现 EventTrigger 接口可接入
新的触发方式（键盘、手势、语音等）。
"""

from sim_teleop.events.base import EventTrigger
from sim_teleop.events.keyboard_trigger import KeyboardEventTrigger
from sim_teleop.events.mock_trigger import MockEventTrigger

__all__ = ["EventTrigger", "KeyboardEventTrigger", "MockEventTrigger"]
