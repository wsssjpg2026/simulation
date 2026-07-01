"""KeyboardEventTrigger — 键盘事件触发器。

包装 LeRobot 原生键盘监听（``lerobot.utils.control_utils.init_keyboard_listener``），
将其 ``events`` dict 映射到 ``poll()`` 接口：

- 右箭头 (exit_early) → ``'end'``（结束当前 episode）
- 左箭头 (rerecord_episode) → ``'start'``（丢弃并重录）
- ESC (stop_recording) → ``'stop'``（停止全部录制）

复用 LeRobot 的 pynput 监听器、headless 检测和 Wayland/macOS 后备逻辑。
"""

from __future__ import annotations

import logging

from lerobot.utils.control_utils import init_keyboard_listener

from sim_teleop.events.base import EventTrigger

logger = logging.getLogger(__name__)


class KeyboardEventTrigger(EventTrigger):
    """键盘驱动的 episode 触发器。

    包装 LeRobot 的 ``init_keyboard_listener()``，复用其 pynput 监听
    和 headless 降级。``poll()`` 将 LeRobot 的 events dict 转换为
    离散事件信号。

    Args:
        start_delay_s: 传给基类的开始延迟（倒计时秒数）
        end_delay_s: 传给基类的结束延迟（缓冲秒数）
        confirm: 传给基类的确认标志
    """

    def __init__(
        self,
        start_delay_s: float = 0.0,
        end_delay_s: float = 0.0,
        confirm: bool = False,
    ):
        super().__init__(start_delay_s, end_delay_s, confirm)
        self._listener = None
        self._events: dict | None = None
        self._headless = False

    def connect(self) -> None:
        self._listener, self._events = init_keyboard_listener()
        if self._listener is None:
            self._headless = True
            logger.warning(
                "Headless environment — KeyboardEventTrigger will not produce events."
            )
        else:
            logger.info("KeyboardEventTrigger connected (LeRobot listener)")

    def disconnect(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._events = None
        logger.info("KeyboardEventTrigger disconnected")

    def poll(self) -> str | None:
        if self._headless or self._events is None:
            return None

        # 优先级: stop > rerecord(→start) > exit_early(→end)
        if self._events.get("stop_recording"):
            self._events["stop_recording"] = False
            self._events["exit_early"] = False
            self._events["rerecord_episode"] = False
            logger.debug("Keyboard event → stop")
            return "stop"

        if self._events.get("rerecord_episode"):
            self._events["rerecord_episode"] = False
            self._events["exit_early"] = False
            logger.debug("Keyboard event → start (rerecord)")
            return "start"

        if self._events.get("exit_early"):
            self._events["exit_early"] = False
            logger.debug("Keyboard event → end")
            return "end"

        return None
