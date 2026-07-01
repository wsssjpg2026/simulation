"""KeyboardEventTrigger — 键盘事件触发器。

包装 pynput 键盘监听（与 LeRobot 使用同一机制），按键映射：
- 右箭头 → 'start'（开始/重录）
- 左箭头 → 'end'（结束当前 episode）
- ESC → 'stop'（停止全部录制）

在 headless 环境（无图形界面）中优雅降级：poll() 始终返回 None，
不阻塞录制流程。
"""

from __future__ import annotations

import logging

from sim_teleop.events.base import EventTrigger

logger = logging.getLogger(__name__)


class KeyboardEventTrigger(EventTrigger):
    """键盘驱动的 episode 触发器。

    使用 pynput 非阻塞键盘监听。poll() 读取内部事件队列。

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
        self._pending: list[str] = []
        self._headless = False

    def connect(self) -> None:
        try:
            from pynput import keyboard
        except Exception:
            logger.warning(
                "pynput unavailable (headless?). "
                "KeyboardEventTrigger will not produce events."
            )
            self._headless = True
            return

        def on_press(key):
            try:
                if key == keyboard.Key.right:
                    logger.debug("Right arrow → start")
                    self._pending.append("start")
                elif key == keyboard.Key.left:
                    logger.debug("Left arrow → end")
                    self._pending.append("end")
                elif key == keyboard.Key.esc:
                    logger.debug("ESC → stop")
                    self._pending.append("stop")
            except Exception as e:
                logger.warning("Error handling key press: %s", e)

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.start()
        logger.info("KeyboardEventTrigger connected")

    def disconnect(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._pending.clear()
        logger.info("KeyboardEventTrigger disconnected")

    def poll(self) -> str | None:
        if self._headless or not self._pending:
            return None
        return self._pending.pop(0)
