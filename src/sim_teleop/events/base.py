"""EventTrigger 抽象基类 — 可插拔的 episode 控制触发器。

所有触发方式（键盘、手势、语音等）通过实现此接口接入框架。
延迟、倒计时和确认逻辑为通用方法，所有实现共享。
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class EventTrigger(ABC):
    """Episode 控制触发器抽象接口。

    poll() 返回离散事件信号，驱动 sim_record 的 episode 生命周期：
    - 'start'：开始 / 重录当前 episode
    - 'end'：结束当前 episode
    - 'stop'：停止全部录制
    - None：无事件

    start_delay_s / end_delay_s / confirm 为通用配置，
    倒计时和确认逻辑由具体方法提供（所有实现共享）。

    实现包括：
    - KeyboardEventTrigger：包装 LeRobot 原生键盘监听
    - MockEventTrigger：测试用，回放预录事件序列
    - 后续：手势触发、语音触发等

    Args:
        start_delay_s: 触发开始信号后等待秒数（倒计时），然后才真正录制
        end_delay_s: 触发结束信号后继续录制秒数（缓冲），然后停止
        confirm: True 时每段录制后终端提示保留/丢弃；False 自动保留
    """

    def __init__(
        self,
        start_delay_s: float = 0.0,
        end_delay_s: float = 0.0,
        confirm: bool = False,
    ):
        self.start_delay_s = start_delay_s
        self.end_delay_s = end_delay_s
        self.confirm = confirm
        self._end_buffer_start: float | None = None

    @abstractmethod
    def connect(self) -> None:
        """启动触发器（如键盘监听）。"""

    @abstractmethod
    def disconnect(self) -> None:
        """停止触发器。"""

    @abstractmethod
    def poll(self) -> str | None:
        """返回当前事件信号。

        非阻塞调用。每次返回一个事件后清空，连续调用返回 None
        直到下一个事件发生。

        Returns:
            'start' — 开始/重录当前 episode
            'end' — 结束当前 episode
            'stop' — 停止全部录制
            None — 无事件
        """

    def run_start_countdown(self) -> None:
        """start_delay_s > 0 时在终端显示倒计时。

        如 start_delay_s=3 显示 "3...2...1...录制开始"。
        小数部分（如 2.7 的 0.7s）在整数倒计时结束后静默等待。
        start_delay_s=0 时无操作。
        """
        if self.start_delay_s <= 0:
            return

        whole = int(self.start_delay_s)
        for i in range(whole, 0, -1):
            print(f"\r  {i}...", end="", flush=True)
            time.sleep(1.0)

        frac = self.start_delay_s - whole
        if frac > 0:
            time.sleep(frac)

        print("\r  录制开始!      ")
        logger.info("Recording started (countdown %.1fs)", self.start_delay_s)

    def start_end_buffer(self) -> None:
        """记录结束缓冲的起始时间戳。

        收到 'end' 信号时调用。之后通过 is_end_buffer_done() 判断
        缓冲是否结束。end_delay_s=0 时立即标记为完成。
        """
        self._end_buffer_start = time.perf_counter()
        logger.info("End buffer started (%.1fs)", self.end_delay_s)

    def is_end_buffer_done(self) -> bool:
        """判断结束缓冲是否已超时。

        start_end_buffer() 未调用时返回 False（尚未收到结束信号）。

        Returns:
            True — 缓冲已超时，应停止录制
            False — 尚未收到 end 信号，或仍在缓冲中
        """
        if self._end_buffer_start is None:
            return False
        elapsed = time.perf_counter() - self._end_buffer_start
        return elapsed >= self.end_delay_s

    def reset_end_buffer(self) -> None:
        """重置结束缓冲状态（新 episode 前调用）。"""
        self._end_buffer_start = None

    def ask_confirm(self) -> bool:
        """终端提示保留/丢弃本段录制。

        confirm=False 时自动返回 True（保留），不提示。
        confirm=True 时读取用户输入，默认保留（Y）。

        Returns:
            True — 保留本段录制
            False — 丢弃本段录制
        """
        if not self.confirm:
            return True

        try:
            response = input("保留本段? [Y/n] ").strip().lower()
        except EOFError:
            logger.debug("Non-interactive environment, keeping episode by default")
            return True

        keep = response in ("", "y", "yes")
        logger.info("Episode confirm: %s", "keep" if keep else "discard")
        return keep
