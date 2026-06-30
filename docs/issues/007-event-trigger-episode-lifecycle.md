# Issue 7: EventTrigger + Episode 生命周期

## Parent

PRD: docs/prd.md

## What to build

实现可插拔的 episode 控制触发器和完整的 episode 生命周期管理。

1. **EventTrigger 抽象**：`events/base.py` 定义接口 `poll() -> 'start'|'end'|'stop'|None`
2. **KeyboardEventTrigger**：包装 LeRobot 原生键盘监听（左箭头=end、右箭头=start/rerecord、ESC=stop）
3. **可配置延迟**：`start_delay_s`（触发开始后等 N 秒再真正录制，带终端倒计时）、`end_delay_s`（触发结束后等 N 秒缓冲再停止录制）
4. **Post-episode 确认**：`confirm=true` 时每段录制后终端提示保留/丢弃；`confirm=false` 自动保留
5. **sim_record 集成**：sim_record() 用 EventTrigger 替代 LeRobot 原生 events dict

## Acceptance criteria

- [ ] `events/base.py`：EventTrigger ABC，包含延迟配置和倒计时逻辑
- [ ] `events/keyboard_trigger.py`：KeyboardEventTrigger 包装 LeRobot 键盘监听
- [ ] start_delay_s 倒计时：触发开始信号后，终端显示倒计时（如 "3...2...1...录制开始"），倒计时结束后才真正开始录制
- [ ] end_delay_s 缓冲：触发结束信号后，继续录制 N 秒再停止（让用户完成最后动作）
- [ ] Post-episode 确认：录制结束后终端提示 "保留本段? [Y/n]"，n 则 clear_episode_buffer() 丢弃
- [ ] sim_record() 使用 EventTrigger 替代原生 events
- [ ] 测试 `tests/unit/test_event_trigger.py`：延迟逻辑、确认逻辑（mock stdin）

## Blocked by

- Issue 5（场景物体 + reset — sim_record 已有 episode 循环基础）
