# 自定义 record_loop 而非 fork LeRobot

## 背景

ADR-0001 决定数据集存储 `send_action()` 的返回值（关节角度），而非 Teleop 的输出（笛卡尔增量）。标准 LeRobot `record_loop` 存储的是 `action_values`（Teleop 输出），因此无法直接使用。

需要决定如何处理这个差异。

## 决策

编写自定义 `sim_record()` 函数，复用 LeRobot 的 `Robot` / `Teleoperator` / `LeRobotDataset` 类，但完全拥有循环逻辑。**不 fork LeRobot，不 monkey-patch。**

```python
# sim_record() 的核心循环（简化）
obs = robot.get_observation()
ΔT = teleop.get_action()                    # 笛卡尔增量
joint_angles = robot.send_action(ΔT)        # IK → 关节角度（返回值）
frame = {**obs_frame, **joint_angles, "task": ...}
dataset.add_frame(frame)                    # 存的是关节角度
```

## 被拒绝的方案

- **Fork LeRobot**：直接改 `record_loop` 源码，发布自己的 lerobot 包。完全控制，但要维护 fork，跟随上游更新负担重——LeRobot 活跃开发中，API 频繁变化。
- **Monkey-patch**：运行时替换 `record_loop` 函数。不改源码，但脆弱——LeRobot 更新可能悄悄破坏 patch，且难以调试。

## 后果

- `record_loop` 只有 ~80 行编排逻辑，自己维护成本远低于维护一个 fork。
- LeRobot 升级时，`Robot`/`Teleoperator`/`LeRobotDataset` 接口变化远少于 `record_loop` 内部逻辑变化——复用的部分更稳定。
- 自定义循环能自然集成 EventTrigger（延迟、倒计时、episode 确认）、安全监控、结构化日志等框架特有逻辑。
- CLI 入口为独立命令（如 `sim-teleop-record`），不覆盖 LeRobot 的 `lerobot-record`。
