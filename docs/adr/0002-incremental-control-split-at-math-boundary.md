# 增量式控制沿数学边界切分

## 背景

松灵官方文档定义的增量式控制公式为 `Result = T_zero * inv(T_begin) * T_end`，其中 `T_begin`/`T_end` 来自 Pika 位姿，`T_zero` 来自机械臂末端位姿。这个公式同时需要 Teleop 侧的 Pika 数据和 Robot 侧的机械臂数据。

实现上必须决定：这个计算放在哪一侧？

## 决策

将公式沿数学边界拆分。Teleop 只计算纯 Pika 增量 `ΔT = inv(T_begin) * T_end`；Robot 在 `send_action()` 内部完成 `Result = T_zero * inv(R_adjust) * Scale(ΔT, s) * R_adjust`，其中 `R_adjust`（坐标系对齐旋转）和 `s`（运动缩放因子）是 Robot 配置项。

数学上：`Result = T_zero * inv(T_begin * R_adjust) * (T_end * R_adjust)` 经矩阵运算等价于 `T_zero * inv(R_adjust) * ΔT * R_adjust`，证明拆分严格正确。Pika SDK 中的常量平移偏移（如 0.172m）在增量计算 `inv(T_begin) * T_end` 中自动消去。

## 被拒绝的方案

- **全部在 Teleop**：Teleop 需要在遥操开始时从 Robot 读取 `T_zero`，并且需要知道 `R_adjust`。引入跨模块依赖，切换机械臂时 Teleop 配置也要改。
- **全部在 Robot**：Robot 需要持续接收原始 Pika 位姿（`T_begin` 和 `T_end`）。但这打破了 Pika 的数据模型——增量控制的核心是"在遥操开始时锁定基准位姿"，这个锁定逻辑自然属于输入设备侧。

## 后果

- `PikaSenseTeleoperator.get_action()` 输出的是 `ΔT`（SE(3) 上的相对变换），不是笛卡尔绝对位姿。这个 `ΔT` 是纯人手运动意图，品牌无关、设备无关。
- 未来换其他追踪设备（如 SpaceMouse），只需新设备能输出 ΔT，Robot 侧完全不改。
- `R_adjust` 归属 Robot 配置：它取决于机械臂末端坐标系定义（Pika 的 x前/y左/z上 是固定的，变化的是 EE 的轴朝向）。
- 每个 episode 开始时双方都需调用 `reset_reference()`：Teleop 重置 `T_begin`，Robot 重置 `T_zero`（因 episode 间 robot 可能被重置到不同位置）。
