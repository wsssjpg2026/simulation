# IK 在 Robot 内部，数据集存储 send_action() 返回值

## 背景

Pika Sense 输出的是 6DOF 笛卡尔位姿（末端位置+方向），而非关节角度。LeRobot 的数据集和训练流程以关节角度为基础——所有现存 Robot 实现的 `action_features` 都是 `{motor}.pos: float`，训练策略也输出关节角度。

LeRobot 标准 `record_loop` 中，写入数据集的 action 是 `teleop.get_action()` 的输出（经 teleop_action_processor 处理后）。如果遵循这个约定，Teleop 必须在 `get_action()` 内部完成 IK 并输出关节角度。

但这会破坏 Teleoperator 的机械臂无关性——切换机械臂品牌时不仅需要改 Robot 配置，还需要改 Teleop 的 IK solver。

## 决策

IK 在 `SimRobot.send_action()` 内部完成。`PikaSenseTeleoperator.get_action()` 输出笛卡尔增量 ΔT（机械臂无关），`send_action()` 接收 ΔT 后内部计算 Result + IK → 关节角度，并**返回关节角度**。自定义 `sim_record()` 存储的是 `send_action()` 的返回值（关节角度），而非 Teleop 的原始输出。

```
Teleop.get_action() → ΔT (笛卡尔增量)
Robot.send_action(ΔT) → joint_angles (关节角度)  ← 数据集存储这个
Dataset.action = joint_angles
```

## 被拒绝的方案

- **方案 A（IK 在 Teleop 内部）**：Teleop 需要持有 MuJoCo 模型引用来做 IK。这破坏了 Teleop 的机械臂无关性——切换机械臂时 Teleop 也需要重新配置。与框架"任意机械臂"的核心目标矛盾。
- **方案 C（存笛卡尔位姿）**：数据集 action = 笛卡尔位姿。训练策略输出笛卡尔位姿，部署到真机时需要额外 IK 层。与 LeRobot 现有生态（关节空间）不兼容。

## 后果

- 标准 LeRobot `record_loop` 无法直接使用——它存储的是 Teleop 输出。需要自定义 `sim_record()` 函数（见 ADR-0005）。
- `PikaSenseTeleoperator` 的 `action_features` 返回笛卡尔位姿的 shape（如 `(7,)` = xyz+quaternion），但这**不进入数据集**——数据集的 action features 来自 `SimRobot` 的关节定义。
- 切换机械臂品牌只需改 SimRobot 配置（MJCF、关节名、IK solver），Teleop 完全不动。
