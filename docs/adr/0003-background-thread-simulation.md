# 后台线程仿真模型

## 背景

`sim_record()` 的控制循环以 30fps 运行，但 MuJoCo 物理仿真通常需要 500Hz 步进以保证物理平滑性。存在频率鸿沟：控制循环每 33ms 调用一次 `send_action()`/`get_observation()`，但物理需要在 33ms 内步进约 16 次。

两种方案：同步步进（在 `send_action()` 内部步进 N 步）或后台线程（独立线程持续步进）。

## 决策

采用后台线程方案（模仿 LeRobot UnitreeG1 的 `_subscribe_lowstate` 模式）。物理仿真在守护线程中按 500Hz 持续步进。`send_action()` 写入锁保护的目标关节角度；`get_observation()` 读取锁保护的状态快照。两者均非阻塞。

```
sim 线程 (500Hz):  mj_step → 更新 qpos → (渲染相机) → 原子快照
                                                    ↑
控制循环 (30Hz):    get_observation() ──读快照──┘
                   send_action(ΔT) ───写目标──┐
                                                    ↓
sim 线程:          下一次 mj_step 用新目标设 ctrl
```

## 被拒绝的方案

- **同步步进（send_action 内部步进 N 步）**：每帧严格对应 N 步物理，完全确定可复现。但分析后发现"确定性"优势对数据采集和训练没有实际意义：±2ms 的采样抖动远小于 33ms 控制周期，Pika 位姿源本身也有抖动，训练策略本应对时序扰动鲁棒。同步方案还会在 `send_action` 时阻塞控制循环。

## 后果

- 后台线程必须正确处理线程生命周期：`daemon=True`，`shutdown_event` 控制退出，`disconnect()` 中 `join(timeout)`。
- `send_action()` 内的 IK 求解不在 sim 线程中执行（否则阻塞物理步进）——IK 在控制线程的 `send_action` 中完成后将结果写入锁保护的 `_target_action`，sim 线程在下次 step 时拾取。
- 快照中必须包含同一物理状态下的关节角度和所有相机图像（见 ADR-0004），锁的范围覆盖 mj_step + 渲染 + 快照写入。
