# sim_teleop 设计文档

## 1. 项目目标

构建一个可复用的仿真遥操作与数据采集框架，支持使用不同遥操作设备（如松灵 Pika Sense）在 MuJoCo 仿真环境中遥操任意品牌机械臂（单臂/双臂/人形手臂），并采集 LeRobot 格式数据集。

**核心价值主张**：切换机械臂品牌时只需改 YAML 配置，不改代码。

首个验证场景：双 JAKA ZU12 机械臂 + Pika Sense 双手遥操。

## 2. MVP 验证标准

| 标准 | 描述 |
|------|------|
| **L1 链路打通** | Pika 手动移动 → MuJoCo 中双臂跟随移动；数据写入 parquet + mp4；`sim-teleop-record` 命令无报错 |
| **L3 跨品牌切换** | 同一套 Pika 设备，仅改 MJCF 路径和配置即可采集另一品牌机械臂数据 |

明确排除：策略训练/部署（L2）、真机部署、实时性能极致优化、复杂物理（软体/流体/布料）、多用户并发、自动标定。

## 3. 性能指标

| 指标 | 目标 |
|------|------|
| 控制帧率 | 30 fps |
| 仿真步进频率 | ≥ 500 Hz |
| IK 单次求解 | < 5 ms |
| 位姿端到端延迟 | < 50 ms |
| 相机渲染 | 3 路同步 @ 控制帧率 |

## 4. 架构概述

两条 CLI 路径共用 SimRobot / Teleop / PoseSource 组件：

- `sim-teleop-record`（ADR-0005 自定义 record_loop）— 数据采集
- `sim-teleop-teleoperate`（ADR-0008 纯遥操）— 不录制，挂 MuJoCo 被动 viewer 调映射 + re-center（ADR-0010）

```
┌──────────────────────────────────────────────────────────────────┐
│              record_loop / teleop_loop                            │
│                                                                   │
│  EventTrigger ──→ episode 控制 (延迟+确认) [仅 record]            │
│  Re-center ──→ /sim_teleop/recenter 重锁中立位 [仅 teleop]        │
│                                                                   │
│  ┌─────────────────────┐        ┌──────────────────────────────┐ │
│  │ PikaSenseTeleop     │        │ SimRobot                     │ │
│  │ (数据直通,无滤波)    │ ΔT     │                              │ │
│  │ PoseSource ─→ pose  │───────→│ target = T_zero + s*(R_adj@Δ)│ │
│  │  ├ TFPoseSource(默认)│        │ 控制稳定性分层 (ADR-0009)     │ │
│  │  ├ ROSPoseSource    │        │  死区→钳制→IK→限位→平滑      │ │
│  │  └ MockPoseSource   │        │ ┌────────────────────────┐   │ │
│  │                     │        │ │ Sim Thread (500Hz)     │   │ │
│  │ delta_pos=T_end.pos │        │ │  mj_step → snapshot    │   │ │
│  │   - T_begin.pos     │        │ │  + 3 cameras render    │   │ │
│  │   (世界系, ADR-0006) │        │ │  (atomic, time-synced) │   │ │
│  └─────────────────────┘        │ └────────────────────────┘   │ │
│                                  │ Viewer: 独立 MjData 渲染      │ │
│                                  │ Scene Builder (MjSpec)        │ │
│                                  │  base + arms + objects        │ │
│                                  │  + contact exclusions 复制    │ │
│                                  │ Safety: limits, collision     │ │
│                                  │ PoseMonitor: 跳变质量监控     │ │
│                                  └────────────┬───────────────┘ │
│                                  LeRobotDataset v3.0 [仅 record] │ │
│                                  action = joint_angles          │ │
│                                  obs = joints + 3 cameras       │
└──────────────────────────────────────────────────────────────────┘
```

### 数据流（单帧）

```
1. Pika Sense → PoseSource.get_latest_pose() → (position[3], rotation[4])
2. PikaSenseTeleoperator.get_action()（数据直通, ADR-0006）:
   delta_pos = T_end.pos - T_begin.pos        ← 世界系平移差
   delta_R   = compute_delta(T_begin, T_end)  ← 相对旋转
   return {left: Δ_left, right: Δ_right, grippers: {...}}
3. SimRobot.send_action(Δ)（ADR-0006 + ADR-0009）:
   adjusted_pos = R_adjust @ delta_pos        ← base_link→world
   工作空间钳制 (workspace_radius)
   target_pos = T_zero.pos + scale * adjusted_pos
   target_R   = T_zero.R @ (R_adjust @ delta_R @ R_adjustᵀ)
   joint_angles = IKSolver.solve(target, current_qpos)
   关节限位钳制 + EMA 平滑 + 死区
   data.ctrl[:] = joint_angles → (sim 线程拾取, mj_step × N)
   return joint_angles               ← 写入数据集 [仅 record]
4. SimRobot.get_observation():
   return {joints + 3 camera images}  ← 原子快照, 与 send_action 同一物理状态
5. dataset.add_frame({**observation, **action, "task": ...})  [仅 record]
```

### 抽象层一览

| 抽象接口 | 用途 | 当前实现 | 后续扩展 |
|----------|------|---------|---------|
| PoseSource | 位姿数据源 | TFPoseSource（默认, ADR-0007）、ROSPoseSource（回退）、MockPoseSource | SDKPoseSource |
| IKSolver | 逆运动学求解 | DLSIKSolver | MuJoCoMinimizeSolver, 厂商原生 |
| EventTrigger | Episode 控制 | KeyboardEventTrigger | GestureEventTrigger, VoiceEventTrigger |

## 5. 仿真模型

- **后台线程**（ADR-0003）：500Hz 物理步进 + 原子快照
- **相机**（ADR-0004）：SimRobot 内部统一渲染，保证关节角度与图像严格时间同步
- **被动 viewer**（ADR-0008）：纯遥操路径用独立 `MjData` 渲染（防 `mj_copyDataVisual` "stack in use" 崩溃），从 SimThread 快照同步 qpos/qvel
- **场景**：MjSpec 程序化构建，三层（基础环境 + 机械臂 + 任务物体）
- **MJCF 增强**：单臂 → 双臂自动合并（后缀化 body/joint/site）+ TCP site 创建 + position actuator 注入 + **接触排除复制**（ADR-0009 第 2 层，防相邻 link 网格穿透锁死关节）
- **重置**：episode 间机械臂 smooth_home 归位（弯曲 home_qpos 避奇异点，ADR-0009 第 1 层）+ 物体回到初始位置 + 重锁 T_zero

## 6. 配置体系

混合方案：LeRobot dataclass + CLI（简单参数）+ YAML 场景文件（复杂嵌套配置）。

```bash
# 纯遥操（调映射 + re-center，不录制）
sim-teleop-teleoperate --robot.scene_path=configs/jaka_dual_table.yaml
# 录制
sim-teleop-record    --robot.scene_path=configs/jaka_dual_table.yaml
```

默认 `pose_source.type=tf`（get_code 纯光学 /tf，ADR-0007）。位姿源、关节名、末端 body、夹爪、双臂布局、相机、桌面/物体、IK、控制稳定性参数、重置、安全约束均在一个 YAML 内。

## 7. 数据格式

LeRobotDataset v3.0（由 LeRobot 代码库版本决定，无需框架级切换）。

- `action`：关节角度（float32），来自 `send_action()` 返回值（ADR-0001）
- `observation.state`：关节角度（当前状态）
- `observation.images.{cam_name}`：3 路相机图像

## 8. 安全与日志

- **关节超限检测**：可配置每关节安全范围，超限记录 WARNING
- **物体穿透检测**：MuJoCo 物理穿透记录 WARNING
- **ROS topic 健康监控**：可配置频率检测
- **PoseMonitor**（数据源无关）：每帧帧间跳变指标（pos_jump / rot_jump / accurate），每 300 帧汇总日志（平均/最大/p95 跳变、accurate 占比、实际频率），定位位姿质量问题
- **结构化日志**：文件 + 终端双输出
  - DEBUG：关节角度、目标位姿、IK 时间（可配置采样频率）
  - INFO：episode 开始/结束、fps 统计、连接状态
  - WARNING：超限、穿透、topic 异常
  - 路径：`data/<dataset>/logs/<timestamp>.log`

## 9. 开发方式

- **TDD**：测试先行，MockPoseSource 支持无硬件集成测试
- **conda 环境**：`mujoco`（Python 3.10, mujoco 3.10.0, lerobot, rospy）

## 10. 相关文档

- [术语表](../CONTEXT.md)
- [ADR-0001](adr/0001-ik-in-robot-dataset-stores-send-action-return.md)：IK 在 Robot 内部
- [ADR-0002](adr/0002-incremental-control-split-at-math-boundary.md)：增量式控制切分（平移部分被 ADR-0006 取代）
- [ADR-0003](adr/0003-background-thread-simulation.md)：后台线程仿真
- [ADR-0004](adr/0004-cameras-managed-by-simrobot-internally.md)：相机统一渲染
- [ADR-0005](adr/0005-custom-record-loop-not-fork.md)：自定义 record_loop
- [ADR-0006](adr/0006-世界系delta_pos增量公式.md)：世界系 delta_pos 增量公式
- [ADR-0007](adr/0007-TFPoseSource为默认数据源.md)：TFPoseSource 为默认数据源
- [ADR-0008](adr/0008-纯遥操路径与被动viewer.md)：纯遥操路径与被动 viewer
- [ADR-0009](adr/0009-控制稳定性分层防御.md)：控制稳定性分层防御
- [ADR-0010](adr/0010-re-center坐标对齐.md)：re-center 坐标对齐
- [文件夹结构规范](project-structure.md)
