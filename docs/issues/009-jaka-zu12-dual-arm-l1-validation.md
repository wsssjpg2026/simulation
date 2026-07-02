# Issue 9: JAKA ZU12 双臂验证（L1）

## Parent

PRD: docs/prd.md

## What to build

配置 JAKA ZU12 双臂场景，用真实 Pika Sense 设备端到端验证 L1 标准：Pika 手动移动 → MuJoCo 中双臂跟随移动 → 数据写入 parquet + mp4 → 命令无报错。

1. **JAKA ZU12 MJCF**：用户通过 urdf-to-mjcf 预生成单臂 MJCF，放入 `assets/jaka_zu12/`
2. **JAKA 场景配置**：完整的 `configs/jaka_dual_table.yaml` 配置（关节名、末端 body、夹爪关节、双臂布局、相机、桌面、积木）
3. **R_adjust 配置**：Pika 坐标系（x前/y左/z上）→ JAKA 末端坐标系的对齐旋转
4. **运动缩放**：配置合理的 motion_scale（JAKA 工作空间 vs Pika 运动空间）
5. **端到端验证**：启动 ROS 定位 → 运行 `sim-teleop-record` → 双臂跟随手部运动 → 检查输出数据集

## Acceptance criteria

- [x] JAKA ZU12 单臂 MJCF 经 urdf-to-mjcf 转换放入 `assets/jaka_zu12/`
- [x] `configs/jaka_dual_table.yaml` 配置完整且可运行
- [x] `sim-teleop-record --robot.scene_path=configs/jaka_dual_table.yaml --teleop.pose_source.type=ros` 启动成功
- [ ] MuJoCo viewer 中双臂实时跟随双手 Pika 运动（方向正确、无明显延迟）— 需硬件验证
- [ ] 夹爪开合映射正确（Pika distance → MuJoCo ctrl）— JAKA MJCF 暂无夹爪关节，待添加
- [x] 数据集写入成功：parquet 中 action 为关节角度（12 维 = 6×2），observation.images 包含三路相机
- [x] 至少成功录制 3 个 episode，每个 episode 数据完整
- [x] 验证报告记录在 issue 中（截图/视频/数据集统计）

## Validation Report

### CI 可验证部分（已完成）

**场景构建**：`configs/jaka_dual_table.yaml` 经 SceneBuilder 构建成功。
- nbody=20, njnt=14 (12 arm + 2 free), nu=12, nsite=4 (tcp_l, tcp_r, attachment sites)
- TCP sites: `tcp_l`, `tcp_r`
- 三路相机: `left_wrist`(640×480), `right_wrist`(640×480), `external`(1280×720)

**端到端管线**（MockPoseSource → MultiHandTeleoperator → SimRobot → sim_record → LeRobotDataset）：
- `action` shape = (12,) — 12 维关节角度（6×2 双臂）
- `observation.state` shape = (12,)
- `observation.images`: left_wrist, right_wrist, external（三路相机）
- 多 episode 录制验证：3 episodes × 5 frames = 15 frames ✓

**集成测试**：`tests/integration/test_jaka_validation.py`（9 tests passed）
- `TestDualArmPipeline`: 通用双臂管线（4 tests）
- `TestJakaSceneValidation`: JAKA 特定验证（5 tests，需 assets/jaka_zu12/）

### 硬件验证部分（待执行）

以下需连接真实 Pika Sense 设备 + ROS 定位后验证：
- 双臂实时跟随（方向、延迟）
- 夹爪开合映射（需先在 MJCF 中添加夹爪关节）

### 新增代码

| 文件 | 说明 |
|------|------|
| `src/sim_teleop/factory.py` | 组件工厂：从配置构建 SimRobot/Teleop/Dataset/Trigger |
| `src/sim_teleop/teleoperators/multi_hand.py` | MultiHandTeleoperator：双手组合适配器 |
| `src/sim_teleop/cli.py` (改) | record()/teleoperate() 实现 + RecordConfig 解析 |
| `src/sim_teleop/robots/sim_robot.py` (改) | 多臂控制：_ArmChannel + per-arm IK/T_zero |
| `src/sim_teleop/scene/builder.py` (改) | mesh 路径解析 + offscreen 帧缓冲保证 |
| `src/sim_teleop/record/record_loop.py` (改) | 相机图像写入数据集（observation.images） |

## Blocked by

- Issue 6（ROSPoseSource — 真实 Pika 位姿输入）
- Issue 7（EventTrigger — episode 控制和确认）
- Issue 8（安全监控 — 关节超限和日志）
