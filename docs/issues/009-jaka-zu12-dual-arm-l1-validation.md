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

- [ ] JAKA ZU12 单臂 MJCF 经 urdf-to-mjcf 转换放入 `assets/jaka_zu12/`
- [ ] `configs/jaka_dual_table.yaml` 配置完整且可运行
- [ ] `sim-teleop-record --robot.scene_path=configs/jaka_dual_table.yaml --teleop.pose_source.type=ros` 启动成功
- [ ] MuJoCo viewer 中双臂实时跟随双手 Pika 运动（方向正确、无明显延迟）
- [ ] 夹爪开合映射正确（Pika distance → MuJoCo ctrl）
- [ ] 数据集写入成功：parquet 中 action 为关节角度（12 维 = 6×2），observation.images 包含三路相机
- [ ] 至少成功录制 3 个 episode，每个 episode 数据完整
- [ ] 验证报告记录在 issue 中（截图/视频/数据集统计）

## Blocked by

- Issue 6（ROSPoseSource — 真实 Pika 位姿输入）
- Issue 7（EventTrigger — episode 控制和确认）
- Issue 8（安全监控 — 关节超限和日志）
