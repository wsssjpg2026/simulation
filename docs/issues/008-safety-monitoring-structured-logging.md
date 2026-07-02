# Issue 8: 安全监控 + 结构化日志

## Parent

PRD: docs/prd.md

## What to build

添加安全约束检测和完备的结构化日志系统。

**安全监控**：
1. **关节超限检测**：每个关节可配置安全范围（null = 从 MJCF joint range 自动读取）。sim 线程每步检查 qpos 是否超限，超限记录 WARNING
2. **物体穿透检测**：检测 MuJoCo 物理仿真中的物体穿透（contact penetration depth），超过阈值记录 WARNING
3. **ROS topic 频率监控**：可配置预期频率，实际频率偏差过大时记录 WARNING

**结构化日志**：
1. `logging_config.py`：文件 + 终端双输出，按模块和级别过滤
2. DEBUG：每帧关节角度、目标位姿、IK 求解时间（可配置采样频率，不必每帧都记）
3. INFO：episode 开始/结束、fps 统计、连接状态
4. WARNING：超限、穿透、topic 异常
5. 日志文件路径：`data/<dataset>/logs/<timestamp>.log`

## Acceptance criteria

- [x] `safety/joint_limits.py`：关节超限检测，可配置阈值（null 时从 MJCF 自动读取），超限返回违规关节列表
- [x] `safety/collision_monitor.py`：物体穿透检测，超过阈值返回穿透物体对列表
- [x] `logging_config.py`：文件 + 终端双输出配置，日志文件在 `data/<dataset>/logs/` 下
- [x] SimRobot sim 线程每步（或可配置频率）调用安全检测
- [x] 安全违规记录 WARNING 级别日志，包含关节名/物体名/违规值
- [x] IK 求解时间记录到 DEBUG（可配置采样频率）
- [x] ROS topic 频率监控（ROSPoseSource 中），异常时 WARNING
- [x] 测试 `tests/unit/test_joint_limits.py`：超限检测正确性
- [x] 测试 `tests/unit/test_collision_monitor.py`：穿透检测正确性

## Blocked by

- Issue 5（场景物体 + reset — SimRobot 已有完整 sim 线程）
