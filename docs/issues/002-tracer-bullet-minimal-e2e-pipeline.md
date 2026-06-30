# Issue 2: Tracer bullet — 最小端到端管线

## Parent

PRD: docs/prd.md

## What to build

构建最薄但架构完整的端到端数据采集管线，证明 ADR-0001 ~ ADR-0005 的架构可行。路径：

MockPoseSource（预录轨迹）→ PikaSenseTeleoperator（计算增量 ΔT = inv(T_begin) * T_end）→ DLS IK Solver → SimRobot（加载 MuJoCo 内置简单机械臂模型，后台线程 500Hz 步进，原子快照）→ sim_record（自定义录制循环，存储 send_action 返回值）→ LeRobotDataset（parquet 输出）

**刻意排除**：相机渲染、场景物体、双臂 MJCF 合并、ROSPoseSource、EventTrigger 延迟逻辑、安全监控、日志。这些在后续 issue 中逐层添加。

SimRobot 加载 MuJoCo 内置模型（如 `reference/mujoco/model/tendon_arm/arm26.xml` 或自建简单 6DOF arm），不要求用户 MJCF。

## Acceptance criteria

- [ ] `math/transforms.py`：SE3 操作（xyzrpy ↔ 4x4 matrix、矩阵乘法、逆矩阵）、增量 ΔT 计算（inv(T_begin) * T_end）、Result 计算（T_zero * inv(R_adjust) * Scale(ΔT, s) * R_adjust）
- [ ] `pose/base.py` + `pose/mock_source.py`：MockPoseSource 可用（Issue 1 已建骨架，此处完善位姿回放逻辑）
- [ ] `ik/base.py` + `ik/dls.py`：DLS IK Solver 用 mj_jacSite 算 Jacobian，2-5 次迭代收敛，位置误差 < 1mm
- [ ] `teleoperators/pika_teleop.py`：PikaSenseTeleoperator 实现 LeRobot Teleoperator 接口，get_action() 返回 ΔT + gripper 值，不依赖具体机械臂
- [ ] `robots/sim_robot.py`：SimRobot 实现 LeRobot Robot 接口，connect() 加载 MuJoCo 模型，send_action(ΔT) 内部做 Result + IK → 关节角度 → 设 ctrl，get_observation() 返回关节状态
- [ ] `sim/sim_thread.py`：后台线程 500Hz mj_step + 锁保护原子快照（ADR-0003）
- [ ] `record/record_loop.py`：sim_record() 自定义录制循环，存储 send_action() 返回值（关节角度）作为 dataset action（ADR-0001, ADR-0005）
- [ ] 集成测试 `tests/integration/test_record_loop.py`：MockPoseSource 驱动完整 sim_record 流程，验证输出 LeRobotDataset 的 action 为关节角度（非笛卡尔位姿）、observation.state 为关节状态
- [ ] 单元测试 `tests/unit/test_transforms.py`：增量控制公式数学正确性
- [ ] 单元测试 `tests/unit/test_ik_dls.py`：给定已知笛卡尔目标位姿，IK 解算后经正运动学回到目标位姿

## Blocked by

- Issue 1（项目脚手架 + MockPoseSource）
