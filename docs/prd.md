# PRD: sim_teleop — 仿真遥操作与数据采集框架

## Problem Statement

机器人遥操作数据采集通常需要真实硬件（机械臂 + 遥操设备 + 相机），成本高、迭代慢、且每换一种机械臂品牌就要重新编写控制接口代码。用户需要一个仿真框架，能用松灵 Pika Sense 遥操设备在 MuJoCo 仿真中遥操**任意品牌**的机械臂，并采集 LeRobot 格式数据集，以验证通过简单配置就能切换机械臂品牌进行数据采集的能力。

## Solution

构建 `sim_teleop` Python 包，作为 LeRobot 的扩展（非 fork）。框架实现两个 LeRobot 适配器——`SimRobot`（MuJoCo 仿真被控端）和 `PikaSenseTeleoperator`（Pika 主控端）——以及一组可插拔的抽象层（PoseSource、IKSolver、EventTrigger）。用户只需提供经 urdf-to-mjcf 转换的 MJCF 和一个 YAML 配置文件，即可开始采集数据。首个验证场景为双 JAKA ZU12 机械臂。

## User Stories

### 核心遥操链路

1. 作为机器人研究者，我想用 Pika Sense 双手设备遥操 MuJoCo 中的双 JAKA ZU12 机械臂，以便在仿真中验证遥操链路可行性。

2. 作为机器人研究者，我想看到 MuJoCo viewer 中双臂实时跟随我双手的运动，以便确认遥操映射方向正确、无延迟感。

3. 作为机器人研究者，我想在遥操时双手的夹爪开合能直接映射到仿真夹爪，以便执行抓取任务。

4. 作为机器人研究者，我想在遥操开始时系统自动记录基准位姿（T_begin 和 T_zero），以便增量式控制从正确起点计算相对运动。

5. 作为机器人研究者，我想能配置运动缩放因子（如 2.0x），以便用小幅度手部运动控制大幅度机械臂运动。

### 数据采集

6. 作为数据采集者，我想用一条 CLI 命令启动数据采集（`sim-teleop-record`），以便无需写脚本就能开始录制。

7. 作为数据采集者，我想采集到的数据集 action 字段是关节角度而非笛卡尔位姿，以便训练出的策略可以直接部署到真机。

8. 作为数据采集者，我想数据集中关节角度和相机图像严格来自同一物理状态，以便训练数据没有时间错位问题。

9. 作为数据采集者，我想同时采集三路相机（左腕、右腕、外部）的图像数据，以便策略有丰富的视觉观测。

10. 作为数据采集者，我想采集的数据集格式为 LeRobotDataset v3.0（parquet + mp4），以便直接用 LeRobot 训练流程。

11. 作为数据采集者，我想每个 episode 之间有平滑的机械臂归位和物体重置，以便连续采集多个 episode。

12. 作为数据采集者，我想在 episode 录制结束后可以选择保留或丢弃本段数据，以便只保存高质量数据。

13. 作为数据采集者，我想用键盘控制 episode 的开始和结束（左箭头结束、右箭头开始/重录、ESC 停止），以便双手不离 Pika 设备就能控制录制流程。

14. 作为数据采集者，我想 episode 触发后有可配置的延迟时间（如开始前 3 秒倒计时），以便有时间准备操作姿态。

### 跨品牌切换

15. 作为机器人研究者，我想切换到另一个品牌的机械臂时只需修改 YAML 配置文件（MJCF 路径、关节名、末端 body 名），以便无需修改任何代码。

16. 作为机器人研究者，我想框架能从单臂 MJCF 自动生成双臂场景，以便不用手动合并 XML。

17. 作为机器人研究者，我想框架自动在末端 body 上创建 IK 所需的 TCP site，以便不用手动编辑 MJCF。

18. 作为机器人研究者，我想框架自动为关节注入 position actuator（如果 MJCF 中缺失），以便不用关心 actuator 配置。

### 相机配置

19. 作为数据采集者，我想通过 YAML 配置声明相机位置（mount_type=wrist/fixed/custom），以便不用手写 XML 就能放置相机。

20. 作为数据采集者，我想腕部相机自动挂载到机械臂末端 link 并跟随运动，以便获得正确的第一人称视角。

21. 作为数据采集者，我想外部相机可以放在世界坐标系的固定位置（如俯视桌面），以便获得稳定的全局视角。

### 安全与监控

22. 作为数据采集者，我想有关节超限检测和警告日志，以便知道哪些数据帧可能不可用于训练。

23. 作为数据采集者，我想有物体穿透检测和警告日志，以便识别物理仿真异常。

24. 作为开发者，我想有结构化日志（DEBUG/INFO/WARNING 分级，文件+终端输出），以便调试问题和追踪性能。

25. 作为开发者，我想 DEBUG 级别能以可配置频率记录每帧的关节角度、目标位姿和 IK 求解时间，以便精确诊断性能瓶颈。

26. 作为数据采集者，我想监控 ROS topic 的发布频率，以便及时发现 Pika 设备掉线或延迟。

### 可扩展性

27. 作为开发者，我想通过实现 PoseSource 接口就能接入新的遥操设备（如 SpaceMouse），以便框架不限于 Pika Sense。

28. 作为开发者，我想通过实现 IKSolver 接口就能切换 IK 算法（DLS / minimize / 厂商原生），以便针对不同机械臂选择最优 IK。

29. 作为开发者，我想通过实现 EventTrigger 接口就能添加新的 episode 触发方式（如手势、语音），以便未来支持更多交互方式。

30. 作为开发者，我想能切换位姿数据通路（ROS topic ↔ pika_sdk 直连），以便适配不同部署环境（有 ROS / 无 ROS）。

### 交互遥操与调参

31. 作为机器人研究者，我想用一条命令启动纯遥操（不录制数据集）并在 MuJoCo viewer 中实时观察双臂跟随，以便在采集前先把映射（方向、缩放、对齐）调对。

32. 作为机器人研究者，我想在遥操中随时重设中立位（re-center）——把"当前 pika 位姿 ↔ 当前机械臂位姿"设为新基准，且臂朝向与双手间距自动对齐 pika，以便换握姿后无缝续操、夹爪间能递物。

33. 作为机器人研究者，我想用标定脚本通过几个正交运动自动算出 R_adjust 并写回配置，以便切换数据源或基站位置变化后快速重新对齐坐标系。

### 场景配置

34. 作为数据采集者，我想通过 YAML 声明任务物体（box/sphere/cylinder/mesh + 位置 + 颜色 + 摩擦），以便不用手写 MJCF XML 就能搭建任务场景。

35. 作为数据采集者，我想 episode 重置时物体自动回到 YAML 配置的初始位置，以便连续采集条件一致的数据。

### 测试

36. 作为开发者，我想有 MockPoseSource 能回放预录位姿序列，以便在无 Pika 硬件的情况下运行集成测试。

37. 作为开发者，我想 CI 流水线能无硬件运行全部测试，以便每次提交自动验证。

## Implementation Decisions

### 架构决策（详见 docs/adr/0001-0010）

- **ADR-0001**：IK 在 SimRobot.send_action() 内部完成，数据集存储 send_action() 返回的关节角度。PikaSenseTeleoperator 输出笛卡尔增量 ΔT（机械臂无关）。
- **ADR-0002**：增量式控制沿数学边界切分。Teleop 计算 ΔT；Robot 持有 T_zero/R_adjust/scale。（平移部分被 ADR-0006 取代）
- **ADR-0006**：ΔT 的平移分量改为世界系差值 `T_end.pos − T_begin.pos`（旋转仍为相对旋转）。Teleop 数据直通无滤波，稳定性职责移到 Robot 侧。
- **ADR-0003**：后台线程仿真。500Hz 物理步进 + 锁保护原子快照。send_action/get_observation 非阻塞读写。
- **ADR-0004**：相机由 SimRobot 内部统一渲染（同一锁内、同一 mjData 状态下渲染所有相机），保证关节角度与图像严格时间同步。
- **ADR-0005**：自定义 sim_record() 函数，复用 LeRobot 的 Robot/Teleoperator/LeRobotDataset 类，不 fork 不 monkey-patch。
- **ADR-0007**：TFPoseSource（get_code 纯光学 /tf）为默认数据源；ROSPoseSource（IMU 融合）回退用。
- **ADR-0008**：纯遥操路径（sim-teleop-teleoperate）独立于 record；MuJoCo 被动 viewer 用独立 MjData 渲染。
- **ADR-0009**：控制稳定性分层防御（弯曲 home 位 / 接触排除复制 / 工作空间钳制 / 关节限位钳制 / IK 目标平滑 EMA / 位置死区）。
- **ADR-0010**：re-center 坐标对齐（重锁 T_begin+T_zero + 朝向 snap + TCP y 间距 + 清平滑状态）。

### 模块与接口

**PoseSource 抽象**（pose/）：统一接口 `get_latest_pose() -> (position[3], rotation[4])` 和 `get_latest_gripper() -> float`。默认 TFPoseSource（读 get_code 的 /tf，ADR-0007）；ROSPoseSource（订阅 pika_double_locator 的 4 个 topic）作回退；MockPoseSource 测试用；SDKPoseSource 后续。PoseMonitor（pose/monitor.py）数据源无关地监控帧间跳变质量。

**IKSolver 抽象**（ik/）：统一接口 `solve(target_pos, target_quat, current_qpos) -> joint_angles`。默认实现 DLSIKSolver（Damped Least Squares，用 mj_jacSite 算 Jacobian，2-5 次迭代收敛）。

**EventTrigger 抽象**（events/）：统一接口 `poll() -> 'start'|'end'|'stop'|None`，支持 start_delay_s / end_delay_s 和 post-episode confirm。默认 KeyboardEventTrigger。

**SimRobot**（robots/）：实现 LeRobot Robot 接口。connect() 时用 MjSpec 程序化构建场景（三层：基础环境 + 机械臂 + 物体），注入 TCP site、position actuator、相机元素，复制接触排除（ADR-0009）。后台 sim 线程步进 + 渲染 + 原子快照。send_action(ΔT) 内部完成世界系 Result 计算（ADR-0006）+ 控制稳定性分层（ADR-0009：死区/钳制/IK/限位/平滑）+ IK。支持 reset_reference / re-center 坐标对齐（ADR-0010）。observation_features 返回关节角度 float + 相机 shape tuple。

**PikaSenseTeleoperator**（teleoperators/）：实现 LeRobot Teleoperator 接口。持有 PoseSource 实例。get_action() 数据直通计算世界系 delta_pos + 相对旋转（ADR-0006，无滤波），返回（机械臂无关）。action_features 返回笛卡尔增量 shape（不进入数据集）。双臂场景由 MultiHandTeleoperator 组合两个 PikaSenseTeleoperator。

**sim_record()**（record/）：自定义录制主循环。存储 send_action() 返回值（关节角度）作为 dataset action。集成 EventTrigger 的延迟/确认逻辑。

**Scene Builder**（scene/）：用 MjSpec 程序化组装三层场景。支持自动从单臂 MJCF 生成双臂布局。

**Camera Injector**（cameras/）：将声明式相机配置注入 MjSpec。mount_type=wrist 自动挂载到指定 body；mount_type=fixed 挂载到 worldbody。

**Safety**（safety/）：关节超限检测（可配置每关节安全范围，从 MJCF joint range 自动读取或用户指定）+ 物体穿透检测。违规记录 WARNING 日志。

**Transforms**（math/）：SE3 操作（xyzrpy ↔ 4x4 matrix）、增量控制公式、R_adjust 旋转、缩放因子应用。

### 配置体系

混合方案：LeRobot dataclass + CLI（简单参数）+ YAML 场景文件（复杂嵌套配置）。CLI 入口 `sim-teleop-record`，通过 `--robot.scene_path` 指向 YAML。

### 数据流（单帧）

```
PoseSource.get_latest_pose() → Pika 6D 位姿
PikaSenseTeleop.get_action() → 世界系 delta_pos + 相对 delta_quat（ADR-0006，数据直通无滤波）
SimRobot.send_action(Δ) → R_adjust 对齐 + 控制稳定性分层(ADR-0009) + IK → joint_angles (返回值, 写入 dataset)
SimRobot.get_observation() → joints + 3 camera images (原子快照)
dataset.add_frame({**obs, **joint_angles, "task": ...})
```

## Testing Decisions

### 测试哲学

只测试外部行为，不测试实现细节。验证"给定输入，输出正确"，不验证"内部怎么实现的"。

### 测试缝隙

三个层次：

**缝隙 1（主，集成测试）**：`sim_record()` 端到端。MockPoseSource 提供预录位姿序列 → 跑完整 sim_record → 验证输出 LeRobotDataset 的 action/observation 格式和内容。覆盖整个数据流（ΔT 计算 → IK → MuJoCo 步进 → 渲染 → 数据写入）。跨品牌验证（L3）也在此层：同一 MockPoseSource 配合不同 MJCF 配置，验证 action shape 随关节数变化。

**缝隙 2（SimRobot 独立验证）**：IK 精度（给定已知笛卡尔目标位姿，验证解算出的关节角度经正运动学后回到目标位姿，误差 < 1mm）；场景构建（双臂 MJCF 合并正确、TCP site 创建、actuator 注入、相机注入）；原子快照同步（关节角度和图像来自同一物理状态）。

**缝隙 3（纯单元测试，无 MuJoCo）**：SE3 数学（增量控制公式正确性、R_adjust 旋转验证、缩放因子）；PoseSource Mock 行为；EventTrigger 延迟/确认逻辑；配置解析。

### 测试基础设施

- **conftest.py**：提供 MockPoseSource fixture、简单测试 MJCF（如内置 MuJoCo arm model）、临时数据集路径 fixture
- **MockPoseSource**：回放预录位姿序列的 PoseSource 实现
- 测试标记：`@pytest.mark.integration`（集成）、`@pytest.mark.requires_ros`（需 ROS）、`@pytest.mark.requires_hardware`（需真实设备）

## Out of Scope

- **策略训练与部署（L2）**：框架只负责数据采集。训练用 LeRobot 原生流程。
- **真机部署**：框架纯仿真。数据格式兼容真机部署，但框架不控制真机。
- **pika_sdk 直连通路（SDKPoseSource）**：默认走 TFPoseSource（ROS /tf）。PoseSource 接口已预留。
- **手势/语音触发**：用 LeRobot 原生键盘触发。EventTrigger 接口已预留。
- **全自动标定**：R_adjust 标定为半自动（人工做 3 个正交运动，脚本算 + 写回）；不追求无人工介入的全自动标定。
- **复杂物理交互**：软体、流体、布料、铰链关节物体。标准刚体碰撞即可。
- **多用户并发**：单用户单进程。
- **实时性能极致优化**：30fps 控制、500Hz 仿真、IK < 5ms 足够。

## Further Notes

### 环境信息

- conda 环境 `mujoco`：Python 3.10, mujoco 3.10.0, lerobot
- 系统 ROS Noetic，通过 PYTHONPATH + `pip install rospkg` 在 conda 环境中可用
- 四核心依赖（Python / rospy / mujoco / lerobot）已验证可同时 import

### 验证路线

1. **L1 链路打通**：Pika 手动移动 → MuJoCo 双臂跟随 → parquet 写入 → 命令无报错（Issue 009，CI + 硬件已验证）
2. **交互遥操调参**：纯遥操路径 + re-center + R_adjust 标定，先把映射调对再录数据（Issue 011，硬件已验证）
3. **L3 跨品牌切换**：同一 Pika 设备，换 MJCF 配置即可采集另一个品牌机械臂数据

### 相关文档

- [设计文档](design.md)
- [术语表](../CONTEXT.md)
- [ADR-0001~0010](adr/)
- [文件夹结构](project-structure.md)
- [JAKA 配置模板](../configs/jaka_dual_table.yaml)
- Issue：[009 JAKA L1](issues/009-jaka-zu12-dual-arm-l1-validation.md)、[010 跨品牌 L3](issues/010-cross-brand-l3-validation.md)、[011 交互遥操 + re-center + 标定](issues/011-交互遥操-重锁中立位-R_adjust标定.md)
