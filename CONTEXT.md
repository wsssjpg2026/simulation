# 领域术语表 (Glossary)

## Pika Sense 遥操核心术语

### 6D Pose
Pika Sense 输出的六自由度位姿数据（xyz 位置 + 旋转），以 `geometry_msgs/PoseStamped` 发布。
坐标系：x 轴朝前，y 轴朝左，z 轴朝上。位于夹爪中心。

### 增量式控制 (Incremental Control)
Pika 遥操的核心策略。不直接使用 Pika 的绝对位姿，而是计算相对增量后应用到机械臂初始位姿上。沿数学边界拆分（ADR-0002）：Teleop 输出机械臂无关增量，Robot 持有 T_zero/R_adjust/scale。

当前公式（平移为世界系差值，ADR-0006 取代 ADR-0002 的平移部分）：
- `delta_pos = T_end.pos − T_begin.pos`：**世界系**平移差（Teleoperator 计算，数据直通无滤波）
- `delta_R = compute_delta(T_begin, T_end).R`：相对旋转（与参考系原点无关）
- Robot 侧：`target_pos = T_zero.pos + s * (R_adjust @ delta_pos)`，`target_R = T_zero.R @ (R_adjust @ delta_R @ R_adjustᵀ)`
- `T_begin`：遥操开始 / re-center 时锁定的 Pika 基准位姿（Teleoperator 持有）
- `T_zero`：机械臂末端基准位姿（SimRobot 通过 FK 获取，reset_reference 时锁定）
- `R_adjust`：Pika base_link 坐标系 → MuJoCo world 的对齐旋转（Robot 配置，需按数据源标定，见 R_adjust 标定）
- `s`：运动缩放因子（默认 1.0）

### 坐标系对齐 (Coordinate Alignment)
通过一个调整旋转矩阵 R_adjust，把 Pika 数据源的 base_link 坐标系（x前/y左/z上）旋转到与 MuJoCo world 坐标系一致。R_adjust 取决于数据源（get_code 的 base_link 锚定在基站物理安装上），故切数据源需重标（见 R_adjust 标定）。

### pika_sdk (agx-pypika)
松灵提供的纯 Python SDK（无 ROS 依赖）。直连 USB 串口 + pysurvive 库获取位姿。
- `Sense.get_pose(device_name)` → `PoseData(position=[x,y,z], rotation=[x,y,z,w])`
- `Gripper.get_gripper_distance()` → mm
- 参考: `reference/pika_sdk/`

## sim_teleop 框架架构术语

### PoseSource
位姿数据源抽象接口。可插拔设计，支持 pika_sdk 直连和 ROS topic 两种数据通路。
- `TFPoseSource`：读 ROS /tf（base_link→tracker 序列号）+ /gripper_l/r/data — get_code 纯光学追踪（无 IMU 融合，坐标系稳定），**默认数据源**（ADR-0007）
- `ROSPoseSource`：订阅 ROS topic（/pika_pose_l/r + /gripper_l/r/data）— pika_double_locator（含 IMU 融合，基站几何受限时噪声大），回退用
- `SDKPoseSource`：pika_sdk 直连（pysurvive + pyserial，零 ROS 依赖）— 后续
- `MockPoseSource`：测试用，回放预录位姿序列
- 统一接口：`get_latest_pose() -> (position[3], rotation[4])`, `get_latest_gripper() -> float`

### PoseMonitor
位姿数据质量监控器（数据源无关，`pose/monitor.py`）。记录每帧帧间跳变指标（pos_jump、rot_jump、accurate），每 log_interval 帧输出一次汇总日志（平均/最大/p95 跳变、accurate 占比、实际频率）。最初随 ROSPoseSource 引入，因 TFPoseSource 同样需要而提取为独立模块。

### 纯遥操路径 (Pure Teleop Path)
`sim-teleop-teleoperate` CLI 命令对应的不录制路径（ADR-0008）。启动 MuJoCo 被动 viewer 实时观察双臂跟随，但不建数据集、不开键盘 EventTrigger。用于上线硬件后先把映射（方向/缩放/R_adjust/对齐）调对，再切 `record` 采集。退出靠关闭 viewer 窗口。`scripts/run_teleop.sh` 是其 wrapper（须 `conda run --no-capture-output` 以转发 stdin/stdout）。

### SimRobot (Robot)
MuJoCo 仿真被控端。后台线程持续物理步进 + 同步渲染所有相机。
- `send_action(ΔT)`：内部做 Result 计算（ADR-0006）+ 控制稳定性分层（ADR-0009）+ IK → 设 ctrl → 步进 → 返回关节角度
- `get_observation()`：从原子快照读取关节角度 + 图像（保证时间同步）
- `reset_reference()`：锁定各臂当前 TCP 位姿为 T_zero
- `recenter_to_pika(pika_rotations, pika_positions, align_spacing)`：re-center 的 Robot 侧编排——reset_reference + 朝向对齐 +（仅 full）y 间距对齐 + 清平滑（见 Re-center）
- `align_reference_orientations_to_pika` / `align_reference_spacing_to_pika` / `reset_smoothing`：re-center 的各子步骤
- `reset(duration_s)`：episode 间重置——smooth_home 类型按仿真频率插值归位到弯曲 home_qpos + 物体写回初始位姿

### Re-center (重锁中立位)
遥操运行中把"当前 pika 位姿 ↔ 当前机械臂位姿"重设为新中立位（ADR-0010）。**两种模式**：
- **orient（默认）**：重锁 T_begin + T_zero、朝向 snap 到 `r_adjust @ R_pika`、清平滑状态（绕开死区锁死）。**位置不变**——只同步末端 rx,ry,rz。
- **full**：在 orient 基础上额外把两臂 TCP y 间距对称匹配 pika 双手间距（会移动 y，便于夹爪间递物）。

Robot 侧由 `SimRobot.recenter_to_pika(align_spacing=...)` 编排，保证 reset_reference 先于对齐执行（对齐失败也至少重锁基准）。触发通道：ROS topic `/sim_teleop/recenter`（full）/ `/sim_teleop/recenter_orient`（orient，默认），stdin 回车映射到 orient（尽力而为）。`scripts/recenter.sh` 默认发 orient，`bash scripts/recenter.sh full` 发 full。

### 控制稳定性分层防御 (Control Stability Layers)
防 IK 发散冻结的六层独立防御（ADR-0009），任一层兜底都能避免"臂完全冻结"：弯曲 home 位（避 qpos0 奇异点）→ 接触排除复制（防相邻 link 网格穿透锁死关节）→ 工作空间钳制（`workspace_radius`，支持臂展百分比）→ 关节限位钳制 → IK 目标平滑 EMA（`target_smoothing_alpha`）→ 位置死区（`position_deadband`）。参数集中在 config 的 `robot` 段。

### 接触排除 (Contact Exclusions)
源 MJCF 的 `<exclude>`（排除相邻 link 自碰）由 `MjcfAssembler._build_contact_exclusions` 按每臂后缀复制到双臂模型。缺失会导致双臂模型中相邻 link 网格互相穿透，contact 产生阻力锁死关节（控制稳定性分层第 2 层）。

### R_adjust 标定 (R_adjust Calibration)
针对当前数据源（get_code 的 base_link）标定 R_adjust 的半自动流程（Issue 11）。`scripts/calibrate_r_adjust.py` 通过 3 个正交运动（前/左/上）捕获 base_link 增量，Gram-Schmidt 正交化算出把 base_link 前/左/上 → MuJoCo +x/+y/+z 的 R_adjust（[roll, pitch, yaw]）。`sim_teleop/calibration.write_r_adjust` 把结果写回 YAML（保留注释 + 备份 .bak）。基站不动则 R_adjust 稳定，无需每次重标。切数据源 = 换 base_link 朝向 = 必须重标。

### PikaSenseTeleoperator (Teleoperator)
主控端。从 PoseSource 获取位姿，计算增量 ΔT_pika，输出笛卡尔目标（机械臂无关）。

### IKSolver
逆运动学求解器抽象接口。可插拔设计。
- `DLSIKSolver`：Damped Least Squares（推荐默认）
- `MuJoCoMinimizeSolver`：MuJoCo minimize.py 最小二乘法
- 可扩展：厂商原生 IK、学习式 IK

### EventTrigger
Episode 控制触发器抽象。支持延迟和录制确认。
- `KeyboardEventTrigger`：LeRobot 原生键盘（默认）
- 未来：GestureEventTrigger, VoiceEventTrigger

### 分层场景 (Layered Scene)
程序化构建完整 MuJoCo 场景（MjSpec）：基础环境层（地面、桌面）+ 机械臂层（含双臂布局、TCP site、相机）+ 任务物体层（声明式配置）。

### 安全监控 (Safety Monitoring)
- 关节超限检测：可配置每关节安全范围，超限记录 WARNING 日志
- 物体穿透检测：MuJoCo 物理穿透记录 WARNING 日志
- ROS topic 健康监控：可配置频率检测

## LeRobot 架构术语

### Robot (Follower)
被控端抽象接口。核心方法：`connect()` → `get_observation()` / `send_action()` → `disconnect()`。

### Teleoperator (Leader)
主控端抽象接口。核心方法：`connect()` → `get_action()` → `disconnect()`。

### LeRobotDataset v3.0
磁盘布局：parquet 数据文件 + meta/info.json + 可选 mp4 视频。
action 特征为关节角度（float32, shape=(N,)）。
