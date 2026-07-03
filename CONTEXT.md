# 领域术语表 (Glossary)

## Pika Sense 遥操核心术语

### 6D Pose
Pika Sense 输出的六自由度位姿数据（xyz 位置 + 旋转），以 `geometry_msgs/PoseStamped` 发布。
坐标系：x 轴朝前，y 轴朝左，z 轴朝上。位于夹爪中心。

### 增量式控制 (Incremental Control)
Pika 遥操的核心策略。不直接使用 Pika 的绝对位姿，而是计算相对增量后应用到机械臂初始位姿上。
核心公式（数学拆解后）：`Result = T_zero * inv(R_adjust) * Scale(ΔT_pika, s) * R_adjust`
- `ΔT_pika = inv(T_begin_pika) * T_end_pika`：人手相对运动（Teleoperator 计算）
- `T_zero`：机械臂末端初始位姿（SimRobot 通过 FK 获取）
- `R_adjust`：Pika 坐标系 → 机械臂末端坐标系的对齐旋转（Robot 配置）
- `s`：运动缩放因子（默认 1.0）
- `Result`：机械臂当前应达到的目标笛卡尔位姿

### 坐标系对齐 (Coordinate Alignment)
通过一个调整矩阵 R_adjust，将 Pika Sense 坐标系 (x前/y左/z上) 旋转到与机械臂末端坐标系一致。

### pika_sdk (agx-pypika)
松灵提供的纯 Python SDK（无 ROS 依赖）。直连 USB 串口 + pysurvive 库获取位姿。
- `Sense.get_pose(device_name)` → `PoseData(position=[x,y,z], rotation=[x,y,z,w])`
- `Gripper.get_gripper_distance()` → mm
- 参考: `reference/pika_sdk/`

## sim_teleop 框架架构术语

### PoseSource
位姿数据源抽象接口。可插拔设计，支持 pika_sdk 直连和 ROS topic 两种数据通路。
- `ROSPoseSource`：订阅 ROS topic（/pika_pose_l/r + /gripper_l/r/data）— pika_double_locator（含 IMU 融合，噪声大）
- `TFPoseSource`：读 ROS /tf（base_link→tracker 序列号）+ /gripper_l/r/data — get_code 纯光学追踪（无 IMU 融合，稳定），**推荐默认**
- `SDKPoseSource`：pika_sdk 直连（pysurvive + pyserial，零 ROS 依赖）— 后续
- `MockPoseSource`：测试用，回放预录位姿序列
- 统一接口：`get_latest_pose() -> (position[3], rotation[4])`, `get_latest_gripper() -> float`

### SimRobot (Robot)
MuJoCo 仿真被控端。后台线程持续物理步进 + 同步渲染所有相机。
- `send_action(ΔT_pika)`：内部做 Result 计算 + IK → 设 ctrl → 步进 → 返回关节角度
- `get_observation()`：从原子快照读取关节角度 + 图像（保证时间同步）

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
