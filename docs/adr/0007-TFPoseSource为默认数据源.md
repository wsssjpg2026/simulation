# TFPoseSource（get_code 纯光学 /tf）为默认数据源

## 背景

最初（Issue 6）只实现 `ROSPoseSource`：订阅 `pika_double_locator` 发布的 `/pika_pose_l`、`/pika_pose_r`，它内部做 IMU 融合。硬件实测发现，当基站（lighthouse）几何受限（遮挡、基线短）时，IMU 融合会放大位姿噪声，表现为 yaw 跳变、坐标系在 rviz 中"抖"，遥操时臂跟着抽搐，且 `accurate=false` 频繁触发。

松灵同时提供 `get_code`（`pika_locator` 包）节点——纯光学追踪，无 IMU 融合，结果发布到 `/tf`（`base_link → LHR-序列号`）。实测在同样基站条件下坐标系稳定不跳。

## 决策

新增 `TFPoseSource`（`src/sim_teleop/pose/tf_source.py`），通过 tf2 Buffer 读 `parent_frame(base_link) → child_frame(tracker 序列号)` 变换取位姿；夹爪仍来自 `/gripper_{l|r}/data` topic（`data_msgs/Gripper`，由 `serial_gripper_imu` 发布）。**将 TFPoseSource 设为默认数据源**：

- `configs/jaka_dual_table.yaml` 默认 `pose_source.type: tf`
- `launch/pika_sim.launch` 默认 `profile=tf`（启动 get_code）
- `factory._build_pose_source`：type 缺省回退 "ros"，但 config 显式写 tf

child_frame 为 tracker 序列号（如 `LHR-AD79F9D0`），config 留空时从环境变量 `pika_L_code` / `pika_R_code` 解析（与 `pika_sim.launch` 同源）。

get_code 的 base_link 锚定在基站物理安装上，朝向与 MuJoCo 世界系无关，故 **R_adjust 必须针对 get_code 的 base_link 重新标定**（见 Issue 11 的 `scripts/calibrate_r_adjust.py`、ADR-0006）。

## 被拒绝的方案

- **继续默认 ROSPoseSource（IMU 融合）**：噪声大，实测不可用于稳定遥操。保留作回退/对比（`start_pika_sim.sh profile:=imu_fusion`）。
- **直接读 get_code 的某个 topic**：get_code 只发 /tf，无专用 pose topic，故用 tf2。

## 后果

- PoseSource 抽象仍是可插拔三实现：`TFPoseSource`（默认）、`ROSPoseSource`（回退）、`MockPoseSource`（测试）。`SDKPoseSource`（pika_sdk 直连）后续。
- 位姿质量监控从 ros_source 提取为独立的 `PoseMonitor`（`src/sim_teleop/pose/monitor.py`），ROS/TF 两种 PoseSource 共用，避免每实现重复监控逻辑。
- TF 瞬时中断（LookupException）时若有上一帧则返回上一帧，保持控制循环稳定；否则报错。
- R_adjust 标定成为必要步骤：切数据源 = 换 base_link 朝向 = 必须重标 R_adjust。

## 相关

- 代码：`src/sim_teleop/pose/tf_source.py`、`src/sim_teleop/pose/monitor.py`、`src/sim_teleop/factory.py`
- 配套：ADR-0006（世界系 delta_pos，依赖 R_adjust 把 base_link 旋进 world）、Issue 11（R_adjust 标定脚本）
