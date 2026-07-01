# Issue 6: ROSPoseSource

## Parent

PRD: docs/prd.md

## What to build

实现 PoseSource 的 ROS 通路——订阅 Pika Sense 发布的 ROS topic，获取真实遥操位姿和夹爪数据。

订阅四个 topic：
- `/pika_pose_l`、`/pika_pose_r`（`geometry_msgs/PoseStamped`）→ 左右手 6DOF 位姿
- `/gripper_l/data`、`/gripper_r/data`（`data_msgs/Gripper`）→ 左右手夹爪 distance（米）

后台线程持续更新最新位姿缓存，`get_latest_pose()` 和 `get_latest_gripper()` 非阻塞返回缓存值。连接时校验 topic 是否存在。

需标记 `@pytest.mark.requires_ros` 的测试——这些测试需要运行中的 roscore 和发布节点，CI 中可跳过。

## Acceptance criteria

- [x] `pose/ros_source.py`：ROSPoseSource 实现 PoseSource 接口
- [x] 连接时初始化 rospy 节点，订阅四个 topic，启动后台回调更新缓存（注：每个实例订阅单侧 2 个 topic，双臂场景创建两个实例）
- [x] `get_latest_pose(side)` 返回 `(position[3], rotation[4])`（注：side 在构造时指定而非方法参数，保持与基类 PoseSource 接口一致；rotation 格式 [w,x,y,z]，回调中从 ROS [x,y,z,w] 转换）
- [x] `get_latest_gripper(side)` 返回夹爪开合度（归一化 [0.0, 1.0]，0.0=闭合 1.0=张开；ROS 原始米值 [0, ~0.098] 在回调中经 gripper_max_distance 归一化，与基类 PoseSource 契约一致）
- [x] PikaSenseTeleoperator 切换为使用 ROSPoseSource（而非 MockPoseSource）时功能不变（test_teleoperator_works_with_ros_source 验证）
- [x] 测试 `tests/unit/test_ros_source.py`：Mock rospy 验证订阅和缓存更新逻辑（34 个单元测试）
- [x] 集成测试 `@pytest.mark.requires_ros`：需要真实 ROS master 和 topic publisher

## Blocked by

- Issue 2（Tracer bullet — PoseSource 接口和 PikaSenseTeleoperator 已定义）
