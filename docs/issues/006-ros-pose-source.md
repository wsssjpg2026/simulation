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

- [ ] `pose/ros_source.py`：ROSPoseSource 实现 PoseSource 接口
- [ ] 连接时初始化 rospy 节点，订阅四个 topic，启动后台回调更新缓存
- [ ] `get_latest_pose(side)` 返回 `(position[3], rotation[4])`，rotation 为 `[x,y,z,w]` 四元数
- [ ] `get_latest_gripper(side)` 返回夹爪 distance（米，范围 [0, ~0.098]）
- [ ] PikaSenseTeleoperator 切换为使用 ROSPoseSource（而非 MockPoseSource）时功能不变
- [ ] 测试 `tests/unit/test_event_trigger.py` 或新测试文件：Mock rospy 验证订阅和缓存更新逻辑
- [ ] 集成测试 `@pytest.mark.requires_ros`：需要真实 ROS master 和 topic publisher

## Blocked by

- Issue 2（Tracer bullet — PoseSource 接口和 PikaSenseTeleoperator 已定义）
