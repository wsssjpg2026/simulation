# 文件夹结构规范

## 顶层结构

```
simulation/
├── pyproject.toml                    # 包定义 + 依赖 + CLI 入口
├── AGENTS.md                         # AI 助手上下文（环境信息、工具链）
├── CONTEXT.md                        # 领域术语表（纯术语，无实现细节）
├── README.md                         # 项目介绍、安装、快速上手
├── .gitignore
│
├── docs/                             # 项目文档
│   ├── design.md                     # 设计文档（目标、指标、架构、数据流）
│   ├── project-structure.md          # 本文件
│   ├── prd.md                        # PRD
│   ├── issues/                       # Issue 列表（001~011）
│   ├── agents/                       # Matt Pocock skills 配置
│   └── adr/                          # 架构决策记录
│       ├── 0001-*.md ~ 0010-*.md
│
├── configs/                          # YAML 场景配置（用户可复制修改）
│   ├── jaka_dual_table.yaml          # JAKA 双臂 + 桌面 + 积木（验证用）
│   └── single_arm_example.yaml       # 单臂示例（后续）
│
├── launch/                           # ROS launch（Pika Sense bring-up）
│   └── pika_sim.launch               # profile=tf(默认 get_code)/imu_fusion 双数据源
│
├── scripts/                          # 运行/标定 wrapper（bash + python）
│   ├── run_teleop.sh                 # 遥操 wrapper（纯遥操 / record）
│   ├── start_pika_sim.sh             # 启动 Pika Sense 位姿+夹爪（不含相机）
│   ├── recenter.sh                 # 发 /sim_teleop/recenter[_orient] 重锁中立位（默认仅姿态）
│   └── calibrate_r_adjust.py         # R_adjust 标定（3 正交运动 → 写回 config）
│
├── assets/                           # 机械臂 MJCF 模型（用户预生成, gitignored）
│   └── jaka_zu12/
│       ├── robot.xml                 # urdf-to-mjcf 输出
│       └── meshes/
│
├── src/
│   └── sim_teleop/                   # 主包
│       ├── ...
│
├── tests/                            # TDD 测试套件
│   ├── conftest.py
│   ├── unit/
│   └── integration/
│
└── reference/                        # 第三方源码（gitignored, 临时参考）
    ├── lerobot/
    ├── mujoco/
    ├── pika_sdk/
    └── urdf-to-mjcf/
```

## `src/sim_teleop/` 子包职责

```
src/sim_teleop/
├── __init__.py
├── cli.py                            # CLI 入口: sim-teleop-record / sim-teleop-teleoperate
├── factory.py                        # 组件工厂: 配置 → SimRobot/Teleop/Dataset/Trigger
├── calibration.py                    # write_r_adjust: 标定结果写回 YAML（保留注释+.bak）
├── logging_config.py                 # 结构化日志: 文件+终端, 分级, 按模块过滤
│
├── robots/                           # SimRobot — LeRobot Robot 适配器
│   ├── __init__.py
│   ├── sim_robot.py                  # SimRobot: 后台线程交互、原子快照、send_action 内 IK + 控制稳定性分层 + re-center 对齐
│   ├── config.py                     # SimRobotConfig (draccus dataclass, 含 arms/cameras/ik_solver/safety/smoothing/reset)
│   └── mjcf_assembler.py             # MjcfAssembler: 单臂→双臂合并 + TCP site + actuator 注入 + 接触排除复制
│
├── teleoperators/                    # PikaSenseTeleoperator — LeRobot Teleoperator 适配器
│   ├── __init__.py
│   ├── pika_teleop.py                # 数据直通: 世界系 delta_pos + 相对旋转（ADR-0006）
│   └── multi_hand.py                 # MultiHandTeleoperator: 双手组合适配器
│
├── pose/                             # PoseSource 抽象层
│   ├── __init__.py
│   ├── base.py                       # PoseSource ABC: get_latest_pose, get_latest_gripper, connect, disconnect
│   ├── tf_source.py                  # TFPoseSource (默认, ADR-0007): 读 get_code 的 /tf + 夹爪 topic
│   ├── ros_source.py                 # ROSPoseSource (回退): 订阅 pika_double_locator 的 4 个 topic
│   ├── monitor.py                    # PoseMonitor: 数据源无关的位姿质量监控（跳变/accurate 汇总）
│   ├── mock_source.py                # MockPoseSource: 测试用, 回放预录序列
│   └── sdk_source.py                 # SDKPoseSource (后续): pika_sdk 直连
│
├── ik/                               # IKSolver 抽象层
│   ├── __init__.py
│   ├── base.py                       # IKSolver ABC: solve(target_pos, target_quat, current_qpos) -> joint_angles
│   ├── dls.py                        # DLSIKSolver: Damped Least Squares (默认, mj_jacSite)
│   └── minimize_solver.py            # MuJoCoMinimizeSolver: minimize.py 最小二乘
│
├── scene/                            # 分层场景构建（MjSpec 程序化）
│   ├── __init__.py
│   ├── builder.py                    # 三层组装: base + arms + objects, 调 MjcfAssembler
│   └── objects.py                    # 声明式物体定义 (box/sphere/cylinder/mesh)
│
├── cameras/                          # 相机声明式配置 + MJCF 注入
│   ├── __init__.py
│   └── injector.py                   # camera 元素注入到 MjSpec (mount_type: wrist/fixed/custom)
│
├── events/                           # EventTrigger 抽象层
│   ├── __init__.py
│   ├── base.py                       # EventTrigger ABC: poll -> start/end/stop/None, 延迟+确认
│   ├── keyboard_trigger.py           # KeyboardEventTrigger: 包装 LeRobot 原生键盘监听
│   └── mock_trigger.py               # MockEventTrigger: 测试用, 回放预录事件序列
│
├── record/                           # 自定义 record_loop
│   ├── __init__.py
│   └── record_loop.py                # sim_record(): 存储 send_action() 返回值 (ADR-0001, ADR-0005)
│
├── sim/                              # MuJoCo 仿真核心
│   ├── __init__.py
│   ├── sim_thread.py                 # 后台线程: 500Hz mj_step + 原子快照 (ADR-0003)
│   └── renderer.py                   # 统一相机渲染: 同一 data 状态下渲染所有相机 (ADR-0004)
│
├── math/                             # 坐标变换工具
│   ├── __init__.py
│   └── transforms.py                 # SE3 操作: xyzrpy↔mat, compute_delta, R_adjust
│
└── safety/                           # 安全约束
    ├── __init__.py
    ├── joint_limits.py               # 关节超限检测 + 日志（可配置阈值）
    └── collision_monitor.py          # 物体穿透检测 + 日志
```

## `tests/` 结构

```
tests/
├── __init__.py                       # 包标记, 使 from tests.helpers import ... 可用
├── conftest.py                       # pytest fixtures: MockPoseSource, MUJOCO_GL 设置
├── helpers.py                        # 共享辅助函数: make_model_with_cameras, TEST_ARM_XML
├── ros_utils.py                      # ROS 测试辅助（需 ROS 时跳过逻辑）
├── unit/                             # 单元测试（无硬件、无 ROS）
│   ├── test_transforms.py            # SE3 数学: compute_delta, R_adjust, 缩放
│   ├── test_r_adjust_mapping.py      # R_adjust 坐标映射方向（合成值测属性）
│   ├── test_config_r_adjust.py       # config r_adjust 结构不变量（与标定值无关）
│   ├── test_calibration.py           # write_r_adjust: 注释保留 / .bak
│   ├── test_ik_dls.py                # DLS solver: 已知位姿→关节角度验证
│   ├── test_scene_builder.py         # 场景组装: 双臂合并, 物体注入
│   ├── test_scene_objects.py         # 声明式物体
│   ├── test_mjcf_assembler.py        # MJCF: actuator 注入, TCP site
│   ├── test_contact_exclusions.py    # 接触排除复制（ADR-0009 第 2 层）
│   ├── test_camera_injector.py       # 相机: mount_type 预设, XML 注入
│   ├── test_camera_renderer.py       # 相机: 降频计算, should_render 纯逻辑
│   ├── test_event_trigger.py         # 触发: 延迟倒计时, 确认逻辑
│   ├── test_joint_limits.py          # 安全: 超限检测
│   ├── test_collision_monitor.py     # 安全: 穿透检测
│   ├── test_safety_config.py         # 安全配置解析
│   ├── test_large_delta_safety.py    # 工作空间钳制 + 关节限位钳制（ADR-0009）
│   ├── test_target_smoothing.py      # EMA 平滑 + 死区（ADR-0009）
│   ├── test_reset_before_teleop.py   # 归位后再遥操（home_qpos 避奇异点）
│   ├── test_reset_and_world_delta.py # 重置 + 世界系 delta（ADR-0006）
│   ├── test_recenter_align.py        # re-center 朝向 snap + TCP y 间距（ADR-0010）
│   ├── test_viewer_data_isolation.py # viewer 独立 MjData（ADR-0008）
│   ├── test_tf_source.py             # TFPoseSource（ADR-0007）
│   ├── test_ros_source.py            # ROSPoseSource
│   ├── test_ros_freq_monitor.py      # ROS 频率监控
│   ├── test_mock_source.py           # MockPoseSource
│   ├── test_pose_source.py           # PoseSource 通用
│   ├── test_pika_teleop.py           # PikaSenseTeleoperator
│   ├── test_multi_hand_teleop.py     # MultiHandTeleoperator
│   ├── test_sim_robot.py             # SimRobot
│   ├── test_factory.py               # 工厂: 配置→组件
│   ├── test_cli.py                   # CLI 解析/派发
│   ├── test_record_loop_utils.py     # record_loop 工具
│   ├── test_build_features.py        # features dict 构建
│   ├── test_logging_config.py        # 日志配置
│   ├── test_conftest.py              # conftest fixtures 自测
│   └── test_smoke.py                 # import 冒烟
├── integration/                      # 集成测试（MockPoseSource, 无硬件）
│   ├── test_sim_thread.py            # 后台线程: 快照同步, 帧率
│   ├── test_sim_robot_cameras.py     # SimRobot 相机观测: EGL 渲染端到端
│   ├── test_record_loop.py           # 完整录制流程: record→add_frame→save_episode
│   ├── test_safety_integration.py    # 安全监控集成
│   ├── test_jaka_layout.py           # JAKA 双臂布局（接触排除等）
│   ├── test_jaka_validation.py       # JAKA L1 验证（Issue 009）
│   ├── test_pika_live.py             # Pika 真机集成（需硬件, topic-aware skip）
│   └── test_ros_source_ros.py        # ROSPoseSource 真机（需 ROS）
└── assets/                           # 测试用 MJCF fixture
    └── test_arm_6dof.xml             # 6DOF 单臂测试模型
```

## 文件放置规则

| 文件类型 | 位置 | 版本控制 |
|----------|------|---------|
| Python 源码 | `src/sim_teleop/` | ✅ |
| 测试代码 | `tests/` | ✅ |
| 场景配置 YAML | `configs/` | ✅ |
| 运行/标定脚本 | `scripts/` | ✅ |
| ROS launch | `launch/` | ✅ |
| 设计文档 | `docs/` | ✅ |
| ADR | `docs/adr/` | ✅ |
| Issue | `docs/issues/` | ✅ |
| 机械臂 MJCF + mesh | `assets/` | ❌ gitignored（用户自行生成） |
| 第三方参考源码 | `reference/` | ❌ gitignored |
| 采集的数据 | `data/` | ❌ gitignored（运行时生成） |
| 日志 | `data/<dataset>/logs/` | ❌ gitignored（运行时生成） |
