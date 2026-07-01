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
│   └── adr/                          # 架构决策记录
│       ├── 0001-*.md ~ 0005-*.md
│
├── configs/                          # YAML 场景配置（用户可复制修改）
│   ├── jaka_dual_table.yaml          # JAKA 双臂 + 桌面 + 积木（验证用）
│   └── single_arm_example.yaml       # 单臂示例（后续）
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
├── cli.py                            # CLI 入口: sim-teleop-record, sim-teleop-teleoperate
│
├── robots/                           # SimRobot — LeRobot Robot 适配器
│   ├── __init__.py
│   ├── sim_robot.py                  # SimRobot 基类（后台线程交互、原子快照、send_action 内 IK）
│   └── config.py                     # SimRobotConfig (draccus dataclass, 含 arms/cameras/ik_solver/safety)
│
├── teleoperators/                    # PikaSenseTeleoperator — LeRobot Teleoperator 适配器
│   ├── __init__.py
│   ├── pika_teleop.py                # 增量式控制逻辑（ΔT 计算）
│   └── config.py                     # TeleopConfig
│
├── pose/                             # PoseSource 抽象层
│   ├── __init__.py
│   ├── base.py                       # PoseSource ABC: get_latest_pose, get_latest_gripper, connect, disconnect
│   ├── ros_source.py                 # ROSPoseSource (MVP): 订阅 4 个 ROS topic
│   ├── sdk_source.py                 # SDKPoseSource (后续): pika_sdk 直连
│   └── mock_source.py                # MockPoseSource: 测试用, 回放预录序列
│
├── ik/                               # IKSolver 抽象层
│   ├── __init__.py
│   ├── base.py                       # IKSolver ABC: solve(target_pos, target_quat, current_qpos) -> joint_angles
│   ├── dls.py                        # DLSIKSolver: Damped Least Squares (默认, mj_jacSite)
│   └── minimize_solver.py            # MuJoCoMinimizeSolver: minimize.py 最小二乘
│
├── scene/                            # 分层场景构建（MjSpec 程序化）
│   ├── __init__.py
│   ├── builder.py                    # 三层组装: base + arms + objects, 双臂 MJCF 自动合并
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
│   └── transforms.py                 # SE3 操作: xyzrpy↔mat, 增量控制公式, R_adjust
│
├── safety/                           # 安全约束
│   ├── __init__.py
│   ├── joint_limits.py               # 关节超限检测 + 日志（可配置阈值）
│   └── collision_monitor.py          # 物体穿透检测 + 日志
│
└── logging_config.py                 # 结构化日志: 文件+终端, 分级, 按模块过滤
```

## `tests/` 结构

```
tests/
├── __init__.py                      # 包标记, 使 from tests.helpers import ... 可用
├── conftest.py                       # pytest fixtures: MockPoseSource, MUJOCO_GL 设置
├── helpers.py                        # 共享辅助函数: make_model_with_cameras, TEST_ARM_XML
├── unit/                             # 单元测试（无硬件、无 ROS）
│   ├── test_transforms.py            # SE3 数学: 增量控制公式, R_adjust, 缩放
│   ├── test_ik_dls.py                # DLS solver: 已知位姿→关节角度验证
│   ├── test_scene_builder.py         # 场景组装: 双臂合并, 物体注入
│   ├── test_mjcf_assembler.py        # MJCF: actuator 注入, TCP site 创建
│   ├── test_camera_injector.py       # 相机: mount_type 预设, XML 注入
│   ├── test_camera_renderer.py       # 相机: 降频计算, should_render 纯逻辑
│   ├── test_event_trigger.py         # 触发: 延迟倒计时, 确认逻辑
│   ├── test_joint_limits.py          # 安全: 超限检测
│   └── test_collision_monitor.py     # 安全: 穿透检测
└── integration/                      # 集成测试（MockPoseSource, 无硬件）
    ├── test_sim_thread.py            # 后台线程: 快照同步, 帧率
    ├── test_sim_robot_cameras.py     # SimRobot 相机观测: EGL 渲染端到端
    ├── test_record_loop.py           # 完整录制流程: record→add_frame→save_episode
    └── test_cross_brand.py           # L3 验证: 同 mock 数据, 不同 MJCF 配置
└── assets/                          # 测试用 MJCF fixture
    └── test_arm_6dof.xml             # 6DOF 单臂测试模型
```

## 文件放置规则

| 文件类型 | 位置 | 版本控制 |
|----------|------|---------|
| Python 源码 | `src/sim_teleop/` | ✅ |
| 测试代码 | `tests/` | ✅ |
| 场景配置 YAML | `configs/` | ✅ |
| 设计文档 | `docs/` | ✅ |
| ADR | `docs/adr/` | ✅ |
| 机械臂 MJCF + mesh | `assets/` | ❌ gitignored（用户自行生成） |
| 第三方参考源码 | `reference/` | ❌ gitignored |
| 采集的数据 | `data/` | ❌ gitignored（运行时生成） |
| 日志 | `data/<dataset>/logs/` | ❌ gitignored（运行时生成） |
