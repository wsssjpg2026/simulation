# Issue 3: 场景构建 + MJCF 增强

## Parent

PRD: docs/prd.md

## What to build

用 MjSpec 程序化构建 MuJoCo 场景，替换 Issue 2 中的内置模型加载。用户只需提供一个单臂 MJCF 路径，框架自动：

1. **三层场景组装**：基础环境层（地面、灯光）+ 机械臂层 + 任务物体层
2. **双臂自动合并**：从单臂 MJCF 生成双臂场景（两臂放在配置的基座位置）
3. **TCP site 自动创建**：在用户指定的末端 body 上程序化添加 site（IK 在此 site 上算 Jacobian）
4. **Position actuator 自动注入**：检查 MJCF 是否有 position actuator，若无则用默认 kp/kv 注入

SimRobot.connect() 改为从 YAML 场景配置 + 用户 MJCF 路径加载，而非加载内置模型。

## Acceptance criteria

- [x] `scene/builder.py`：MjSpec 程序化组装三层场景（base + arms + objects）
- [x] `scene/objects.py`：声明式物体定义（type/size/pos/color/friction）
- [x] `robots/mjcf_assembler.py`：双臂 MJCF 自动合并（单臂 → 双臂场景，左右基座位置由配置决定）
- [x] TCP site 在指定末端 body 上自动创建（用户只需提供 body 名）
- [x] Position actuator 自动注入（若 MJCF 缺失则用默认 kp/kv）
- [x] SimRobot.connect() 从 YAML + MJCF 路径加载场景
- [x] SimRobot.config 接受 arms 配置（每臂：joints 列表、ee_body、gripper_joint）
- [x] 测试 `tests/unit/test_scene_builder.py`：验证生成的 MJCF 包含双臂 body、TCP site、actuator
- [x] 测试 `tests/unit/test_mjcf_assembler.py`：验证双臂布局正确、actuator 数量正确

## Blocked by

- Issue 2（Tracer bullet — SimRobot 基础）
