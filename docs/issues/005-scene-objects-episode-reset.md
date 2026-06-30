# Issue 5: 场景物体 + Episode 重置

## Parent

PRD: docs/prd.md

## What to build

添加任务物体（桌面、积木等）的声明式配置和场景内放置，以及 episode 间的完整重置策略。

1. **声明式物体**：YAML 中定义 box/sphere/cylinder/mesh 物体（name/type/size/pos/color/friction），框架程序化添加到 MuJoCo 场景
2. **桌面**：声明式配置桌面尺寸和位置
3. **Episode 重置**：sim_record() 在 episode 之间执行重置——机械臂用 PD 控制平滑归位到 home_qpos（duration_s 内完成），物体回到 YAML 配置的初始位置和零速度

## Acceptance criteria

- [ ] `scene/objects.py` 支持完整声明式物体定义（box/sphere/cylinder + mesh 文件路径）
- [ ] `scene/builder.py` 将物体层添加到场景中（第三层）
- [ ] SimRobot 支持 reset 方法：机械臂平滑归位（PD 控制，duration_s 内执行）+ 物体位置/速度重置
- [ ] sim_record() 在 episode 之间调用 reset（不录制 reset 阶段）
- [ ] 测试 `tests/unit/test_scene_builder.py` 增加物体放置验证（数量、位置、类型）
- [ ] 测试 `tests/integration/test_record_loop.py` 增加多 episode 测试：验证 episode 间物体重置

## Blocked by

- Issue 4（相机注入 — sim_record 已有基础录制循环）
