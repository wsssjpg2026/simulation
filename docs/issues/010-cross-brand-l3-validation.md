# Issue 10: 跨品牌验证（L3）

## Parent

PRD: docs/prd.md

## What to build

验证框架的核心价值主张——"切换机械臂品牌时只需改 YAML 配置"。用同一个 Pika 设备，切换到另一个品牌的机械臂 MJCF，仅修改配置文件即可采集数据。

选择第二个验证机械臂（如 MuJoCo 内置模型、SO-100 URDF、或用户已有的其他品牌 URDF）。编写该品牌的场景配置 YAML，用同一套 Pika 设备和同一条 CLI 命令运行数据采集。

## Acceptance criteria

- [ ] 选择并准备第二个机械臂品牌的 MJCF（通过 urdf-to-mjcf 转换）
- [ ] 编写该品牌的场景配置 YAML（`configs/<brand>_example.yaml`）
- [ ] 配置中仅修改：MJCF 路径、关节名、末端 body、夹爪关节、R_adjust、motion_scale
- [ ] PikaSenseTeleoperator 代码无任何修改（证明机械臂无关性）
- [ ] `sim-teleop-record --robot.scene_path=configs/<brand>_example.yaml` 启动成功
- [ ] MuJoCo viewer 中新品牌机械臂跟随 Pika 运动
- [ ] 数据集 action 维度正确（= 新机械臂关节数 × 臂数）
- [ ] 集成测试 `tests/integration/test_cross_brand.py`：同一 MockPoseSource 配合两个不同 MJCF 配置，验证 action shape 正确变化
- [ ] 验证报告对比 L1 和 L3 两次运行，强调"仅改配置"的工作量

## Blocked by

- Issue 9（JAKA L1 验证 — 框架已端到端验证可用）
