# Issue 1: 项目脚手架 + 测试基础设施

## Parent

PRD: docs/prd.md

## What to build

创建 `sim_teleop` Python 包的完整骨架结构，让后续每个 issue 不用从零搭建包结构。包括：所有子包的 `__init__.py`、`conftest.py`（含 MockPoseSource fixture）、以及验证 `pip install -e .` 和 `pytest` 能跑通的基础测试。

这是 prefactoring——为后续垂直切片铺路。

## Acceptance criteria

- [ ] `src/sim_teleop/` 下所有子包目录和 `__init__.py` 创建完成（robots/, teleoperators/, pose/, ik/, scene/, cameras/, events/, record/, sim/, math/, safety/）
- [ ] `pip install -e .` 在 conda mujoco 环境中成功
- [ ] `import sim_teleop` 不报错
- [ ] `tests/conftest.py` 包含 MockPoseSource fixture（实现 PoseSource 接口骨架，回放预录位姿序列）
- [ ] `tests/unit/` 下至少有一个冒烟测试验证 pytest 能运行
- [ ] CLI 入口 `sim-teleop-record` 和 `sim-teleop-teleoperate` 注册成功（`pyproject.toml` 中的 entry point）
- [ ] `pytest tests/` 零失败退出
- [ ] PoseSource ABC 定义在 `pose/base.py`，接口：`connect()`, `disconnect()`, `get_latest_pose() -> (position[3], rotation[4])`, `get_latest_gripper() -> float`
- [ ] MockPoseSource 实现 PoseSource，接受一个预录轨迹列表，按帧返回

## Blocked by

None - can start immediately
