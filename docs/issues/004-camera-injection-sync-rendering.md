# Issue 4: 相机注入 + 同步渲染

## Parent

PRD: docs/prd.md

## What to build

添加三路相机的声明式配置、MJCF 注入和同步渲染。相机由 SimRobot 内部统一管理（ADR-0004），**不**作为独立 LeRobot Camera 实例。

1. **声明式相机配置**：YAML 中定义相机名、mount_type（wrist/fixed/custom）、目标 body 或世界坐标位置、宽高、fps
2. **MJCF 注入**：`cameras/injector.py` 将 camera 元素程序化注入 MjSpec。wrist 类型挂载到指定 body 的局部坐标系；fixed 类型挂载到 worldbody
3. **同步渲染**：`sim/renderer.py` 在 sim 线程内、物理步进后、同一个锁保护范围内渲染所有相机。get_observation() 从原子快照返回关节角度 + 图像——严格来自同一物理状态

## Acceptance criteria

- [ ] `cameras/injector.py`：根据 mount_type 将 camera 元素注入 MjSpec（wrist → body 子元素；fixed → worldbody 子元素）
- [ ] `sim/renderer.py`：统一渲染管理，在 sim 线程锁内渲染所有相机，渲染频率可独立于物理频率（按帧计数降频）
- [ ] SimRobot.observation_features 包含相机 shape tuple（如 `(480, 640, 3)`）
- [ ] SimRobot.get_observation() 返回的图像与关节角度来自同一 mj_step 后的状态
- [ ] 测试 `tests/unit/test_camera_injector.py`：验证生成的 MJCF 包含正确的 camera 元素（wrist 挂载到 body、fixed 挂载到 worldbody）
- [ ] 测试 `tests/integration/test_sim_thread.py`：验证快照中关节角度和图像的时间同步（同一 data 状态）
- [ ] SimRobot observation 中图像 key 为相机配置名（如 `left_wrist`, `right_wrist`, `external`）

## Blocked by

- Issue 3（场景构建 — SimRobot 需要用 MjSpec 加载场景）
