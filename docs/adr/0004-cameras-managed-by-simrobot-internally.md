# 相机在 SimRobot 内部统一渲染

## 背景

数据采集需要三个相机：左右腕部相机 + 一个外部相机。LeRobot 的标准模式是每个相机作为独立的 `Camera` 实例（OpenCVCamera / ZMQCamera 等），由 Robot 在 `get_observation()` 中分别调用 `cam.read_latest()` 读取。

MuJoCo offscreen 渲染器可以包装为 `Camera` 接口（实现 `connect/read_latest/disconnect`）。但 MuJoCo 渲染必须访问 `mjData` 对象——而 `mjData` 在 sim 线程中以 500Hz 被更新。

## 决策

相机渲染由 SimRobot 内部统一管理，**不**作为独立 `Camera` 实例。渲染在 sim 线程内、物理步进之后、同一个锁保护范围内执行。`get_observation()` 从原子快照中同时返回关节角度和所有相机图像——它们严格来自同一次 `mj_step` 后的状态。

```python
# sim 线程内部，同一个锁内
mujoco.mj_step(model, data)          # 物理步进到状态 N
for cam in cameras:
    images[cam] = renderer.render(data, cam_id)  # 在状态 N 下渲染
snapshot = {qpos: data.qpos.copy(), images: images}  # 原子快照
```

## 被拒绝的方案

- **MuJocoCamera 独立 Camera 实例**：每个相机独立线程渲染，各自调用 `renderer.render(data)`。问题：即使加锁，相机线程和 sim 线程的渲染频率独立，关节角度快照和图像快照的时刻永远无法精确对齐。`get_observation()` 可能读到 step 15 的关节角度和 step 12 的图像——它们来自不同的物理状态。**这是不可接受的数据质量问题**：训练数据中"看到的画面"和"关节位置"不匹配会导致策略学习失败。

## 后果

- 破坏了 LeRobot 的 Camera 抽象模式——SimRobot 不使用 `make_cameras_from_configs()`，相机不在 `self.cameras` 字典中。`observation_features` 中相机的 shape tuple 由配置直接定义，不从 Camera 实例读取。
- 相机 `<camera>` 元素由框架程序化注入 MJCF（基于声明式 YAML 配置），用户无需手写 XML。
- 渲染频率可独立于物理频率（如物理 500Hz、渲染 30fps），通过在 sim 线程中按帧计数降频实现。
- 三个相机之间的图像也严格时间同步（都渲染自同一个 `data` 状态）。
