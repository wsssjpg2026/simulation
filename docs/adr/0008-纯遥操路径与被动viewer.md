# 纯遥操路径（不录制）与 MuJoCo 被动 viewer

## 背景

ADR-0005 定义了 `sim_record()` 录制主循环。但上线硬件后的实际工作流是：**先把遥操映射（方向、缩放、R_adjust、对齐）调对，再开始录数据**。录制路径会建数据集、占键盘 episode 控制、跑 EventTrigger 倒计时，不适合反复试错调映射。

同时需要在屏幕上实时看到 MuJoCo 中双臂跟随。MuJoCo 的 `viewer.launch_passive` 需要一个持续同步的渲染线程。

## 决策

新增独立 CLI 命令 `sim-teleop-teleoperate`（入口 `teleoperate_entry`），与 `sim-teleop-record` 并列：

- 不建数据集、不开键盘 EventTrigger（`record_dataset=False`、`use_keyboard=False`）
- 走独立的 `_teleop_loop`：先 `robot.reset()` 归位 → 按 fps 循环 `step → get_action → send_action`，直到 viewer 窗口关闭
- 集成 re-center 触发（见 ADR-0010）

**MuJoCo 被动 viewer 的线程安全设计**（`_ViewerContext`）：viewer 使用**独立的 `MjData`**（`_viewer_data`），而非 SimThread 正在步进的 `_data`。同步流程：`get_snapshot()`（锁内冻结 qpos/qvel 副本）→ 复制到 `_viewer_data` → `mj_forward` 重算 body/site 位置 → `viewer.sync()`。

`scripts/run_teleop.sh` 是 wrapper：清旧遥操日志 → `conda run --no-capture-output -n mujoco ...`。`--no-capture-output` 必须加，因为 `conda run` 默认不转发 stdin/stdout，会导致 re-center 回车收不到、日志不实时。

## 被拒绝的方案

- **复用 record 路径 + 加 --no-record 开关**：record 路径强耦合数据集 features/EventTrigger，关闭它们要在多处判空，比单独写一个轻量 loop 更乱。
- **viewer 直接用 SimThread 的 MjData**：`viewer.sync()` 内部的 `mj_copyDataVisual` 会因物理线程占用 mjData 栈而报错 "attempting to copy mjData while stack is in use"。必须用独立 MjData。
- **viewer 在 SimThread 内渲染**：SimThread 跑 500Hz 物理步进，塞入 30Hz 渲染会拖累物理；且 viewer 是 GUI 阻塞调用，不该进物理线程。

## 后果

- 两个 CLI 命令对应 pyproject.toml 两个 console_scripts：`sim-teleop-record`、`sim-teleop-teleoperate`。
- `_ViewerContext` 既是 viewer 容器，又是纯遥操 loop 的退出信号源（`is_running()`）。
- record 路径也可选挂 viewer（`--no-viewer` 关闭），但纯遥操路径无 viewer 就没有退出机制（靠 Ctrl+C）。
- 信号处理：`rospy.init_node()`（在 PoseSource.connect 内）会替换 SIGINT handler 导致 Ctrl+C 无法中断 `time.sleep()`，故 connect 后恢复默认 handler。

## 相关

- 代码：`src/sim_teleop/cli.py`（`teleoperate` / `_teleop_loop` / `_ViewerContext`）、`scripts/run_teleop.sh`
- 配套：ADR-0003（后台线程，viewer 读其快照）、ADR-0010（re-center 触发挂在 teleop loop）、Issue 11
