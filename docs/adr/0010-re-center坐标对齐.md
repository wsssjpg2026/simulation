# Re-center 坐标对齐（重锁中立位 + 朝向 snap + TCP y 间距）

## 背景

增量式控制（ADR-0002/0006）以 `T_begin`（pika）和 `T_zero`（机械臂 TCP）为中立基准。遥操中用户常需要"换个握姿重新开始"——把当前 pika 位姿和当前机械臂位姿重设为新中立位。单纯重锁 T_begin/T_zero 后，仍有两个体验问题：

1. **朝向不对齐**：重锁后臂朝向保持原 T_zero 朝向，与 pika 当前握姿朝向不一致，后续相对旋转从此处叠加，臂与手"扭着"。
2. **双臂间距不对**：home 位默认两臂 TCP y 间距约 0.6m，比人双手实际间距宽，夹爪间无法递物。

此外有一个隐藏陷阱：ADR-0009 的死区在"`‖delta_pos‖ < deadband` 且 `smoothed_qpos` 非空"时直接复用上一帧目标。re-center 改了 T_zero 后 pika 通常静止（delta≈0），死区会把臂锁在旧目标、新 T_zero 不生效，表现是"re-center 没反应"。

## 决策

Re-center 一次触发做四件事（`_teleop_loop` 内 consume 后）：

1. **重锁基准**：`teleop.reset_reference()`（重锁 T_begin 于当前 pika 位姿）+ `robot.reset_reference()`（重锁各臂 T_zero 于当前 TCP 位姿）。
2. **朝向 snap**：`align_reference_orientations_to_pika(pika_rotations)`——把各臂 `T_zero.R` 覆盖为 `r_adjust @ R_pika`。R_pika 是 tracker 在 base_link 中的朝向，r_adjust 把 base_link 旋进 MuJoCo world，故 `r_adjust @ R_pika` = tracker 在 MuJoCo 中的朝向。snap 后 `target_R = T_zero.R`（delta=I），臂 IK 到该朝向，肉眼与 pika 对齐。
3. **TCP y 间距对称匹配**：`align_reference_spacing_to_pika(pika_positions)`——pika 间距向量 (right−left) 经 r_adjust 映射后取 y 分量 d，左臂 `T_zero.y = +d/2`、右臂 `T_zero.y = −d/2`（x/z 保持）。两夹爪跨距缩到双手间距，便于夹爪间递物。
4. **清平滑状态**：`reset_smoothing()`——置各臂 `smoothed_qpos = None`，下一帧强制走 IK 重算到新 T_zero，绕开死区锁死。

触发通道：`_RecenterTrigger` 提供 ROS topic `/sim_teleop/recenter`（`std_msgs/Empty`，稳定，推荐）+ stdin 回车（尽力而为：`conda run` 不分配 PTY，回车未必送达；stdin EOF 时监听线程自动退出不影响遥操）。`scripts/recenter.sh` 发该 topic。

## 被拒绝的方案

- **只重锁 T_begin/T_zero，不对齐**：朝向/间距体验差，用户每次都要手动摆正。
- **对齐后不清平滑状态**：死区锁死旧目标，新 T_zero 不生效（实测"re-center 没反应"的根因）。
- **只靠 stdin 回车触发**：`conda run` 默认不转发 stdin，回车收不到。ROS topic 是稳定通道。

## 后果

- Re-center 是**幂等**的：多次触发结果一致（都重锁到当前位姿）。可在任意时刻调用。
- 朝向 snap 假设两臂 r_adjust 相同（共用 base_link）；间距对齐要求双臂（`left`+`right` 都在），单臂场景跳过间距对齐。
- 对齐失败（如 get_latest_poses 不可用）时仅重锁基准，记 WARNING，不中断遥操。
- 重锁基准的语义与 ADR-0002/0006 的 `reset_reference()` 一致，只是 re-center 额外做了对齐 + 清平滑。

## 相关

- 代码：`src/sim_teleop/cli.py:_RecenterTrigger`/`_teleop_loop`、`src/sim_teleop/robots/sim_robot.py:align_reference_*`/`reset_smoothing`、`scripts/recenter.sh`
- 配套：ADR-0006（世界系 delta，re-center 重锁 T_begin/T_zero）、ADR-0009（清平滑绕开死区）、ADR-0008（re-center 挂在纯遥操 loop）、Issue 11
