# 世界系 delta_pos 增量公式（取代 ADR-0002 的平移部分）

## 背景

ADR-0002 沿数学边界把增量式控制拆分：Teleop 输出 `ΔT = inv(T_begin) * T_end`（SE(3) 相对变换），Robot 计算 `Result = T_zero * inv(R_adjust) * Scale(ΔT, s) * R_adjust`。其中 `ΔT` 的**平移分量**是 `inv(T_begin)*T_end` 的平移，即把人手位移旋进了 T_begin 局部坐标系。

硬件实测发现这条路径在双臂遥操中给出错误的方向感：T_begin 的朝向随握姿变化，同一个"向前推"在不同握姿下被旋进不同局部系，Robot 侧再经 R_adjust 旋回时方向不再稳定对齐。

## 决策

把 `ΔT` 的**平移分量改为世界系差值**，旋转分量保持相对旋转：

```python
# PikaSenseTeleoperator.get_action()（数据直通，无滤波）
delta_pos = T_end[:3, 3] - T_begin[:3, 3]          # 世界系平移差
delta_R   = compute_delta(T_begin, T_end)[:3, :3]   # 相对旋转（不变）
delta_quat = mat2quat(delta_R)
```

Robot 侧 `send_action` 的应用公式相应确定：

```python
adjusted_pos = r_adjust @ delta_pos                 # base_link → MuJoCo world 对齐
target_pos   = T_zero[:3, 3] + scale * adjusted_pos
adjusted_R   = r_adjust @ delta_R @ r_adjust.T
target_R     = T_zero[:3, :3] @ adjusted_R
```

关键点：平移在世界系做差、再由 R_adjust 一次性旋进 MuJoCo world，不再经过 T_begin 的局部旋转。旋转仍走相对旋转 `compute_delta(T_begin, T_end)`，因为旋转天然与参考系原点无关、相对旋转语义正确。

## 被拒绝的方案

- **沿用 inv(T_begin)*T_end 的平移**：方向随握姿漂移，实测双臂跟随方向不对。
- **在 Teleop 做位置 EMA / 旋转 SLERP 滤波**：早期版本试过（`position_filter_alpha`/`rotation_filter_alpha`），但滤波把人手意图和噪声混在一起调，反而难调。现采用数据直通 + 在 Robot 侧做 IK 目标平滑（见 ADR-0009），把"人手意图"和"机械臂稳定"分到两侧。这两个 filter_alpha 键已从配置/测试中清理。

## 后果

- `PikaSenseTeleoperator.get_action()` 现输出**数据直通**的 `{delta_pos(世界系), delta_quat(相对), gripper}`，不再做任何滤波。
- ADR-0002 记录的 `ΔT = inv(T_begin)*T_end`（平移部分）**被本 ADR 取代**；ADR-0002 的拆分原则（Teleop 输出机械臂无关增量、Robot 持有 T_zero/R_adjust/scale）仍然成立。
- `reset_reference()` 的语义不变：Teleop 重锁 T_begin、Robot 重锁 T_zero。
- "换追踪设备只需输出 ΔT" 仍成立，只是 ΔT 的平移分量约定改为世界系差值（设备侧提供绝对位姿即可算出）。

## 相关

- 取代：ADR-0002（仅平移部分）
- 配套：ADR-0009（IK 目标平滑，承担原滤波的稳定职责）
- 代码：`src/sim_teleop/teleoperators/pika_teleop.py:get_action`、`src/sim_teleop/robots/sim_robot.py:send_action`
