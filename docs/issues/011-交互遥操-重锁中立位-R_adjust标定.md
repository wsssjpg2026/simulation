# Issue 11: 交互遥操（不录制）+ Re-center 重锁中立位 + R_adjust 标定

## Parent

PRD: docs/prd.md

## What to build

在 Issue 009 的数据采集管线之外，补齐"先把遥操映射调对、再开始录数据"所需的三块能力：

1. **纯遥操路径（不录制）**：新增 `sim-teleop-teleoperate` CLI 命令，启动 MuJoCo 被动 viewer 实时观察双臂跟随，但不写数据集、不占用键盘 episode 控制。用于上线硬件后先把方向/缩放/对齐调对，再切到 `record` 采集。详见 ADR-0008。
2. **Re-center 重锁中立位**：遥操运行中随时把"当前 pika 位姿 ↔ 当前机械臂位姿"重设为新中立位（重新锁定 T_begin + T_zero）。触发通道为 ROS topic `/sim_teleop/recenter`（`std_msgs/Empty`），stdin 回车作尽力而为的回退。重锁时额外做坐标对齐——臂朝向 snap 到 `r_adjust @ R_pika`、两臂 TCP y 间距对称匹配 pika 双手间距。详见 ADR-0010。
3. **R_adjust 标定**：`scripts/calibrate_r_adjust.py` 通过 3 个正交运动捕获 get_code 的 base_link 增量，Gram-Schmidt 正交化算出 `r_adjust`（[roll, pitch, yaw]），并自动写回 YAML（保留注释、备份 `.bak`）。`sim_teleop/calibration.py` 提供 `write_r_adjust` 接缝。

## Acceptance criteria

- [x] `sim-teleop-teleoperate --robot.scene_path=configs/jaka_dual_table.yaml` 启动后 viewer 实时跟随，关闭 viewer 窗口即退出
- [x] `scripts/run_teleop.sh`（纯遥操）/ `scripts/run_teleop.sh record`（录制）wrapper 可用
- [x] MuJoCo 被动 viewer 用独立 `MjData` 渲染，不触发 `mj_copyDataVisual` "stack in use" 崩溃
- [x] `rostopic pub /sim_teleop/recenter std_msgs/Empty --once` 触发重锁 T_begin + T_zero
- [x] Re-center 后臂朝向 = `r_adjust @ R_pika`，两臂 TCP y 间距对称匹配 pika 双手间距
- [x] Re-center 后清除平滑状态（否则死区锁住旧目标，新 T_zero 不生效）
- [x] `scripts/calibrate_r_adjust.py` 跑通 3 个正交运动 → 输出 r_adjust + round-trip 校验 + 写回 config
- [x] `sim_teleop/calibration.write_r_adjust` 保留 YAML 注释、备份 `.bak`
- [x] 测试覆盖：
  - `tests/unit/test_recenter_align.py`（朝向 + 间距对齐）
  - `tests/unit/test_reset_before_teleop.py`（归位后再遥操）
  - `tests/unit/test_reset_and_world_delta.py`（重置 + 世界系 delta）
  - `tests/unit/test_viewer_data_isolation.py`（viewer 独立 MjData）
  - `tests/unit/test_calibration.py`（write_r_adjust 注释保留 / .bak）
  - `tests/unit/test_r_adjust_mapping.py`（坐标映射方向，合成值测属性）
  - `tests/unit/test_config_r_adjust.py`（config r_adjust 结构不变量，与标定值无关）

## Validation Report（硬件已验证）

本 issue 的三块能力均在真实 Pika Sense + ROS get_code + JAKA 双臂仿真上跑通，是 Issue 009 硬件验证过程中为"调对映射"逐步沉淀的工具。代表提交：

- `f1dc15b` 加 MuJoCo 被动 viewer 到 teleoperate 路径
- `0bc5740` viewer 线程安全（独立 MjData 防 mj_copyDataVisual 崩溃）
- `6e3249c` / `c59f649` 归位到弯曲 home（避免 qpos0 奇异点 IK 发散）
- `3cab625` IK 目标平滑 + 死区消除抖动
- `02217c8` R_adjust 坐标对齐 + 旋转遥操
- `ad91b69` TFPoseSource（get_code）替代噪声大的 IMU 融合通路
- `88033d4` / `1a9db44` / `02e3e82` re-center 触发 + 朝向 snap + TCP y 间距
- `7db8030` / `1fb47a7` R_adjust 标定 + 自动写回 config

## 新增代码

| 文件 | 说明 |
|------|------|
| `src/sim_teleop/cli.py` (改) | `teleoperate()` 命令 + `_teleop_loop` + `_ViewerContext` + `_RecenterTrigger` |
| `src/sim_teleop/calibration.py` (新) | `write_r_adjust`：把标定结果写回 YAML（保留注释 + .bak） |
| `scripts/calibrate_r_adjust.py` (新) | 3 正交运动 → Gram-Schmidt → r_adjust + 写回 config |
| `scripts/run_teleop.sh` (新) | 遥操 wrapper（清旧日志 → conda run --no-capture-output） |
| `scripts/recenter.sh` (新) | 发 `/sim_teleop/recenter` 触发重锁 |
| `launch/pika_sim.launch` (改) | profile=tf（默认 get_code）/ profile=imu_fusion 双数据源切换 |
| `src/sim_teleop/robots/sim_robot.py` (改) | `reset_reference` / `align_reference_orientations_to_pika` / `align_reference_spacing_to_pika` / `reset_smoothing` / `reset`（smooth_home） |

## Related ADRs

- ADR-0006（世界系 delta_pos 增量公式）
- ADR-0008（纯遥操路径与被动 viewer）
- ADR-0010（re-center 坐标对齐）

## Blocked by

- Issue 9（JAKA L1 验证 — 数据管线已端到端可用，交互遥操在其基础上补"调对映射"工具）
