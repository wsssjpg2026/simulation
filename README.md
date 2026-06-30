# sim_teleop

仿真遥操作与数据采集框架 —— 使用遥操作设备在 MuJoCoCo 中遥操任意品牌机械臂，采集 LeRobot 格式数据集。

## 功能

- 任意品牌机械臂（单臂/双臂/人形手臂），仅需 YAML 配置切换
- Pika Sense / 任意 ROS topic 遥操设备支持
- MuJoCo 物理仿真（500Hz 步进，后台线程）
- 三路相机同步渲染（腕部×2 + 外部×1）
- LeRobotDataset v3.0 格式输出（parquet + mp4）
- 关节超限 / 物体穿透安全监控
- 结构化日志（文件 + 终端）

## 环境要求

- **conda 环境 `mujoco`**：Python 3.10, mujoco, lerobot
- **系统 ROS Noetic**：通过 PYTHONPATH 供 conda 环境访问
- `pip install rospkg`（在 mujoco 环境中，使 rospy 可用）

## 安装

```bash
# 激活 mujoco conda 环境
conda activate mujoco

# 安装 rospkg（rospy 依赖）
pip install rospkg

# 安装本项目（开发模式）
cd /home/catl/workspace_qlw/simulation
pip install -e .
```

## 快速上手

### 1. 准备机械臂 MJCF

使用 [urdf-to-mjcf](https://github.com/discoverse-dev/urdf-to-mjcf) 将 URDF 转换为 MJCF：

```bash
conda activate urdf2mjcf
urdf-to-mjcf <your_urdf> -o assets/<robot_name>/robot.xml
```

### 2. 编写场景配置

参考 `configs/jaka_dual_table.yaml`，填入关节名、末端 body、相机挂载等参数。

### 3. 启动 Pika 位姿源

```bash
# ROS 终端
source ~/pika_ros/install/setup.bash
roslaunch pika_locator pika_double_locator.launch
```

### 4. 开始数据采集

```bash
conda activate mujoco

sim-teleop-record \
    --robot.type=jaka_dual_sim \
    --robot.mjcf_path=assets/jaka_zu12/robot.xml \
    --robot.scene_path=configs/jaka_dual_table.yaml \
    --robot.ik_solver.type=dls \
    --teleop.type=pika_sense \
    --teleop.pose_source.type=ros \
    --dataset.repo_id=user/jaka_bimanual_demo \
    --dataset.num_episodes=10 \
    --dataset.single_task="Pick up the red cube"
```

## 键盘控制

| 按键 | 功能 |
|------|------|
| ← | 结束当前 episode |
| → | 重录当前 episode / 开始下一个 |
| ESC | 停止全部录制 |

## 文档

- [设计文档](docs/design.md)
- [文件夹结构](docs/project-structure.md)
- [术语表](CONTEXT.md)
- [架构决策记录](docs/adr/)

## 开发

```bash
# 运行测试
conda activate mujoco
pytest tests/
```

TDD 开发：每个功能先写测试，MockPoseSource 支持无硬件集成测试。
