第三方库的源代码在reference文件夹中,reference需要使用.gitignore来忽略

1. 我们使用两个jaka zu12机械臂 urdf 可以在https://github.com/JAKARobotics/jaka_ros2中找到
2. urdf 转 mjcf可以通过 conda 环境urdf2mjcf 中的 urdf-to-mjcf库来实现具体参考 https://github.com/discoverse-dev/urdf-to-mjcf
3. mujoco 环境安装在conda环境mujoco中 mujoco具体参考. https://github.com/google-deepmind/mujoco 
4. lerobot环境也安装在conda环境mujoco中 具体参考 https://github.com/huggingface/lerobot 
5. pika sense的位姿数据通过rostopic发送,具体参考 ~/pika_ros$ roslaunch pika_locator get_code.launch
6. 项目使用 TDD 开发, 测试在 tests/ 目录下, 运行: conda activate mujoco && pytest tests/
7. rospy 在 conda mujoco 环境中可用, 需先 pip install rospkg

## Agent skills

### Issue tracker
本地 markdown:issue 在 `docs/issues/NNN-<slug>.md`,PRD 在 `docs/prd.md`。无外部 PR 三角化。见 `docs/agents/issue-tracker.md`。

### Triage labels
5 个规范状态用默认字符串,记在 issue 文件的 `Status:` 行。见 `docs/agents/triage-labels.md`。

### Domain docs
单 context:根目录 `CONTEXT.md` + `docs/adr/`。见 `docs/agents/domain.md`。
