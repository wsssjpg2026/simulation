"""自定义录制循环 sim_record()（ADR-0005）。

与 LeRobot 标准 record_loop 的核心差异：存储 send_action() 的返回值
（关节角度），而非 Teleop 的输出（笛卡尔增量 ΔT）。

不 fork LeRobot，不 monkey-patch。复用 Robot/Teleoperator 接口。

帧格式遵循 LeRobot 惯例：observation.state 和 action 作为独立向量 key，
避免命名空间冲突（observation 记录动作前的状态，action 记录 IK 目标角度）。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def build_features_dict(
    observation_features: dict,
    action_features: dict,
) -> dict[str, dict]:
    """将 SimRobot 的 features 描述转为 LeRobotDataset 格式。

    使用 LeRobot 惯例的向量 key：
    - observation.state：所有关节状态拼成一个向量
    - action：所有关节目标角度拼成一个向量

    Args:
        observation_features: {"joint1.pos": float, ...}
        action_features: {"joint1.pos": float, ...}

    Returns:
        {"observation.state": {"dtype": ..., "shape": (n,), "names": [...]},
         "action": {"dtype": ..., "shape": (n,), "names": [...]}}
    """
    obs_names = list(observation_features.keys())
    act_names = list(action_features.keys())
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(obs_names),),
            "names": obs_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(act_names),),
            "names": act_names,
        },
    }


def _dict_to_vector(d: dict[str, float], keys: list[str]) -> np.ndarray:
    """按 key 顺序提取值，拼成 float32 向量。"""
    return np.array([d[k] for k in keys], dtype=np.float32)


def sim_record(
    robot: Any,
    teleop: Any,
    dataset: Any | None = None,
    fps: int = 30,
    n_frames: int = 100,
    single_task: str = "teleop",
    n_episodes: int = 1,
) -> None:
    """自定义录制循环。

    每帧：
    1. teleop.step() → 推进输入设备（Mock 中推进帧，ROS 中 no-op）
    2. robot.get_observation() → 关节状态（observation）
    3. teleop.get_action() → ΔT（笛卡尔增量）
    4. robot.send_action(ΔT) → 关节角度（action，写入 dataset）
    5. dataset.add_frame({"observation.state": ..., "action": ..., "task": ...})

    observation 记录的是动作前的当前状态，action 记录的是 IK 目标角度。

    多 episode 时，episode 之间调用 robot.reset()（平滑归位 + 物体重置），
    不录制重置阶段。每个 episode 结束后调用 dataset.save_episode()。

    Args:
        robot: 实现 LeRobot Robot 接口的对象（SimRobot）
        teleop: 实现 LeRobot Teleoperator 接口的对象（PikaSenseTeleoperator）
        dataset: LeRobotDataset 实例（None 时不录制，仅运行管线）
        fps: 控制帧率（Hz）
        n_frames: 每个 episode 录制帧数
        single_task: 任务标签字符串
        n_episodes: 录制 episode 数（>1 时 episode 间自动重置）
    """
    obs_keys = list(robot.observation_features.keys())
    act_keys = list(robot.action_features.keys())
    frame_dt = 1.0 / fps

    for episode_idx in range(n_episodes):
        logger.info("Episode %d/%d started", episode_idx + 1, n_episodes)

        if episode_idx > 0:
            if hasattr(robot, "reset"):
                robot.reset()
            if hasattr(teleop, "reset_reference"):
                teleop.reset_reference()
            logger.info("Episode %d reset complete", episode_idx)

        for frame_idx in range(n_frames):
            loop_start = time.perf_counter()

            if hasattr(teleop, "step"):
                teleop.step()

            obs = robot.get_observation()
            action = teleop.get_action()
            sent_action = robot.send_action(action)

            if dataset is not None:
                frame = {
                    "observation.state": _dict_to_vector(obs, obs_keys),
                    "action": _dict_to_vector(sent_action, act_keys),
                    "task": single_task,
                }
                dataset.add_frame(frame)

            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

            if (frame_idx + 1) % 30 == 0:
                actual_fps = 1.0 / max(elapsed, 1e-6)
                logger.info(
                    "Episode %d: frame %d/%d (%.1f Hz)",
                    episode_idx, frame_idx + 1, n_frames, actual_fps
                )

        if dataset is not None:
            dataset.save_episode()
            logger.info(
                "Episode %d saved (%d frames)", episode_idx, n_frames
            )

    logger.info(
        "sim_record completed: %d episode(s) × %d frames", n_episodes, n_frames
    )
