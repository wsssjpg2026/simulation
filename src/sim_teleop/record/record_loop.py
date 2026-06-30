"""自定义录制循环 sim_record()（ADR-0005）。

与 LeRobot 标准 record_loop 的核心差异：存储 send_action() 的返回值
（关节角度），而非 Teleop 的输出（笛卡尔增量 ΔT）。

不 fork LeRobot，不 monkey-patch。复用 Robot/Teleoperator 接口。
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
    """将 SimRobot/PikaSenseTeleoperator 的 features 描述转为 LeRobotDataset 格式。

    Args:
        observation_features: {"joint1.pos": float, ...}
        action_features: {"joint1.pos": float, ...}

    Returns:
        {"joint1.pos": {"dtype": "float32", "shape": (1,), "names": None}, ...}
    """
    features = {}
    for key in observation_features:
        features[key] = {"dtype": "float32", "shape": (1,), "names": None}
    for key in action_features:
        if key not in features:
            features[key] = {"dtype": "float32", "shape": (1,), "names": None}
    return features


def sim_record(
    robot: Any,
    teleop: Any,
    dataset: Any | None = None,
    fps: int = 30,
    n_frames: int = 100,
    single_task: str = "teleop",
) -> None:
    """自定义录制循环。

    每帧：
    1. teleop.step() → 推进输入设备（Mock 中推进帧，ROS 中 no-op）
    2. robot.get_observation() → 关节状态
    3. teleop.get_action() → ΔT（笛卡尔增量）
    4. robot.send_action(ΔT) → 关节角度（返回值，写入 dataset）
    5. dataset.add_frame({**obs, **joint_angles, "task": ...})

    Args:
        robot: 实现 LeRobot Robot 接口的对象（SimRobot）
        teleop: 实现 LeRobot Teleoperator 接口的对象（PikaSenseTeleoperator）
        dataset: LeRobotDataset 实例（None 时不录制，仅运行管线）
        fps: 控制帧率（Hz）
        n_frames: 录制帧数
        single_task: 任务标签字符串
    """
    frame_dt = 1.0 / fps

    for frame_idx in range(n_frames):
        loop_start = time.perf_counter()

        if hasattr(teleop, "step"):
            teleop.step()

        obs = robot.get_observation()
        action = teleop.get_action()
        sent_action = robot.send_action(action)

        if dataset is not None:
            frame = {}
            for key, val in {**obs, **sent_action}.items():
                frame[key] = np.array([val], dtype=np.float32)
            frame["task"] = single_task
            dataset.add_frame(frame)

        elapsed = time.perf_counter() - loop_start
        sleep_time = frame_dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        if (frame_idx + 1) % 30 == 0:
            actual_fps = 1.0 / max(elapsed, 1e-6)
            logger.info("Recorded frame %d/%d (%.1f Hz)", frame_idx + 1, n_frames, actual_fps)

    logger.info("sim_record completed: %d frames", n_frames)
