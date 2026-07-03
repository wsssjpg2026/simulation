"""组件工厂：从 CLI 参数和场景配置构建 SimRobot / Teleop / Dataset / Trigger。

将「配置 → 组件实例」的装配逻辑集中在工厂中，使 CLI 层保持薄（仅解析+派发），
同时工厂函数本身可独立测试（不依赖 sys.argv）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from sim_teleop.events.keyboard_trigger import KeyboardEventTrigger
from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.pose.ros_source import ROSPoseSource
from sim_teleop.record.record_loop import build_features_dict
from sim_teleop.robots.sim_robot import SimRobot
from sim_teleop.teleoperators.multi_hand import MultiHandTeleoperator
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

logger = logging.getLogger(__name__)


def _load_config(scene_path: str | Path) -> dict[str, Any]:
    """加载 YAML 场景配置为 dict。"""
    import yaml

    with open(scene_path) as f:
        return yaml.safe_load(f)


def _get_arm_sides(config: dict[str, Any]) -> list[str]:
    """从场景配置中提取臂标识列表（如 ["left", "right"] 或 ["single"]）。"""
    arms_cfg = config.get("robot", {}).get("arms", {})
    sides = list(arms_cfg.keys()) if arms_cfg else ["primary"]
    return sides


def _mock_trajectory(n_frames: int = 50) -> list:
    """生成测试用位姿轨迹。"""
    traj = []
    for i in range(n_frames):
        t = i / n_frames
        pos = np.array([0.03 * t, 0.02 * t, 0.2])
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        gripper = 0.5 + 0.3 * np.sin(t * 6.28)
        traj.append(((pos, rot), gripper))
    return traj


def build_robot(scene_path: str | Path) -> SimRobot:
    """从场景配置路径构建 SimRobot。"""
    return SimRobot(scene_config=str(scene_path))


def build_teleop(
    scene_path: str | Path,
    pose_source_type: str = "ros",
) -> MultiHandTeleoperator | PikaSenseTeleoperator:
    """从场景配置和位姿源类型构建遥操作适配器。

    双臂场景 → MultiHandTeleoperator（left + right）。
    单臂场景 → PikaSenseTeleoperator。

    Args:
        scene_path: 场景配置路径
        pose_source_type: "ros" 或 "mock"
    """
    config = _load_config(scene_path)
    sides = _get_arm_sides(config)

    teleops: dict[str, PikaSenseTeleoperator] = {}
    position_filter_alpha = float(config.get("robot", {}).get("position_filter_alpha", 0.2))
    for side in sides:
        source = _build_pose_source(pose_source_type, side)
        teleops[side] = PikaSenseTeleoperator(source, position_filter_alpha=position_filter_alpha)

    if len(teleops) == 1:
        return next(iter(teleops.values()))
    return MultiHandTeleoperator(teleops)


def _build_pose_source(pose_source_type: str, side: str) -> Any:
    """构建单个 PoseSource 实例。"""
    if pose_source_type == "ros":
        return ROSPoseSource(side=side)
    if pose_source_type == "mock":
        return MockPoseSource(_mock_trajectory())
    raise ValueError(
        f"Unknown pose_source_type '{pose_source_type}', expected 'ros' or 'mock'"
    )


def build_trigger(
    use_keyboard: bool = True,
    start_delay_s: float = 3.0,
    end_delay_s: float = 0.0,
    confirm: bool = False,
) -> KeyboardEventTrigger | None:
    """构建 EventTrigger（默认 KeyboardEventTrigger）。"""
    if not use_keyboard:
        return None
    return KeyboardEventTrigger(
        start_delay_s=start_delay_s,
        end_delay_s=end_delay_s,
        confirm=confirm,
    )


def build_dataset(
    robot: SimRobot,
    repo_id: str,
    root: str | Path | None,
    fps: int,
    use_videos: bool = True,
):
    """构建 LeRobotDataset。

    Args:
        robot: 已连接的 SimRobot（用于提取 features）
        repo_id: 数据集 repo id
        root: 本地根目录
        fps: 帧率
        use_videos: 是否用 mp4 存储视频
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = build_features_dict(
        robot.observation_features,
        robot.action_features,
    )
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "fps": fps,
        "features": features,
        "use_videos": use_videos,
    }
    if root is not None:
        kwargs["root"] = str(root)
    return LeRobotDataset.create(**kwargs)
