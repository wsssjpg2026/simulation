"""ROS topic 可用性检测 + skip 辅助（Issue 008）。

当 Pika Sense topic 不存在时，测试自动跳过并提示用户正确的启动方式。
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# topic 不存在时的提示信息
PIKA_STARTUP_HINT = (
    "\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    "  Pika Sense topic 未检测到，测试已跳过。\n"
    "\n"
    "  请按以下步骤启动 Pika Sense 数据源：\n"
    "\n"
    "  1. 位姿数据（发布 /pika_pose_l, /pika_pose_r）:\n"
    "     roslaunch pika_locator pika_double_locator.launch\n"
    "\n"
    "  2. 夹爪数据（发布 /gripper_l/data, /gripper_r/data）:\n"
    "     rosrun sensor_tools serial_gripper_imu _serial_port:=/dev/ttyUSB50\n"
    "     rosrun sensor_tools serial_gripper_imu _serial_port:=/dev/ttyUSB51\n"
    "     (或使用 ~/pika_ros/start_multi_sensor.bash 一键启动)\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
)


def get_available_topics(timeout_s: float = 1.0) -> set[str]:
    """获取当前 ROS master 上所有已注册的 topic 名称。

    直接通过 rosgraph Master API 查询，无需初始化 rospy 节点。

    Args:
        timeout_s: 连接超时（秒）；当前未直接使用，rosgraph 内部控制

    Returns:
        topic 名称集合；ROS 不可用时返回空集合
    """
    try:
        import rosgraph

        master = rosgraph.Master("/topic_checker")
        topics = master.getPublishedTopics("/")
        return {name for name, _ in topics}
    except (ImportError, OSError):
        # OSError covers socket errors (ConnectionRefusedError, etc.)
        # ROS master unreachable or rosgraph not installed
        return set()


def topics_available(required: list[str], available: set[str] | None = None) -> bool:
    """检查一组必需的 topic 是否全部存在。

    Args:
        required: 需要的 topic 名称列表
        available: 已知的 topic 集合；None 时实时查询 ROS master

    Returns:
        全部存在返回 True
    """
    if available is None:
        available = get_available_topics()
    return all(t in available for t in required)


def missing_topics(required: list[str], available: set[str] | None = None) -> list[str]:
    """返回缺失的 topic 列表。"""
    if available is None:
        available = get_available_topics()
    return [t for t in required if t not in available]
