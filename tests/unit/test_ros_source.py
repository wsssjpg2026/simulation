"""ROSPoseSource 单元测试。

Mock rospy 验证订阅和缓存更新逻辑，不需要真实 ROS master。
集成测试（@pytest.mark.requires_ros）在 tests/integration/ 中。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sim_teleop.pose.base import PoseSource
from sim_teleop.pose.ros_source import ROSPoseSource
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

# ── 辅助：构造 mock ROS 消息 ──────────────────────────────────────


def make_pose_stamped(px, py, pz, qx, qy, qz, qw):
    """构造一个模拟 geometry_msgs/PoseStamped 消息。"""
    msg = MagicMock()
    msg.pose.position.x = px
    msg.pose.position.y = py
    msg.pose.position.z = pz
    msg.pose.orientation.x = qx
    msg.pose.orientation.y = qy
    msg.pose.orientation.z = qz
    msg.pose.orientation.w = qw
    return msg


def make_gripper_msg(distance):
    """构造一个模拟 data_msgs/Gripper 消息。"""
    msg = MagicMock()
    msg.distance = distance
    return msg


def _make_status_msg(accurate: bool):
    """构造模拟 data_msgs/LocalizationStatus 消息。"""
    msg = MagicMock()
    msg.accurate = accurate
    return msg


# ── 接口合规 ─────────────────────────────────────────────────────


def test_is_posesource():
    assert issubclass(ROSPoseSource, PoseSource)


def test_can_instantiate():
    source = ROSPoseSource(side="left")
    assert isinstance(source, PoseSource)


# ── Topic 名称 ────────────────────────────────────────────────────


def test_default_topics_left():
    source = ROSPoseSource(side="left")
    assert source._pose_topic == "/pika_pose_l"
    assert source._gripper_topic == "/gripper_l/data"


def test_default_topics_right():
    source = ROSPoseSource(side="right")
    assert source._pose_topic == "/pika_pose_r"
    assert source._gripper_topic == "/gripper_r/data"


def test_custom_topics():
    source = ROSPoseSource(
        side="left",
        pose_topic="/custom_pose",
        gripper_topic="/custom_gripper",
    )
    assert source._pose_topic == "/custom_pose"
    assert source._gripper_topic == "/custom_gripper"


def test_invalid_side_raises():
    with pytest.raises(ValueError):
        ROSPoseSource(side="middle")


# ── 回调：四元数转换 ──────────────────────────────────────────────


def test_pose_callback_converts_quaternion_order():
    source = ROSPoseSource(side="left")
    msg = make_pose_stamped(0.1, 0.2, 0.3, qx=0.0, qy=0.0, qz=0.0, qw=1.0)
    source._pose_callback(msg)

    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(rot, [1.0, 0.0, 0.0, 0.0])


def test_pose_callback_non_identity_quaternion():
    source = ROSPoseSource(side="left")
    msg = make_pose_stamped(1.0, 2.0, 3.0, qx=0.1, qy=0.2, qz=0.3, qw=0.4)
    source._pose_callback(msg)

    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(rot, [0.4, 0.1, 0.2, 0.3])


def test_pose_callback_updates_position():
    source = ROSPoseSource(side="right")
    msg = make_pose_stamped(0.5, -0.3, 0.8, qx=0.0, qy=0.0, qz=0.0, qw=1.0)
    source._pose_callback(msg)

    pos, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.5, -0.3, 0.8])


# ── 回调：夹爪 ────────────────────────────────────────────────────


def test_gripper_callback_normalizes_value():
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(0.05))
    assert source.get_latest_gripper() == pytest.approx(0.05 / 0.098)


def test_gripper_callback_zero():
    source = ROSPoseSource(side="right")
    source._gripper_callback(make_gripper_msg(0.0))
    assert source.get_latest_gripper() == pytest.approx(0.0)


def test_gripper_callback_max_open():
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(0.098))
    assert source.get_latest_gripper() == pytest.approx(1.0)


def test_gripper_callback_clamps_overflow():
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(0.2))
    assert source.get_latest_gripper() == pytest.approx(1.0)


def test_gripper_callback_custom_max_distance():
    source = ROSPoseSource(side="left", gripper_max_distance=0.05)
    source._gripper_callback(make_gripper_msg(0.025))
    assert source.get_latest_gripper() == pytest.approx(0.5)


def test_gripper_callback_clamps_negative():
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(-0.01))
    assert source.get_latest_gripper() == pytest.approx(0.0)


# ── 数据直通（无滤波）──────────────────────────────────────────


def test_pose_passthrough_large_jump_accepted():
    """数据直通：大跳变不丢弃，直接缓存。"""
    source = ROSPoseSource(side="left")
    source._pose_callback(make_pose_stamped(0.1, 0.2, 0.3, 0, 0, 0, 1.0))
    source._pose_callback(make_pose_stamped(9.9, 9.9, 9.9, 0, 0, 0, 1.0))

    pos, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos, [9.9, 9.9, 9.9])


def test_pose_passthrough_large_rotation_accepted():
    """数据直通：大旋转跳变不丢弃，直接缓存。"""
    source = ROSPoseSource(side="left")
    source._pose_callback(make_pose_stamped(0.1, 0.2, 0.3, 0, 0, 0, 1.0))
    source._pose_callback(make_pose_stamped(0.1, 0.2, 0.3, 0, 1, 0, 0))  # 180° flip

    _, rot = source.get_latest_pose()
    np.testing.assert_allclose(rot, [0.0, 0.0, 1.0, 0.0])


# ── LocalizationStatus 监控 ─────────────────────────────────────


def test_status_callback_sets_accurate():
    source = ROSPoseSource(side="left")
    source._status_callback(_make_status_msg(False))
    assert source._accurate is False
    source._status_callback(_make_status_msg(True))
    assert source._accurate is True


def test_default_status_topic_left():
    source = ROSPoseSource(side="left")
    assert source._status_topic == "/pika_localization_status_l"


def test_default_status_topic_right():
    source = ROSPoseSource(side="right")
    assert source._status_topic == "/pika_localization_status_r"


def test_status_callback_malformed_warns():
    source = ROSPoseSource(side="left")
    bad_msg = MagicMock()
    del bad_msg.accurate
    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        source._status_callback(bad_msg)
        mock_logger.warning.assert_called()
    assert source._accurate is True


# ── PoseMonitor ──────────────────────────────────────────────────


def test_monitor_records_frames():
    """PoseMonitor 记录帧间跳变。"""
    source = ROSPoseSource(side="left", monitor_interval=5)
    source._pose_callback(make_pose_stamped(0.0, 0.0, 0.0, 0, 0, 0, 1.0))
    source._pose_callback(make_pose_stamped(0.01, 0.0, 0.0, 0, 0, 0, 1.0))
    source._pose_callback(make_pose_stamped(0.03, 0.0, 0.0, 0, 0, 0, 1.0))

    assert source._monitor._frame_count == 2
    assert len(source._monitor._pos_jumps) == 2
    np.testing.assert_allclose(
        source._monitor._pos_jumps[0], 0.01, atol=1e-10
    )


def test_monitor_accurate_tracking():
    """PoseMonitor 记录 accurate 比例。"""
    source = ROSPoseSource(side="left")
    source._status_callback(_make_status_msg(True))
    source._status_callback(_make_status_msg(True))
    source._status_callback(_make_status_msg(False))

    assert source._monitor._total_accurate_samples == 3
    assert source._monitor._accurate_count == 2


# ── 数据尚未到达时的行为 ──────────────────────────────────────────


def test_get_latest_pose_before_data_raises():
    source = ROSPoseSource(side="left")
    with pytest.raises(RuntimeError, match="No pose data"):
        source.get_latest_pose()


def test_get_latest_gripper_before_data_raises():
    source = ROSPoseSource(side="left")
    with pytest.raises(RuntimeError, match="No gripper data"):
        source.get_latest_gripper()


# ── get_latest 返回副本 ─────────────────────────────────────────


def test_get_latest_pose_returns_copy():
    source = ROSPoseSource(side="left")
    source._pose_callback(make_pose_stamped(0.1, 0.2, 0.3, 0, 0, 0, 1.0))

    pos, rot = source.get_latest_pose()
    pos[0] = 999.0

    pos2, _ = source.get_latest_pose()
    assert pos2[0] != 999.0


# ── connect / disconnect ─────────────────────────────────────────


def _setup_mock_rospy(mock_rospy, initialized=False):
    mock_rospy.core.is_initialized.return_value = initialized
    mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: (
        make_pose_stamped(0, 0, 0, 0, 0, 0, 1) if "pika_pose" in t else make_gripper_msg(0)
    )


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_initializes_node_if_needed(mock_rospy):
    _setup_mock_rospy(mock_rospy, initialized=False)
    source = ROSPoseSource(side="left")
    source.connect()
    mock_rospy.init_node.assert_called_once()


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_skips_init_if_already_initialized(mock_rospy):
    _setup_mock_rospy(mock_rospy, initialized=True)
    source = ROSPoseSource(side="left")
    source.connect()
    mock_rospy.init_node.assert_not_called()


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_subscribes_to_topics(mock_rospy):
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left")
    source.connect()

    topics_called = [call.args[0] for call in mock_rospy.Subscriber.call_args_list]
    assert "/pika_pose_l" in topics_called
    assert "/gripper_l/data" in topics_called


@patch("sim_teleop.pose.ros_source.rospy")
def test_disconnect_unsubscribes(mock_rospy):
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left")
    source.connect()

    mock_sub_pose = MagicMock()
    mock_sub_gripper = MagicMock()
    source._sub_pose = mock_sub_pose
    source._sub_gripper = mock_sub_gripper

    source.disconnect()
    mock_sub_pose.unregister.assert_called_once()
    mock_sub_gripper.unregister.assert_called_once()


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_pose_timeout_raises(mock_rospy):
    mock_rospy.core.is_initialized.return_value = True
    mock_rospy.ROSException = type("ROSException", (Exception,), {})
    mock_rospy.wait_for_message.side_effect = mock_rospy.ROSException("timeout")

    source = ROSPoseSource(side="left")
    with pytest.raises(mock_rospy.ROSException):
        source.connect()


# ── 回调：畸形消息处理 ────────────────────────────────────────────


def test_pose_callback_malformed_message_warns():
    source = ROSPoseSource(side="left")
    bad_msg = MagicMock()
    del bad_msg.pose.position.x
    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        source._pose_callback(bad_msg)
        mock_logger.warning.assert_called()
    with pytest.raises(RuntimeError, match="No pose data"):
        source.get_latest_pose()


# ── PikaSenseTeleoperator 互换性 ─────────────────────────────────


def test_teleoperator_works_with_ros_source():
    source = ROSPoseSource(side="left")
    with patch("sim_teleop.pose.ros_source.rospy") as mock_rospy:
        mock_rospy.core.is_initialized.return_value = True
        mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: (
            make_pose_stamped(0.0, 0.0, 0.2, 0, 0, 0, 1.0)
            if "pika_pose" in t
            else make_gripper_msg(0.049)
        )
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()

    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.0, 0.0, 0.0], atol=1e-10)
    assert action["gripper"] == pytest.approx(0.5)

    source._pose_callback(make_pose_stamped(0.1, 0.0, 0.2, 0, 0, 0, 1.0))
    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)

    teleop.disconnect()


# ── 端到端模拟 ────────────────────────────────────────────────────


def test_full_callback_to_read_cycle():
    source = ROSPoseSource(side="left")
    source._pose_callback(make_pose_stamped(0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0))
    source._gripper_callback(make_gripper_msg(0.03))

    pos1, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos1, [0.1, 0.0, 0.2])
    assert source.get_latest_gripper() == pytest.approx(0.03 / 0.098)

    source._pose_callback(make_pose_stamped(0.2, 0.1, 0.3, 0.0, 0.0, 0.0, 1.0))
    source._gripper_callback(make_gripper_msg(0.06))

    pos2, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos2, [0.2, 0.1, 0.3])
    assert source.get_latest_gripper() == pytest.approx(0.06 / 0.098)
