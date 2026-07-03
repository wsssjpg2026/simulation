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
    """构造一个模拟 geometry_msgs/PoseStamped 消息。

    ROS 四元数顺序为 [x, y, z, w]。
    """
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


# ── 接口合规 ─────────────────────────────────────────────────────


def test_is_posesource():
    """ROSPoseSource 是 PoseSource 的子类。"""
    assert issubclass(ROSPoseSource, PoseSource)


def test_can_instantiate():
    """ROSPoseSource 可以被实例化。"""
    source = ROSPoseSource(side="left")
    assert isinstance(source, PoseSource)


# ── Topic 名称 ────────────────────────────────────────────────────


def test_default_topics_left():
    """left 侧默认订阅 /pika_pose_l 和 /gripper_l/data。"""
    source = ROSPoseSource(side="left")
    assert source._pose_topic == "/pika_pose_l"
    assert source._gripper_topic == "/gripper_l/data"


def test_default_topics_right():
    """right 侧默认订阅 /pika_pose_r 和 /gripper_r/data。"""
    source = ROSPoseSource(side="right")
    assert source._pose_topic == "/pika_pose_r"
    assert source._gripper_topic == "/gripper_r/data"


def test_custom_topics():
    """支持自定义 topic 名称。"""
    source = ROSPoseSource(
        side="left",
        pose_topic="/custom_pose",
        gripper_topic="/custom_gripper",
    )
    assert source._pose_topic == "/custom_pose"
    assert source._gripper_topic == "/custom_gripper"


def test_invalid_side_raises():
    """side 只接受 'left' 或 'right'。"""
    with pytest.raises(ValueError):
        ROSPoseSource(side="middle")


# ── 回调：四元数转换 ──────────────────────────────────────────────


def test_pose_callback_converts_quaternion_order():
    """ROS [x,y,z,w] → 基类 [w,x,y,z] 转换。"""
    source = ROSPoseSource(side="left")
    msg = make_pose_stamped(0.1, 0.2, 0.3, qx=0.0, qy=0.0, qz=0.0, qw=1.0)
    source._pose_callback(msg)

    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(rot, [1.0, 0.0, 0.0, 0.0])  # [w, x, y, z]


def test_pose_callback_non_identity_quaternion():
    """非单位四元数的顺序转换。"""
    source = ROSPoseSource(side="left")
    msg = make_pose_stamped(1.0, 2.0, 3.0, qx=0.1, qy=0.2, qz=0.3, qw=0.4)
    source._pose_callback(msg)

    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [1.0, 2.0, 3.0])
    # [w, x, y, z] = [0.4, 0.1, 0.2, 0.3]
    np.testing.assert_allclose(rot, [0.4, 0.1, 0.2, 0.3])


def test_pose_callback_updates_position():
    """位置被正确缓存。"""
    source = ROSPoseSource(side="right")
    msg = make_pose_stamped(0.5, -0.3, 0.8, qx=0.0, qy=0.0, qz=0.0, qw=1.0)
    source._pose_callback(msg)

    pos, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.5, -0.3, 0.8])


# ── 回调：夹爪 ────────────────────────────────────────────────────


def test_gripper_callback_normalizes_value():
    """夹爪 distance（米）被归一化到 [0, 1] 缓存。"""
    source = ROSPoseSource(side="left")
    msg = make_gripper_msg(0.05)  # 0.05m / 0.098m ≈ 0.510
    source._gripper_callback(msg)

    assert source.get_latest_gripper() == pytest.approx(0.05 / 0.098)


def test_gripper_callback_zero():
    """夹爪完全闭合 → 归一化为 0.0。"""
    source = ROSPoseSource(side="right")
    source._gripper_callback(make_gripper_msg(0.0))
    assert source.get_latest_gripper() == pytest.approx(0.0)


def test_gripper_callback_max_open():
    """夹爪完全张开（0.098m）→ 归一化为 1.0。"""
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(0.098))
    assert source.get_latest_gripper() == pytest.approx(1.0)


def test_gripper_callback_clamps_overflow():
    """夹爪 distance 超过 max 时 clamp 到 1.0。"""
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(0.2))  # > 0.098
    assert source.get_latest_gripper() == pytest.approx(1.0)


def test_gripper_callback_custom_max_distance():
    """自定义 gripper_max_distance 时使用自定义值归一化。"""
    source = ROSPoseSource(side="left", gripper_max_distance=0.05)
    source._gripper_callback(make_gripper_msg(0.025))  # 0.025 / 0.05 = 0.5
    assert source.get_latest_gripper() == pytest.approx(0.5)


def test_gripper_callback_clamps_negative():
    """传感器故障导致的负值 clamp 到 0.0。"""
    source = ROSPoseSource(side="left")
    source._gripper_callback(make_gripper_msg(-0.01))
    assert source.get_latest_gripper() == pytest.approx(0.0)


# ── 数据尚未到达时的行为 ──────────────────────────────────────────


def test_get_latest_pose_before_data_raises():
    """首次收到数据前 get_latest_pose() 抛出 RuntimeError。"""
    source = ROSPoseSource(side="left")
    with pytest.raises(RuntimeError, match="No pose data"):
        source.get_latest_pose()


def test_get_latest_gripper_before_data_raises():
    """首次收到数据前 get_latest_gripper() 抛出 RuntimeError。"""
    source = ROSPoseSource(side="left")
    with pytest.raises(RuntimeError, match="No gripper data"):
        source.get_latest_gripper()


# ── get_latest 返回副本（防止外部修改内部缓存）────────────────────


def test_get_latest_pose_returns_copy():
    """get_latest_pose() 返回的数组是副本，修改不影响内部缓存。"""
    source = ROSPoseSource(side="left")
    source._pose_callback(make_pose_stamped(0.1, 0.2, 0.3, 0, 0, 0, 1.0))

    pos, rot = source.get_latest_pose()
    pos[0] = 999.0
    rot[0] = 999.0

    pos2, rot2 = source.get_latest_pose()
    assert pos2[0] != 999.0
    assert rot2[0] != 999.0


# ── connect / disconnect ─────────────────────────────────────────


def _setup_mock_rospy(mock_rospy, initialized=False):
    """配置 mock rospy 使 connect() 可在无 ROS 下运行。

    Args:
        mock_rospy: @patch 传入的 MagicMock
        initialized: 模拟 rospy 节点是否已初始化（True 时跳过 init_node）
    """
    mock_rospy.core.is_initialized.return_value = initialized
    mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: (
        make_pose_stamped(0, 0, 0, 0, 0, 0, 1) if "pika_pose" in t else make_gripper_msg(0)
    )


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_initializes_node_if_needed(mock_rospy):
    """connect() 在 rospy 尚未初始化时调用 init_node。"""
    _setup_mock_rospy(mock_rospy, initialized=False)
    source = ROSPoseSource(side="left")
    source.connect()

    mock_rospy.init_node.assert_called_once()
    name_arg = mock_rospy.init_node.call_args[0][0]
    assert "sim_teleop" in name_arg


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_skips_init_if_already_initialized(mock_rospy):
    """connect() 在 rospy 已初始化时不重复调用 init_node。"""
    _setup_mock_rospy(mock_rospy, initialized=True)
    source = ROSPoseSource(side="left")
    source.connect()

    mock_rospy.init_node.assert_not_called()


@patch("sim_teleop.pose.ros_source.rospy")
def test_dual_instance_connect_calls_init_node_once(mock_rospy):
    """双臂场景：两个 ROSPoseSource 实例 connect 时 init_node 只调用一次。

    验证 process-level is_initialized() 检查，而非 per-instance 标志。
    """
    _setup_mock_rospy(mock_rospy, initialized=False)

    # 第一个实例 connect → is_initialized() 返回 False → 调用 init_node
    source_l = ROSPoseSource(side="left")
    source_l.connect()
    assert mock_rospy.init_node.call_count == 1

    # 第二个实例 connect → is_initialized() 现在返回 True → 跳过 init_node
    mock_rospy.core.is_initialized.return_value = True
    source_r = ROSPoseSource(side="right")
    source_r.connect()
    assert mock_rospy.init_node.call_count == 1  # 仍然只调用了一次


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_subscribes_to_correct_topics(mock_rospy):
    """connect() 订阅 pose 和 gripper 两个 topic。"""
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left")
    source.connect()

    assert mock_rospy.Subscriber.call_count == 2
    topics_called = [call.args[0] for call in mock_rospy.Subscriber.call_args_list]
    assert "/pika_pose_l" in topics_called
    assert "/gripper_l/data" in topics_called


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_validates_topic_existence(mock_rospy):
    """connect() 调用 wait_for_message 校验 topic 存在。"""
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left")
    source.connect()

    assert mock_rospy.wait_for_message.call_count == 2
    topics_checked = [
        call.args[0] for call in mock_rospy.wait_for_message.call_args_list
    ]
    assert "/pika_pose_l" in topics_checked
    assert "/gripper_l/data" in topics_checked


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_seeds_cache_from_wait_for_message(mock_rospy):
    """connect() 用 wait_for_message 返回的消息预热缓存，返回后立即可读。"""
    _setup_mock_rospy(mock_rospy)
    mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: (
        make_pose_stamped(0.3, 0.1, 0.2, 0.0, 0.0, 0.0, 1.0)
        if "pika_pose" in t
        else make_gripper_msg(0.049)  # 0.049m / 0.098 = 0.5
    )
    source = ROSPoseSource(side="left")
    source.connect()

    # connect() 返回后立即能读到数据（无需等回调）
    pos, rot = source.get_latest_pose()
    np.testing.assert_allclose(pos, [0.3, 0.1, 0.2])
    np.testing.assert_allclose(rot, [1.0, 0.0, 0.0, 0.0])

    gripper = source.get_latest_gripper()
    assert gripper == pytest.approx(0.5)  # 0.049 / 0.098


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_passes_configurable_timeout(mock_rospy):
    """connect() 使用 connect_timeout_s 参数作为 wait_for_message 超时。"""
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left", connect_timeout_s=5.0)
    source.connect()

    for call in mock_rospy.wait_for_message.call_args_list:
        assert call.kwargs["timeout"] == 5.0


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_right_side_topics(mock_rospy):
    """right 侧 connect() 订阅 right 的 topic。"""
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="right")
    source.connect()

    topics_called = [call.args[0] for call in mock_rospy.Subscriber.call_args_list]
    assert "/pika_pose_r" in topics_called
    assert "/gripper_r/data" in topics_called


@patch("sim_teleop.pose.ros_source.rospy")
def test_disconnect_unsubscribes(mock_rospy):
    """disconnect() 注销所有 subscriber。"""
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
def test_connect_logs_info(mock_rospy):
    """connect() 记录 INFO 日志。"""
    _setup_mock_rospy(mock_rospy)
    source = ROSPoseSource(side="left")
    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        source.connect()
        mock_logger.info.assert_called()


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_pose_timeout_raises_and_logs(mock_rospy):
    """connect() 在 pose topic 超时时 re-raise ROSException 并记 ERROR 日志。"""
    mock_rospy.core.is_initialized.return_value = True
    mock_rospy.ROSException = type("ROSException", (Exception,), {})
    mock_rospy.wait_for_message.side_effect = mock_rospy.ROSException("timeout")

    source = ROSPoseSource(side="left")
    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        with pytest.raises(mock_rospy.ROSException):
            source.connect()
        mock_logger.error.assert_called()


@patch("sim_teleop.pose.ros_source.rospy")
def test_connect_gripper_timeout_raises_and_logs(mock_rospy):
    """connect() 在 gripper topic 超时时 re-raise ROSException 并记 ERROR 日志。"""
    mock_rospy.core.is_initialized.return_value = True
    mock_rospy.ROSException = type("ROSException", (Exception,), {})
    call_count = [0]

    def side_effect(t, mt, timeout):
        call_count[0] += 1
        if call_count[0] == 1:
            return make_pose_stamped(0, 0, 0, 0, 0, 0, 1)  # pose OK
        raise mock_rospy.ROSException("timeout")

    mock_rospy.wait_for_message.side_effect = side_effect

    source = ROSPoseSource(side="left")
    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        with pytest.raises(mock_rospy.ROSException):
            source.connect()
        mock_logger.error.assert_called()


# ── 回调：畸形消息处理 ────────────────────────────────────────────


def test_pose_callback_malformed_message_warns():
    """_pose_callback 收到畸形消息时记 WARNING 且不更新缓存。"""
    source = ROSPoseSource(side="left")
    bad_msg = MagicMock()
    del bad_msg.pose.position.x  # 模拟缺失属性

    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        source._pose_callback(bad_msg)
        mock_logger.warning.assert_called()

    # 缓存不应被更新
    with pytest.raises(RuntimeError, match="No pose data"):
        source.get_latest_pose()


def test_gripper_callback_malformed_message_warns():
    """_gripper_callback 收到畸形消息时记 WARNING 且不更新缓存。"""
    source = ROSPoseSource(side="left")
    bad_msg = MagicMock()
    del bad_msg.distance  # 模拟缺失属性

    with patch("sim_teleop.pose.ros_source.logger") as mock_logger:
        source._gripper_callback(bad_msg)
        mock_logger.warning.assert_called()

    # 缓存不应被更新
    with pytest.raises(RuntimeError, match="No gripper data"):
        source.get_latest_gripper()


# ── PikaSenseTeleoperator 互换性 ─────────────────────────────────


def test_teleoperator_works_with_ros_source():
    """PikaSenseTeleoperator 使用 ROSPoseSource（而非 MockPoseSource）时功能不变。

    验证 Acceptance Criterion: 切换 PoseSource 实现不影响 Teleop 逻辑。
    完整验证 connect 委托 → get_action() ΔT 计算 → gripper 透传。
    """
    source = ROSPoseSource(side="left")

    # mock rospy 使 connect() 能在无真实 ROS 下完成
    with patch("sim_teleop.pose.ros_source.rospy") as mock_rospy:
        mock_rospy.core.is_initialized.return_value = True
        mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: (
            make_pose_stamped(0.0, 0.0, 0.2, 0, 0, 0, 1.0)
            if "pika_pose" in t
            else make_gripper_msg(0.049)  # 0.049/0.098 = 0.5
        )

        # Teleop.connect() 委托给 pose_source.connect()，走真实 ROS connect 路径
        teleop = PikaSenseTeleoperator(source, position_filter_alpha=1.0)
        teleop.connect()

    # 第一次 get_action 锁定 T_begin，ΔT 应≈I
    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.0, 0.0, 0.0], atol=1e-10)
    assert action["gripper"] == pytest.approx(0.5)  # 0.049m / 0.098 = 0.5

    # 注入新位姿（模拟手移动）
    source._pose_callback(make_pose_stamped(0.1, 0.0, 0.2, 0, 0, 0, 1.0))
    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)

    teleop.disconnect()


# ── 端到端模拟：回调 → 读取 ────────────────────────────────────────


def test_full_callback_to_read_cycle():
    """模拟完整的回调→读取周期：多个回调后读取最新值。"""
    source = ROSPoseSource(side="left")

    # 第一帧
    source._pose_callback(make_pose_stamped(0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0))
    source._gripper_callback(make_gripper_msg(0.03))  # 0.03/0.098 ≈ 0.306

    pos1, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos1, [0.1, 0.0, 0.2])
    assert source.get_latest_gripper() == pytest.approx(0.03 / 0.098)

    # 第二帧（覆盖）
    source._pose_callback(make_pose_stamped(0.2, 0.1, 0.3, 0.0, 0.0, 0.0, 1.0))
    source._gripper_callback(make_gripper_msg(0.06))  # 0.06/0.098 ≈ 0.612

    pos2, _ = source.get_latest_pose()
    np.testing.assert_allclose(pos2, [0.2, 0.1, 0.3])
    assert source.get_latest_gripper() == pytest.approx(0.06 / 0.098)
