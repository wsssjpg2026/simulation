"""TFPoseSource 单元测试。

Mock tf2_ros + rospy 验证 TF 读取和夹爪订阅逻辑，不需要真实 ROS master。
集成测试（@pytest.mark.requires_ros）在 tests/integration/ 中。

数据通路：get_code（纯光学追踪，无 IMU 融合）发布 /tf，TFPoseSource 通过
tf2 Buffer 读取 base_link→child_frame 变换作为位姿；夹爪仍来自 /gripper_{l|r}/data topic。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sim_teleop.pose.base import PoseSource
from sim_teleop.pose.tf_source import TFPoseSource
from sim_teleop.teleoperators.pika_teleop import PikaSenseTeleoperator

# ── 辅助：构造 mock tf2 变换 ──────────────────────────────────────


def make_transform_stamped(px, py, pz, qx, qy, qz, qw):
    """构造一个模拟 geometry_msgs/TransformStamped 消息。"""
    msg = MagicMock()
    msg.transform.translation.x = px
    msg.transform.translation.y = py
    msg.transform.translation.z = pz
    msg.transform.rotation.x = qx
    msg.transform.rotation.y = qy
    msg.transform.rotation.z = qz
    msg.transform.rotation.w = qw
    return msg


def make_gripper_msg(distance):
    """构造一个模拟 data_msgs/Gripper 消息。"""
    msg = MagicMock()
    msg.distance = distance
    return msg


# ── 接口合规 ─────────────────────────────────────────────────────


def test_is_posesource():
    assert issubclass(TFPoseSource, PoseSource)


def test_can_instantiate():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="LHR-AD79F9D0"
    )
    assert isinstance(source, PoseSource)


# ── 帧配置 ───────────────────────────────────────────────────────


def test_frames_stored():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="LHR-AD79F9D0"
    )
    assert source._parent_frame == "base_link"
    assert source._child_frame == "LHR-AD79F9D0"


def test_default_gripper_topic_left():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L"
    )
    assert source._gripper_topic == "/gripper_l/data"


def test_default_gripper_topic_right():
    source = TFPoseSource(
        side="right", parent_frame="base_link", child_frame="R"
    )
    assert source._gripper_topic == "/gripper_r/data"


def test_custom_gripper_topic():
    source = TFPoseSource(
        side="left",
        parent_frame="base_link",
        child_frame="L",
        gripper_topic="/custom/gripper",
    )
    assert source._gripper_topic == "/custom/gripper"


# ── get_latest_pose：从 TF 变换提取位姿 ──────────────────────────


def test_get_latest_pose_extracts_position_and_quaternion_wxyz():
    """get_latest_pose 返回 pos(3) + quat[w,x,y,z]，从 lookup_transform 结果提取。"""
    tf_msg = make_transform_stamped(0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)  # xyzw
    buffer = MagicMock()
    buffer.lookup_transform.return_value = tf_msg
    source = TFPoseSource(
        side="left",
        parent_frame="base_link",
        child_frame="LHR-AD79F9D0",
        buffer=buffer,
    )

    pos, rot = source.get_latest_pose()

    np.testing.assert_allclose(pos, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(rot, [1.0, 0.0, 0.0, 0.0])  # w,x,y,z
    buffer.lookup_transform.assert_called_once()
    args = buffer.lookup_transform.call_args.args
    assert args[0] == "base_link"
    assert args[1] == "LHR-AD79F9D0"
    # tf2 Buffer.lookup_transform 真实签名要求第 3 个参数 time（Time(0)=最新）；
    # mock 不强制签名，故显式断言参数个数，防止再次遗漏 time 参数。
    assert len(args) == 3, f"lookup_transform must pass a time arg, got {len(args)}"


def test_get_latest_pose_raises_when_no_buffer():
    """未 connect（无 buffer）时 get_latest_pose 应明确报错。"""
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L"
    )
    with pytest.raises(RuntimeError):
        source.get_latest_pose()


def test_get_latest_pose_degrades_gracefully_on_tf_gap():
    """TF 瞬时中断（lookup 抛异常）时，返回上一帧位姿，不把异常抛进控制循环。"""
    buffer = MagicMock()
    good = make_transform_stamped(0.1, 0.2, 0.3, 0, 0, 0, 1.0)
    buffer.lookup_transform.side_effect = [good, RuntimeError("tf gap")]
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L", buffer=buffer
    )

    pos1, _ = source.get_latest_pose()  # 首帧成功
    pos2, _ = source.get_latest_pose()  # 次帧 TF 中断 → 返回上一帧

    np.testing.assert_allclose(pos2, pos1)


def test_get_latest_pose_raises_on_gap_without_prior():
    """TF 中断且从未有过有效帧时，应明确报错（无法降级）。"""
    buffer = MagicMock()
    buffer.lookup_transform.side_effect = RuntimeError("tf gap")
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L", buffer=buffer
    )
    with pytest.raises(RuntimeError):
        source.get_latest_pose()


# ── 夹爪回调：归一化 ─────────────────────────────────────────────


def test_gripper_callback_normalizes_distance():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        gripper_max_distance=0.098,
    )
    source._gripper_callback(make_gripper_msg(0.049))  # 半开
    assert source.get_latest_gripper() == pytest.approx(0.5)


def test_gripper_callback_clamps_above_max():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        gripper_max_distance=0.098,
    )
    source._gripper_callback(make_gripper_msg(0.2))  # 超过最大距离
    assert source.get_latest_gripper() == 1.0


def test_gripper_callback_clamps_below_zero():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
    )
    source._gripper_callback(make_gripper_msg(-0.01))
    assert source.get_latest_gripper() == 0.0


def test_get_latest_gripper_raises_when_no_data():
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L"
    )
    with pytest.raises(RuntimeError):
        source.get_latest_gripper()


# ── connect / disconnect ─────────────────────────────────────────


def _setup_mock_rospy(mock_rospy, initialized=True):
    """配置 mock rospy：node 初始化状态 + wait_for_message 返回夹爪消息。"""
    mock_rospy.core.is_initialized.return_value = initialized
    mock_rospy.Time.return_value = MagicMock()
    mock_rospy.Duration.return_value = MagicMock()
    mock_rospy.wait_for_message.side_effect = lambda t, mt, timeout: make_gripper_msg(0.0)


def _make_buffer(available=True):
    """构造 mock tf2 Buffer，can_transform 返回 available。"""
    buffer = MagicMock()
    buffer.can_transform.return_value = available
    buffer.lookup_transform.return_value = make_transform_stamped(0.0, 0.0, 0.0, 0, 0, 0, 1.0)
    return buffer


@patch("sim_teleop.pose.tf_source.rospy")
def test_connect_initializes_node_if_needed(mock_rospy):
    _setup_mock_rospy(mock_rospy, initialized=False)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        buffer=_make_buffer(available=True),
    )
    source.connect()
    mock_rospy.init_node.assert_called_once()


@patch("sim_teleop.pose.tf_source.rospy")
def test_connect_skips_init_if_already_initialized(mock_rospy):
    _setup_mock_rospy(mock_rospy, initialized=True)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        buffer=_make_buffer(available=True),
    )
    source.connect()
    mock_rospy.init_node.assert_not_called()


@patch("sim_teleop.pose.tf_source.rospy")
def test_connect_raises_when_transform_unavailable(mock_rospy):
    """TF 变换在超时内不可用时 connect 应报错。"""
    _setup_mock_rospy(mock_rospy)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        buffer=_make_buffer(available=False),
    )
    with pytest.raises(RuntimeError, match="transform"):
        source.connect()


@patch("sim_teleop.pose.tf_source.rospy")
def test_connect_subscribes_gripper(mock_rospy):
    _setup_mock_rospy(mock_rospy)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        buffer=_make_buffer(available=True),
    )
    source.connect()
    topics = [c.args[0] for c in mock_rospy.Subscriber.call_args_list]
    assert "/gripper_l/data" in topics


@patch("sim_teleop.pose.tf_source.rospy")
def test_disconnect_unsubscribes(mock_rospy):
    _setup_mock_rospy(mock_rospy)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        buffer=_make_buffer(available=True),
    )
    source.connect()
    mock_sub = MagicMock()
    source._sub_gripper = mock_sub
    source.disconnect()
    mock_sub.unregister.assert_called_once()


# ── PoseMonitor ──────────────────────────────────────────────────


def test_monitor_records_frame_jumps():
    """连续 get_latest_pose 之间，PoseMonitor 记录帧间跳变。"""
    buffer = MagicMock()
    buffer.can_transform.return_value = True
    buffer.lookup_transform.return_value = make_transform_stamped(0.0, 0.0, 0.0, 0, 0, 0, 1.0)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L",
        monitor_interval=5, buffer=buffer,
    )

    source.get_latest_pose()  # 首帧：无前帧，不记录
    buffer.lookup_transform.return_value = make_transform_stamped(0.01, 0.0, 0.0, 0, 0, 0, 1.0)
    source.get_latest_pose()  # 第二帧：记录一次跳变
    buffer.lookup_transform.return_value = make_transform_stamped(0.03, 0.0, 0.0, 0, 0, 0, 1.0)
    source.get_latest_pose()  # 第三帧：记录第二次跳变

    assert source._monitor._frame_count == 2  # 3 帧产生 2 次跳变
    np.testing.assert_allclose(source._monitor._pos_jumps[-1], 0.02, atol=1e-9)


# ── PikaSenseTeleoperator 互换性 ─────────────────────────────────


def test_teleoperator_works_with_tf_source():
    """TFPoseSource 能驱动 PikaSenseTeleoperator（增量计算正常）。"""
    buffer = MagicMock()
    buffer.can_transform.return_value = True
    buffer.lookup_transform.return_value = make_transform_stamped(0.0, 0.0, 0.2, 0, 0, 0, 1.0)
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L", buffer=buffer
    )

    with patch("sim_teleop.pose.tf_source.rospy") as mock_rospy:
        _setup_mock_rospy(mock_rospy)
        teleop = PikaSenseTeleoperator(source)
        teleop.connect()

    source._gripper_callback(make_gripper_msg(0.049))

    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.0, 0.0, 0.0], atol=1e-10)
    assert action["gripper"] == pytest.approx(0.5)

    buffer.lookup_transform.return_value = make_transform_stamped(0.1, 0.0, 0.2, 0, 0, 0, 1.0)
    action = teleop.get_action()
    np.testing.assert_allclose(action["delta_pos"], [0.1, 0.0, 0.0], atol=1e-10)


# ── 静止输入特性（stationary → no command）──────────────────────


def test_stationary_tf_input_yields_zero_command():
    """tracker 静止时（TF 位姿不变），增量应为零——增量控制的核心契约。

    这是切换到 TF（get_code 纯光学）路径后的回归保护：确认稳定输入
    不会产生任何驱动机械臂的指令（即静止 pika → 静止机械臂）。
    """
    buffer = MagicMock()
    buffer.can_transform.return_value = True
    # 固定位姿（tracker 静放桌面）
    stationary = make_transform_stamped(0.15, -0.10, 0.05, 0.0, 0.0, 0.0, 1.0)
    buffer.lookup_transform.return_value = stationary
    source = TFPoseSource(
        side="left", parent_frame="base_link", child_frame="L", buffer=buffer
    )
    source._gripper_callback(make_gripper_msg(0.05))
    teleop = PikaSenseTeleoperator(source)

    deltas = []
    for _ in range(50):
        action = teleop.get_action()
        deltas.append(np.linalg.norm(action["delta_pos"]))

    assert max(deltas) < 1e-9, (
        f"Stationary input produced non-zero command: max |delta_pos|={max(deltas):.2e}"
    )
