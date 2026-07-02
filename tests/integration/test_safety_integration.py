"""SimThread + SimRobot 安全集成测试。

验证安全监控器正确接线到 sim 线程和 send_action，
而非仅独立测试监控类本身。
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot
from sim_teleop.safety.collision_monitor import CollisionMonitor
from sim_teleop.safety.config import SafetyConfig
from sim_teleop.safety.joint_limits import JointLimitMonitor
from sim_teleop.sim.sim_thread import SimThread

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

pytestmark = pytest.mark.integration


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_path(TEST_ARM_XML)


class TestSimThreadJointLimitIntegration:
    """SimThread 每隔 N 步检查关节超限。"""

    def test_joint_limit_monitor_property_is_set(self, model):
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        sim = SimThread(
            model,
            joint_limit_monitor=monitor,
            safety_check_interval=1,
        )
        assert sim._joint_limit_monitor is monitor
        sim.stop()

    def test_joint_violation_logged_when_limit_exceeded(
        self, model, caplog
    ):
        """驱动关节超限后 sim 线程应记录 WARNING。"""
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        sim = SimThread(
            model,
            joint_limit_monitor=monitor,
            safety_check_interval=1,
        )
        sim.start()

        # 直接写超限的 qpos（绕过 PD 控制器）
        over_qpos = model.qpos0.copy()
        over_qpos[0] = 10.0  # joint1 range is [-3.14, 3.14]
        sim.reset_state(over_qpos)

        with caplog.at_level("WARNING"):
            time.sleep(0.05)
        sim.stop()

        joint_warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "Joint limit" in r.message
        ]
        assert len(joint_warnings) > 0, "No joint limit WARNING logged"

    def test_no_warning_when_within_limits(self, model, caplog):
        """正常范围内无超限 WARNING。"""
        monitor = JointLimitMonitor(model, JOINT_NAMES)
        sim = SimThread(
            model,
            joint_limit_monitor=monitor,
            safety_check_interval=1,
        )
        with caplog.at_level("WARNING"):
            sim.start()
            time.sleep(0.05)
            sim.stop()

        joint_warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "Joint limit" in r.message
        ]
        assert len(joint_warnings) == 0

    def test_debug_qpos_without_monitor(self, model, caplog):
        """无 joint_limit_monitor 时，debug_qpos_adr 仍应输出 DEBUG 日志。"""
        qpos_adr = np.array([0, 1, 2, 3, 4, 5], dtype=int)
        sim = SimThread(
            model,
            debug_log_interval=1,
            debug_qpos_adr=qpos_adr,
        )
        with caplog.at_level("DEBUG"):
            sim.start()
            time.sleep(0.05)
            sim.stop()

        qpos_debugs = [
            r for r in caplog.records
            if r.levelname == "DEBUG" and "Sim qpos" in r.message
        ]
        assert len(qpos_debugs) > 0, "DEBUG qpos not logged without monitor"

    def test_debug_log_includes_target_qpos(self, model, caplog):
        """Issue 008 spec 第 18 行：DEBUG 应同时记录目标位姿（target qpos）。

        sim 线程每次 set_target_qpos 下发的目标此前从未记入 DEBUG。
        """
        qpos_adr = np.array([0, 1, 2, 3, 4, 5], dtype=int)
        sim = SimThread(
            model,
            debug_log_interval=1,
            debug_qpos_adr=qpos_adr,
        )
        target = model.qpos0.copy()
        target[:6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        sim.set_target_qpos(target)

        with caplog.at_level("DEBUG"):
            sim.start()
            time.sleep(0.05)
            sim.stop()

        debugs = [
            r for r in caplog.records
            if r.levelname == "DEBUG" and "Sim qpos" in r.message
        ]
        assert len(debugs) > 0
        assert "target" in debugs[0].message

    def test_no_debug_log_when_qpos_adr_none(self, model, caplog):
        """debug_qpos_adr=None 时不记 DEBUG qpos 日志。

        Issue 008 review N1：此前的 fallback（debug_adr 回退到
        joint_limit_monitor.qpos_adr）已删除——该分支未覆盖且与 docstring
        「独立于 safety monitor」自相矛盾。此处固化删除后的行为契约。
        """
        sim = SimThread(model, debug_log_interval=1)  # debug_qpos_adr 默认 None
        with caplog.at_level("DEBUG"):
            sim.start()
            time.sleep(0.05)
            sim.stop()

        qpos_debugs = [
            r for r in caplog.records
            if r.levelname == "DEBUG" and "Sim qpos" in r.message
        ]
        assert len(qpos_debugs) == 0, "不应在 debug_qpos_adr=None 时记 DEBUG qpos"


class TestSimThreadCollisionIntegration:
    """SimThread 每隔 N 步检查碰撞穿透。"""

    def test_collision_monitor_property_is_set(self, model):
        monitor = CollisionMonitor(model)
        sim = SimThread(
            model,
            collision_monitor=monitor,
            safety_check_interval=1,
        )
        assert sim._collision_monitor is monitor
        sim.stop()

    def test_penetration_warning_logged(self, caplog):
        """sim 线程检测到穿透应记录含物体名/深度的 'Penetration' WARNING。

        Issue 008 review HARD：穿透 WARNING 文案此前无断言。
        """
        xml = """
        <mujoco model="penetration_warn">
          <option timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <geom name="box_a" type="box" size="0.1 0.1 0.1" pos="0 0 0"/>
            <body name="body_b" pos="0.05 0 0">
              <freejoint/>
              <geom name="box_b" type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        pen_model = mujoco.MjModel.from_xml_string(xml)
        monitor = CollisionMonitor(pen_model, warning_threshold=0.001)
        sim = SimThread(
            pen_model,
            collision_monitor=monitor,
            safety_check_interval=1,
        )
        with caplog.at_level("WARNING"):
            sim.start()
            time.sleep(0.05)
            sim.stop()

        pen_warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "Penetration" in r.message
        ]
        assert len(pen_warnings) > 0, "No penetration WARNING logged"
        # 文案应含物体名与深度
        msg = pen_warnings[0].message
        assert "box_a" in msg or "box_b" in msg
        assert "depth=" in msg


class TestSimRobotSafetyIntegration:
    """SimRobot.connect() 正确创建监控器并传给 SimThread。"""

    @pytest.fixture
    def robot(self):
        robot = SimRobot(TEST_ARM_XML)
        robot.connect()
        yield robot
        robot.disconnect()

    def test_joint_limit_monitor_created_on_connect(self, robot):
        assert robot._joint_limit_monitor is not None
        assert isinstance(robot._joint_limit_monitor, JointLimitMonitor)

    def test_collision_monitor_created_on_connect(self, robot):
        assert robot._collision_monitor is not None
        assert isinstance(robot._collision_monitor, CollisionMonitor)

    def test_monitors_passed_to_sim_thread(self, robot):
        assert robot._sim_thread._joint_limit_monitor is robot._joint_limit_monitor
        assert robot._sim_thread._collision_monitor is robot._collision_monitor

    def test_send_action_checks_joint_limits(self, robot, caplog):
        """send_action 的 IK 输出预检应检测超限并记录 WARNING。"""
        # 关闭默认 qpos_adr 来强制 T_zero，然后用极端 delta 驱动 IK 超限
        robot.reset_reference()

        # 连续用极端 delta 驱动，直到 IK 输出至少一个超限关节
        action = {
            "delta_pos": np.array([10.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        with caplog.at_level("WARNING"):
            for _ in range(5):
                robot.send_action(action)

        joint_warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "Joint limit" in r.message
        ]
        assert len(joint_warnings) > 0, (
            "send_action with extreme delta should trigger joint limit WARNING"
        )

    def test_safety_disabled_no_monitors(self):
        """safety_config 全部禁用时，不应创建监控器。"""
        robot = SimRobot(
            TEST_ARM_XML,
            safety_config=SafetyConfig(
                joint_limits_enabled=False,
                collision_enabled=False,
            ),
        )
        robot.connect()
        assert robot._joint_limit_monitor is None
        assert robot._collision_monitor is None
        robot.disconnect()

    def test_safety_config_from_scene_config(self):
        """scene_config 中的 safety 段应被解析。"""
        scene_config = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {"single": {"ee_body": "hand"}},
                "safety": {
                    "joint_limits": {"enabled": False},
                    "collision_monitor": {"enabled": True},
                },
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=scene_config)
        robot.connect()
        assert robot._joint_limit_monitor is None
        assert robot._collision_monitor is not None
        robot.disconnect()

    def test_ik_timing_logged_at_intervals(self, robot, caplog):
        """IK 求解时间在配置间隔后应记录 DEBUG。"""
        robot._ik_call_count = 0
        robot._safety_config.ik_log_interval = 3
        action = {
            "delta_pos": np.array([0.01, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        with caplog.at_level("DEBUG"):
            for _ in range(3):
                robot.send_action(action)

        ik_debugs = [
            r for r in caplog.records
            if r.levelname == "DEBUG" and "IK solve" in r.message
        ]
        assert len(ik_debugs) >= 1, "IK solve timing not logged at interval"

    def test_ik_debug_includes_target_quat(self, robot, caplog):
        """IK DEBUG 日志应包含 target_quat。"""
        robot._ik_call_count = 0
        robot._safety_config.ik_log_interval = 1
        action = {
            "delta_pos": np.array([0.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        with caplog.at_level("DEBUG"):
            robot.send_action(action)

        ik_debugs = [
            r for r in caplog.records
            if r.levelname == "DEBUG" and "IK solve" in r.message
        ]
        assert len(ik_debugs) >= 1
        assert "target_quat" in ik_debugs[0].message

    def test_safety_config_from_yaml_path(self, tmp_path):
        """YAML 文件路径形式的 scene_config 也应解析 safety 段。"""
        import yaml

        yaml_content = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {"single": {"ee_body": "hand"}},
                "safety": {
                    "joint_limits": {"enabled": False},
                    "collision_monitor": {"enabled": False},
                },
            },
            "scene": {},
        }
        yaml_file = tmp_path / "test_scene.yaml"
        yaml_file.write_text(yaml.dump(yaml_content))

        robot = SimRobot(scene_config=str(yaml_file))
        robot.connect()
        assert robot._joint_limit_monitor is None
        assert robot._collision_monitor is None
        robot.disconnect()
