"""SimRobot 单元测试。

验证 LeRobot Robot 接口实现、send_action 返回关节角度（ADR-0001）、
Result 计算 + IK 管线（ADR-0002）。
"""

import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.robots.sim_robot import SimRobot

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def robot():
    """创建并连接的 SimRobot。"""
    robot = SimRobot(TEST_ARM_XML)
    robot.connect()
    yield robot
    robot.disconnect()


class TestInterface:
    def test_is_connected_after_connect(self, robot):
        assert robot.is_connected

    def test_not_connected_after_disconnect(self):
        robot = SimRobot(TEST_ARM_XML)
        robot.connect()
        robot.disconnect()
        assert not robot.is_connected

    def test_is_calibrated_always_true(self, robot):
        assert robot.is_calibrated

    def test_observation_features_has_joint_keys(self, robot):
        features = robot.observation_features
        assert "joint1.pos" in features
        assert "joint6.pos" in features

    def test_action_features_has_joint_keys(self, robot):
        features = robot.action_features
        assert "joint1.pos" in features
        assert "joint6.pos" in features

    def test_features_are_float(self, robot):
        assert robot.observation_features["joint1.pos"] is float
        assert robot.action_features["joint1.pos"] is float


class TestObservation:
    def test_returns_dict_with_6_joints(self, robot):
        obs = robot.get_observation()
        assert len(obs) == 6
        for v in obs.values():
            assert isinstance(v, float)

    def test_observation_at_start_near_zero(self, robot):
        obs = robot.get_observation()
        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            assert abs(obs[f"{name}.pos"]) < 0.1, f"{name} not near zero: {obs[f'{name}.pos']}"


class TestSendAction:
    def test_returns_joint_angles(self, robot):
        """send_action 返回关节角度字典（ADR-0001）。"""
        action = {
            "delta_pos": np.array([0.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)
        assert len(result) == 6
        for key in result:
            assert key.endswith(".pos")
            assert isinstance(result[key], float)

    def test_identity_delta_returns_near_current(self, robot):
        """ΔT ≈ I 时，返回的关节角度接近当前状态。"""
        obs = robot.get_observation()

        action = {
            "delta_pos": np.array([0.0, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)

        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            key = f"{name}.pos"
            assert abs(result[key] - obs[key]) < 0.05, (
                f"{name}: result={result[key]} obs={obs[key]}"
            )

    def test_nonzero_delta_changes_joints(self, robot):
        """非零 ΔT 应导致关节角度变化。"""
        obs_before = robot.get_observation()

        action = {
            "delta_pos": np.array([0.05, 0.0, -0.02]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        result = robot.send_action(action)

        # 至少有一个关节角度应明显改变
        changed = False
        for name in ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]:
            key = f"{name}.pos"
            if abs(result[key] - obs_before[key]) > 0.01:
                changed = True
        assert changed, "关节角度未因非零 ΔT 而变化"


class TestSceneConfigLoad:
    """SimRobot 从场景配置加载（Issue 003）。"""

    @pytest.fixture
    def scene_config(self):
        return {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {
                    "single": {
                        "ee_body": "hand",
                        "joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                    },
                },
            },
            "scene": {},
        }

    def test_connect_with_scene_config(self, scene_config):
        robot = SimRobot(scene_config=scene_config)
        robot.connect()
        assert robot.is_connected
        obs = robot.get_observation()
        assert len(obs) == 6
        robot.disconnect()

    def test_observation_keys_reflect_scene_config(self, scene_config):
        robot = SimRobot(scene_config=scene_config)
        robot.connect()
        obs = robot.get_observation()
        assert "joint1.pos" in obs
        assert "joint6.pos" in obs
        robot.disconnect()

    def test_auto_detects_joints_from_model(self):
        """不指定 joints 时，从场景元数据自动提取。"""
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "arms": {"single": {"ee_body": "hand"}},
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        obs = robot.get_observation()
        assert len(obs) == 6
        robot.disconnect()

    def test_mjcf_path_or_scene_config_required(self):
        with pytest.raises(ValueError, match="必须提供"):
            SimRobot()

    def test_dual_arm_scene_config_loads(self):
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "dual",
                "dual_arm_layout": {
                    "left": {"pos": [-0.3, 0.3, 0.0]},
                    "right": {"pos": [-0.3, -0.3, 0.0]},
                },
                "arms": {
                    "left": {"ee_body": "hand"},
                    "right": {"ee_body": "hand"},
                },
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        obs = robot.get_observation()
        assert "joint1_l.pos" in obs
        robot.disconnect()


class TestDualArmControl:
    """双臂控制：SimRobot 同时控制两臂，返回 12 维关节角度（Issue 009）。"""

    @pytest.fixture
    def dual_robot(self):
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "dual",
                "dual_arm_layout": {
                    "left": {"pos": [-0.3, 0.3, 0.0]},
                    "right": {"pos": [-0.3, -0.3, 0.0]},
                },
                "arms": {
                    "left": {
                        "ee_body": "hand",
                        "joints": ["joint1_l", "joint2_l", "joint3_l",
                                   "joint4_l", "joint5_l", "joint6_l"],
                    },
                    "right": {
                        "ee_body": "hand",
                        "joints": ["joint1_r", "joint2_r", "joint3_r",
                                   "joint4_r", "joint5_r", "joint6_r"],
                    },
                },
                "reset": {
                    "type": "smooth_home",
                    "duration_s": 0.2,
                    "home_qpos": {"left": [0.0] * 6, "right": [0.0] * 6},
                },
            },
            "scene": {},
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        yield robot
        robot.disconnect()

    def test_observation_has_12_joints(self, dual_robot):
        """双臂 observation 包含 12 个关节（6×2）。"""
        obs = dual_robot.get_observation()
        assert len(obs) == 12
        assert "joint1_l.pos" in obs
        assert "joint6_r.pos" in obs

    def test_action_features_has_12_joints(self, dual_robot):
        """双臂 action_features 包含 12 个关节。"""
        features = dual_robot.action_features
        assert len(features) == 12

    def test_send_action_per_arm_returns_12(self, dual_robot):
        """per-arm action 格式：{"left": {...}, "right": {...}} 返回 12 维。"""
        action = {
            "left": {
                "delta_pos": np.array([0.02, 0.0, 0.0]),
                "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "gripper": 0.5,
            },
            "right": {
                "delta_pos": np.array([-0.02, 0.0, 0.0]),
                "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "gripper": 0.3,
            },
        }
        result = dual_robot.send_action(action)
        assert len(result) == 12
        for key, val in result.items():
            assert key.endswith(".pos")
            assert np.isfinite(val)

    def test_send_action_arms_independent(self, dual_robot):
        """左臂运动不影响右臂目标（两臂 IK 独立）。"""
        action_left = {
            "left": {
                "delta_pos": np.array([0.05, 0.0, 0.0]),
                "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "gripper": 0.5,
            },
            "right": {
                "delta_pos": np.array([0.0, 0.0, 0.0]),
                "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "gripper": 0.5,
            },
        }
        result = dual_robot.send_action(action_left)
        left_vals = [v for k, v in result.items() if "_l.pos" in k]
        right_vals = [v for k, v in result.items() if "_r.pos" in k]
        assert any(abs(v) > 0.01 for v in left_vals), "左臂未响应左臂 delta"
        assert all(abs(v) < 0.05 for v in right_vals), "右臂不应受左臂 delta 影响"

    def test_reset_reference_locks_both_arms(self, dual_robot):
        """reset_reference 同时锁定两臂的 T_zero。"""
        dual_robot.reset_reference()
        # send_action 不会因 T_zero=None 报错
        action = {
            "left": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                     "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]), "gripper": 0.5},
            "right": {"delta_pos": np.array([0.0, 0.0, 0.0]),
                      "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]), "gripper": 0.5},
        }
        result = dual_robot.send_action(action)
        assert len(result) == 12


class TestReset:
    """SimRobot.reset() — 平滑归位 + 物体重置 + 重锁 T_zero (Issue 005)。"""

    @pytest.fixture
    def scene_robot(self):
        """SimRobot 带场景配置（含物体 + reset 配置）。"""
        cfg = {
            "robot": {
                "mjcf_path": TEST_ARM_XML,
                "mode": "single",
                "sim_freq": 500,
                "arms": {
                    "single": {
                        "ee_body": "hand",
                        "joints": [
                            "joint1", "joint2", "joint3",
                            "joint4", "joint5", "joint6",
                        ],
                    },
                },
                "reset": {
                    "type": "smooth_home",
                    "duration_s": 0.3,
                    "home_qpos": {"single": [0.0] * 6},
                },
            },
            "scene": {
                "table": {"enabled": True, "size": [0.8, 1.0, 0.02], "pos": [0.3, 0.0, 0.75]},
                "objects": [
                    {
                        "name": "test_cube",
                        "type": "box",
                        "size": [0.04, 0.04, 0.04],
                        "pos": [0.3, 0.0, 0.8],
                    },
                ],
            },
        }
        robot = SimRobot(scene_config=cfg)
        robot.connect()
        yield robot
        robot.disconnect()

    def test_reset_returns_arms_to_initial_state(self, scene_robot):
        """reset 后臂关节和物体都回到初始状态。"""
        scene_robot.reset(duration_s=0.2)

        obs = scene_robot.get_observation()
        for key, val in obs.items():
            assert abs(val) < 0.1, f"{key} not near zero after reset: {val}"

    def test_reset_zeros_arm_joints(self, scene_robot):
        """reset 后机械臂关节回到 home_qpos（零位）。"""
        action = {
            "delta_pos": np.array([0.05, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        scene_robot.send_action(action)
        time.sleep(0.2)

        scene_robot.reset(duration_s=0.3)

        obs = scene_robot.get_observation()
        for key, val in obs.items():
            assert abs(val) < 0.05, f"{key} not near zero after reset: {val}"

    def test_reset_restores_object_position(self, scene_robot):
        """reset 后物体回到 YAML 配置的初始位置。"""
        model = scene_robot._model
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "test_cube")
        adr = model.jnt_qposadr[jid]

        snap = scene_robot._sim_thread.get_snapshot()
        displaced = snap.qpos.copy()
        displaced[adr:adr + 3] = [0.8, 0.5, 0.3]
        scene_robot._sim_thread.reset_state(displaced)

        scene_robot.reset(duration_s=0.2)

        snap = scene_robot._sim_thread.get_snapshot()
        np.testing.assert_allclose(
            snap.qpos[adr:adr + 3], [0.3, 0.0, 0.8], atol=1e-2
        )

    def test_reset_zeros_all_velocities(self, scene_robot):
        """reset 后臂关节速度归零（物体受重力影响会有速度）。"""
        model = scene_robot._model
        arm_joint_names = list(scene_robot.action_features.keys())

        # 通过关节名获取 DOF 地址（公开 MuJoCo API）
        arm_dof_adrs = []
        for name in arm_joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name.removesuffix(".pos"))
            arm_dof_adrs.append(model.jnt_dofadr[jid])

        snap = scene_robot._sim_thread.get_snapshot()
        displaced_vel = np.zeros(model.nv)
        for dof_adr in arm_dof_adrs:
            displaced_vel[dof_adr] = 1.0
        scene_robot._sim_thread.reset_state(snap.qpos.copy(), displaced_vel)

        scene_robot.reset(duration_s=0.2)

        snap = scene_robot._sim_thread.get_snapshot()
        arm_qvel = snap.qvel[arm_dof_adrs]
        np.testing.assert_allclose(arm_qvel, 0.0, atol=0.1)

    def test_reset_relocks_t_zero(self, scene_robot):
        """reset 后 T_zero 反映归位后的 TCP 位姿（与运动中不同）。"""
        # 用非零 ΔT 驱动臂运动，等待 sim thread 步进
        scene_robot.send_action({
            "delta_pos": np.array([0.05, 0.02, 0.01]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        })
        time.sleep(0.3)

        # 运动中重新锁定 T_zero 到当前（偏移后）位姿
        scene_robot.reset_reference()
        t_zero_before = scene_robot._T_zero.copy()

        # reset 归位后 T_zero 应反映 home 位姿
        scene_robot.reset(duration_s=0.3)

        assert scene_robot._T_zero is not None
        assert not np.allclose(scene_robot._T_zero, t_zero_before), (
            "T_zero 未被重新计算——reset 后应反映归位后的 TCP 位姿"
        )

    def test_reset_uses_config_duration(self, scene_robot):
        """不传 duration_s 时使用 YAML 配置中的 reset.duration_s。"""
        start = time.perf_counter()
        scene_robot.reset()
        elapsed = time.perf_counter() - start
        assert elapsed >= 0.25, f"reset took only {elapsed:.3f}s, config duration_s=0.3"
        assert elapsed < 1.0, f"reset took {elapsed:.3f}s, may be hanging"

    def test_reset_without_objects(self, robot):
        """没有物体的场景也能 reset（直连 MJCF 模式）。"""
        action = {
            "delta_pos": np.array([0.03, 0.0, 0.0]),
            "delta_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "gripper": 0.5,
        }
        robot.send_action(action)
        time.sleep(0.1)

        robot.reset(duration_s=0.2)

        obs = robot.get_observation()
        for key, val in obs.items():
            assert abs(val) < 0.05

