"""scene/builder.py 单元测试。

验证三层场景组装（基础环境 + 机械臂 + 任务物体）。
"""

from pathlib import Path

import mujoco
import numpy as np

from sim_teleop.scene.builder import SceneBuilder

TEST_ARM = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def _make_dual_config(mjcf_path=TEST_ARM, with_objects=True, with_table=True):
    """构建测试用的双臂场景配置。"""
    objects = [
        {
            "name": "red_cube",
            "type": "box",
            "size": [0.04, 0.04, 0.04],
            "pos": [0.3, -0.1, 0.8],
            "color": [0.8, 0.1, 0.1, 1.0],
            "friction": [1.0, 0.005, 0.0001],
        },
    ] if with_objects else []

    return {
        "robot": {
            "mjcf_path": mjcf_path,
            "mode": "dual",
            "dual_arm_layout": {
                "left": {"pos": [-0.3, 0.3, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]},
                "right": {"pos": [-0.3, -0.3, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]},
            },
            "arms": {
                "left": {"ee_body": "hand", "joints": [
                    "joint1_l", "joint2_l", "joint3_l", "joint4_l", "joint5_l", "joint6_l",
                ]},
                "right": {"ee_body": "hand", "joints": [
                    "joint1_r", "joint2_r", "joint3_r", "joint4_r", "joint5_r", "joint6_r",
                ]},
            },
            "actuator_defaults": {"kp": 200, "kv": 5},
            "sim_freq": 500,
        },
        "scene": {
            "table": {"enabled": with_table, "size": [0.8, 1.0, 0.02], "pos": [0.3, 0.0, 0.75]},
            "objects": objects,
        },
    }


def _make_single_config(mjcf_path=TEST_ARM):
    """构建测试用的单臂场景配置。"""
    return {
        "robot": {
            "mjcf_path": mjcf_path,
            "mode": "single",
            "arms": {
                "single": {"ee_body": "hand", "joints": [
                    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
                ]},
            },
            "actuator_defaults": {"kp": 200, "kv": 5},
            "sim_freq": 500,
        },
        "scene": {},
    }


class TestDualArmScene:
    def test_builds_valid_model(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, meta = builder.build()
        assert model is not None
        assert isinstance(model, mujoco.MjModel)

    def test_has_dual_arm_bodies(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_l")
        right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_r")
        assert left_id >= 0
        assert right_id >= 0

    def test_has_tcp_sites(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, meta = builder.build()
        for side in ("left", "right"):
            tcp_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites[side]
            )
            assert tcp_id >= 0, f"TCP site for {side} not found"

    def test_has_actuators(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        # 6 actuators per arm × 2
        assert model.nu == 12

    def test_has_table_body(self):
        cfg = _make_dual_config(with_table=True)
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
        assert table_id >= 0

    def test_has_task_objects(self):
        cfg = _make_dual_config(with_objects=True)
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        assert cube_id >= 0

    def test_has_ground_plane(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        # Ground plane is a geom in worldbody
        has_plane = False
        for i in range(model.ngeom):
            if model.geom(i).type == mujoco.mjtGeom.mjGEOM_PLANE:
                has_plane = True
                break
        assert has_plane

    def test_has_gravity(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-4)

    def test_base_positions_correct(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_l")
        right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_r")
        np.testing.assert_allclose(model.body_pos[left_id], [-0.3, 0.3, 0.0], atol=1e-6)
        np.testing.assert_allclose(model.body_pos[right_id], [-0.3, -0.3, 0.0], atol=1e-6)


class TestSingleArmScene:
    def test_builds_valid_model(self):
        cfg = _make_single_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        assert model is not None

    def test_has_single_arm_joints(self):
        cfg = _make_single_config()
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        j1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")
        assert j1 >= 0

    def test_tcp_site(self):
        cfg = _make_single_config()
        builder = SceneBuilder(cfg)
        model, meta = builder.build()
        tcp_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["single"]
        )
        assert tcp_id >= 0


class TestSceneWithoutTable:
    def test_no_table_when_disabled(self):
        cfg = _make_dual_config(with_table=False)
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
        assert table_id < 0


class TestSceneWithoutObjects:
    def test_no_objects_when_empty(self):
        cfg = _make_dual_config(with_objects=False)
        builder = SceneBuilder(cfg)
        model, _ = builder.build()
        cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        assert cube_id < 0


class TestBuilderFromYamlFile:
    def test_from_yaml_file(self, tmp_path):
        import yaml

        cfg = _make_dual_config()
        yaml_path = tmp_path / "scene.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(cfg, f)

        builder = SceneBuilder.from_yaml(str(yaml_path))
        model, meta = builder.build()
        assert model is not None
        assert "left" in meta.tcp_sites


class TestUserJointOverride:
    def test_user_joints_override_autodetected(self):
        cfg = _make_dual_config()
        cfg["robot"]["arms"]["left"]["joints"] = [
            "joint2_l", "joint1_l", "joint3_l", "joint4_l", "joint5_l", "joint6_l",
        ]
        builder = SceneBuilder(cfg)
        _, meta = builder.build()
        assert meta.joint_names["left"][0] == "joint2_l"
        assert meta.joint_names["left"][1] == "joint1_l"


class TestGripperJointMetadata:
    def test_gripper_joint_in_metadata(self):
        cfg = _make_dual_config()
        cfg["robot"]["arms"]["left"]["gripper_joint"] = "gripper_joint_l"
        cfg["robot"]["arms"]["right"]["gripper_joint"] = "gripper_joint_r"
        builder = SceneBuilder(cfg)
        _, meta = builder.build()
        assert meta.gripper_joints["left"] == "gripper_joint_l"
        assert meta.gripper_joints["right"] == "gripper_joint_r"

    def test_no_gripper_joint_is_none(self):
        cfg = _make_dual_config()
        builder = SceneBuilder(cfg)
        _, meta = builder.build()
        assert meta.gripper_joints.get("left") is None


class TestMeshObjectInScene:
    def test_mesh_object_appears_in_scene_xml(self):
        """mesh 物体在生成的 XML 中正确声明 asset + body+geom。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"].append({
            "name": "test_gear",
            "type": "mesh",
            "mesh_path": "test_gear.stl",
            "pos": [0.3, 0.0, 0.8],
            "scale": [0.5, 0.5, 0.5],
        })
        builder = SceneBuilder(cfg)
        # Build 会尝试编译带 mesh 的 MJCF，文件不存在会失败
        # 所以这里只验证 SceneConfig 的 XML 生成
        scene_xml = builder._scene_cfg.to_xml()
        asset_xml = builder._scene_cfg.to_asset_xml()
        assert 'type="mesh"' in scene_xml
        assert 'mesh="test_gear"' in scene_xml
        assert "<mesh" in asset_xml
        assert 'file="test_gear.stl"' in asset_xml
