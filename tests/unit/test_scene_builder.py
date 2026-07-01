"""scene/builder.py 单元测试。

验证三层场景组装（基础环境 + 机械臂 + 任务物体）。
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.scene.builder import SceneBuilder
from sim_teleop.scene.objects import SceneConfig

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


@pytest.fixture
def built_dual():
    """构建并返回双臂场景 (model, meta)。"""
    builder = SceneBuilder(_make_dual_config())
    return builder.build()


class TestDualArmScene:
    def test_builds_valid_model(self, built_dual):
        model, _ = built_dual
        assert model is not None
        assert isinstance(model, mujoco.MjModel)

    def test_has_dual_arm_bodies(self, built_dual):
        model, _ = built_dual
        left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_l")
        right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_r")
        assert left_id >= 0
        assert right_id >= 0

    def test_has_tcp_sites(self, built_dual):
        model, meta = built_dual
        for side in ("left", "right"):
            tcp_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites[side]
            )
            assert tcp_id >= 0, f"TCP site for {side} not found"

    def test_has_actuators(self, built_dual):
        model, _ = built_dual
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

    def test_has_ground_plane(self, built_dual):
        model, _ = built_dual
        has_plane = any(
            model.geom(i).type == mujoco.mjtGeom.mjGEOM_PLANE
            for i in range(model.ngeom)
        )
        assert has_plane

    def test_has_gravity(self, built_dual):
        model, _ = built_dual
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81], atol=1e-4)

    def test_base_positions_correct(self, built_dual):
        model, _ = built_dual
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
        scene_cfg = SceneConfig.from_dict({
            "objects": [
                {
                    "name": "test_gear",
                    "type": "mesh",
                    "mesh_path": "test_gear.stl",
                    "pos": [0.3, 0.0, 0.8],
                    "scale": [0.5, 0.5, 0.5],
                },
            ],
        })
        scene_xml = scene_cfg.to_xml()
        asset_xml = scene_cfg.to_asset_xml()
        assert 'type="mesh"' in scene_xml
        assert 'mesh="test_gear"' in scene_xml
        assert "<mesh" in asset_xml
        assert 'file="test_gear.stl"' in asset_xml


class TestObjectPlacementVerification:
    """AC #5: 验证场景构建后物体的数量、位置和几何类型。"""

    def test_object_count_matches_config(self):
        """配置 N 个物体时，场景中恰好有 N 个对应 body。"""
        cfg = _make_dual_config(with_objects=True)
        cfg["scene"]["objects"] = [
            {"name": "cube_a", "type": "box", "size": [0.04, 0.04, 0.04], "pos": [0.3, -0.1, 0.8]},
            {"name": "cube_b", "type": "box", "size": [0.04, 0.04, 0.04], "pos": [0.3, 0.1, 0.8]},
            {"name": "ball_c", "type": "sphere", "size": [0.03], "pos": [0.4, 0.0, 0.8]},
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        for name in ("cube_a", "cube_b", "ball_c"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert bid >= 0, f"body '{name}' not found in scene"

    def test_object_positions_match_config(self):
        """物体 body 在模型中的世界坐标位置与 YAML 配置一致。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"] = [
            {"name": "pos_check", "type": "box", "size": [0.04, 0.04, 0.04],
             "pos": [0.35, -0.12, 0.82]},
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pos_check")
        np.testing.assert_allclose(model.body_pos[bid], [0.35, -0.12, 0.82], atol=1e-6)

    def test_object_geom_types_match_config(self):
        """物体的 geom 类型与 YAML 声明一致（box / sphere / cylinder）。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"] = [
            {"name": "g_box", "type": "box", "size": [0.04, 0.04, 0.04], "pos": [0.3, 0, 0.8]},
            {"name": "g_sphere", "type": "sphere", "size": [0.03], "pos": [0.4, 0, 0.8]},
            {"name": "g_cyl", "type": "cylinder", "size": [0.02, 0.05], "pos": [0.5, 0, 0.8]},
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        for name, expected_type in [
            ("g_box", mujoco.mjtGeom.mjGEOM_BOX),
            ("g_sphere", mujoco.mjtGeom.mjGEOM_SPHERE),
            ("g_cyl", mujoco.mjtGeom.mjGEOM_CYLINDER),
        ]:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert bid >= 0, f"body '{name}' not found"
            geom_id = model.body_geomadr[bid]
            assert model.geom_type[geom_id] == expected_type, (
                f"{name}: expected geom type {expected_type}, "
                f"got {model.geom_type[geom_id]}"
            )

    def test_dynamic_object_has_free_joint(self):
        """dynamic=True 的物体在模型中有 free joint。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"] = [
            {"name": "dyn_cube", "type": "box", "size": [0.04, 0.04, 0.04],
             "pos": [0.3, 0, 0.8], "dynamic": True},
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dyn_cube")
        assert bid >= 0, "dynamic object body not found"
        jnt_adr = model.body_jntadr[bid]
        assert jnt_adr >= 0, "no joint on dynamic object body"
        assert model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE

    def test_static_object_has_no_joint(self):
        """dynamic=False 的物体在模型中无关节。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"] = [
            {"name": "static_wall", "type": "box", "size": [0.5, 0.5, 0.01],
             "pos": [0.0, 0.0, 0.5], "dynamic": False},
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "static_wall")
        assert bid >= 0, "static object body not found"
        assert model.body_jntadr[bid] == -1, "static object should have no joint"

    def test_table_position_matches_config(self):
        """桌面 body 的世界坐标位置与 YAML 配置一致。"""
        cfg = _make_dual_config()
        cfg["scene"]["table"] = {
            "enabled": True, "size": [0.8, 1.0, 0.02], "pos": [0.35, 0.1, 0.72],
        }
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
        np.testing.assert_allclose(model.body_pos[bid], [0.35, 0.1, 0.72], atol=1e-6)

    def test_multiple_objects_all_present(self):
        """多物体场景中所有物体都在模型中存在。"""
        cfg = _make_dual_config()
        cfg["scene"]["objects"] = [
            {"name": f"obj_{i}", "type": "box", "size": [0.02, 0.02, 0.02],
             "pos": [0.3 + 0.05 * i, 0.0, 0.8]}
            for i in range(5)
        ]
        builder = SceneBuilder(cfg)
        model, _ = builder.build()

        for i in range(5):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}")
            assert bid >= 0, f"obj_{i} missing from scene"
