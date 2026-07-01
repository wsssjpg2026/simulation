"""scene/objects.py 单元测试。

验证声明式场景物体定义的创建、配置解析和 XML 生成。
"""


from sim_teleop.scene.objects import SceneConfig, SceneObject, TableConfig


class TestSceneObject:
    def test_create_box(self):
        obj = SceneObject(
            name="red_cube",
            type="box",
            size=[0.04, 0.04, 0.04],
            pos=[0.4, -0.15, 0.77],
        )
        assert obj.name == "red_cube"
        assert obj.type == "box"
        assert obj.color == [0.5, 0.5, 0.5, 1.0]

    def test_create_sphere(self):
        obj = SceneObject(
            name="ball",
            type="sphere",
            size=[0.03],
            pos=[0.3, 0.0, 0.8],
            color=[0.1, 0.1, 0.8, 1.0],
        )
        assert obj.type == "sphere"
        assert obj.color == [0.1, 0.1, 0.8, 1.0]

    def test_create_cylinder(self):
        obj = SceneObject(
            name="peg",
            type="cylinder",
            size=[0.01, 0.06],
            pos=[0.3, 0.1, 0.8],
        )
        assert obj.type == "cylinder"

    def test_from_dict(self):
        d = {
            "name": "blue_cube",
            "type": "box",
            "size": [0.04, 0.04, 0.04],
            "pos": [0.4, 0.15, 0.77],
            "color": [0.1, 0.1, 0.8, 1.0],
            "friction": [1.0, 0.005, 0.0001],
        }
        obj = SceneObject.from_dict(d)
        assert obj.name == "blue_cube"
        assert obj.color == [0.1, 0.1, 0.8, 1.0]
        assert obj.friction == [1.0, 0.005, 0.0001]

    def test_from_dict_defaults(self):
        d = {"name": "box1", "type": "box", "size": [0.1, 0.1, 0.1], "pos": [0, 0, 0.5]}
        obj = SceneObject.from_dict(d)
        assert obj.color == [0.5, 0.5, 0.5, 1.0]
        assert obj.friction is None

    def test_to_xml_box(self):
        obj = SceneObject(
            name="cube",
            type="box",
            size=[0.04, 0.04, 0.04],
            pos=[0.4, 0.0, 0.77],
            color=[0.8, 0.1, 0.1, 1.0],
        )
        xml = obj.to_xml()
        assert "cube" in xml
        assert "box" in xml
        assert "0.04" in xml

    def test_to_xml_with_friction(self):
        obj = SceneObject(
            name="peg",
            type="cylinder",
            size=[0.01, 0.06],
            pos=[0, 0, 0.5],
            friction=[1.0, 0.005, 0.0001],
        )
        xml = obj.to_xml()
        assert "friction" in xml


class TestMeshObject:
    def test_from_dict_mesh(self):
        d = {
            "name": "gear",
            "type": "mesh",
            "mesh_path": "assets/meshes/gear.stl",
            "pos": [0.3, 0.0, 0.8],
            "scale": [0.5, 0.5, 0.5],
        }
        obj = SceneObject.from_dict(d)
        assert obj.type == "mesh"
        assert obj.mesh_path == "assets/meshes/gear.stl"
        assert obj.scale == [0.5, 0.5, 0.5]

    def test_from_dict_mesh_no_scale(self):
        d = {
            "name": "bracket",
            "type": "mesh",
            "mesh_path": "assets/bracket.obj",
            "pos": [0, 0, 0.5],
        }
        obj = SceneObject.from_dict(d)
        assert obj.mesh_path == "assets/bracket.obj"
        assert obj.scale == [1.0, 1.0, 1.0]

    def test_to_xml_mesh(self):
        obj = SceneObject(
            name="gear",
            type="mesh",
            size=[],
            pos=[0.3, 0.0, 0.8],
            mesh_path="assets/gear.stl",
        )
        xml = obj.to_xml()
        assert 'type="mesh"' in xml
        assert 'mesh="gear"' in xml

    def test_to_asset_xml_mesh(self):
        obj = SceneObject(
            name="gear",
            type="mesh",
            size=[],
            pos=[0.3, 0.0, 0.8],
            mesh_path="assets/gear.stl",
            scale=[0.5, 0.5, 0.5],
        )
        xml = obj.to_asset_xml()
        assert "<mesh" in xml
        assert 'file="assets/gear.stl"' in xml
        assert 'scale="0.5 0.5 0.5"' in xml

    def test_to_asset_xml_non_mesh_is_empty(self):
        obj = SceneObject(
            name="cube",
            type="box",
            size=[0.04, 0.04, 0.04],
            pos=[0, 0, 0.8],
        )
        assert obj.to_asset_xml() == ""


class TestTableConfig:
    def test_defaults(self):
        t = TableConfig()
        assert t.enabled is False
        assert t.size == [0.8, 1.0, 0.02]
        assert t.pos == [0.0, 0.0, 0.75]

    def test_from_dict(self):
        d = {"enabled": True, "size": [0.8, 1.0, 0.02], "pos": [0.3, 0.0, 0.75]}
        t = TableConfig.from_dict(d)
        assert t.enabled is True
        assert t.pos == [0.3, 0.0, 0.75]

    def test_to_xml(self):
        t = TableConfig(enabled=True, size=[0.8, 1.0, 0.02], pos=[0.3, 0.0, 0.75])
        xml = t.to_xml()
        assert "table" in xml
        assert "0.3" in xml


class TestSceneConfig:
    def test_from_dict(self):
        d = {
            "table": {"enabled": True, "size": [0.8, 1.0, 0.02], "pos": [0.3, 0.0, 0.75]},
            "objects": [
                {
                    "name": "red_cube",
                    "type": "box",
                    "size": [0.04, 0.04, 0.04],
                    "pos": [0.4, -0.15, 0.77],
                    "color": [0.8, 0.1, 0.1, 1.0],
                    "friction": [1.0, 0.005, 0.0001],
                },
            ],
        }
        cfg = SceneConfig.from_dict(d)
        assert cfg.table.enabled is True
        assert len(cfg.objects) == 1
        assert cfg.objects[0].name == "red_cube"

    def test_empty_config(self):
        cfg = SceneConfig.from_dict({})
        assert cfg.table.enabled is False
        assert len(cfg.objects) == 0

    def test_to_xml(self):
        cfg = SceneConfig(
            table=TableConfig(enabled=True),
            objects=[
                SceneObject(name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8]),
            ],
        )
        xml = cfg.to_xml()
        assert "table" in xml
        assert "cube" in xml

    def test_to_asset_xml_mixed(self):
        cfg = SceneConfig(
            table=TableConfig(enabled=False),
            objects=[
                SceneObject(name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8]),
                SceneObject(
                    name="gear",
                    type="mesh",
                    size=[],
                    pos=[0.3, 0.0, 0.8],
                    mesh_path="assets/gear.stl",
                ),
            ],
        )
        xml = cfg.to_asset_xml()
        assert "<mesh" in xml
        assert 'file="assets/gear.stl"' in xml

    def test_to_asset_xml_no_meshes_is_empty(self):
        cfg = SceneConfig(
            objects=[
                SceneObject(name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8]),
            ],
        )
        assert cfg.to_asset_xml() == ""


class TestDynamicObjects:
    def test_dynamic_defaults_true(self):
        obj = SceneObject(name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8])
        assert obj.dynamic is True

    def test_dynamic_true_has_free_joint(self):
        obj = SceneObject(
            name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8],
            dynamic=True,
        )
        xml = obj.to_xml()
        assert 'type="free"' in xml

    def test_dynamic_false_no_free_joint(self):
        obj = SceneObject(
            name="cube", type="box", size=[0.04, 0.04, 0.04], pos=[0, 0, 0.8],
            dynamic=False,
        )
        xml = obj.to_xml()
        assert '<joint' not in xml

    def test_from_dict_dynamic_true(self):
        d = {
            "name": "cube", "type": "box", "size": [0.04, 0.04, 0.04],
            "pos": [0, 0, 0.8], "dynamic": True,
        }
        obj = SceneObject.from_dict(d)
        assert obj.dynamic is True

    def test_from_dict_dynamic_false(self):
        d = {
            "name": "wall", "type": "box", "size": [0.5, 0.5, 0.01],
            "pos": [0, 0, 0.5], "dynamic": False,
        }
        obj = SceneObject.from_dict(d)
        assert obj.dynamic is False

    def test_from_dict_defaults_to_dynamic(self):
        d = {"name": "cube", "type": "box", "size": [0.04, 0.04, 0.04], "pos": [0, 0, 0.8]}
        obj = SceneObject.from_dict(d)
        assert obj.dynamic is True
