"""robots/mjcf_assembler.py 单元测试。

验证双臂 MJCF 自动合并、TCP site 创建、Position actuator 注入。
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.robots.mjcf_assembler import ArmPlacement, MjcfAssembler

TEST_ARM = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


@pytest.fixture
def assembler():
    return MjcfAssembler(TEST_ARM)


@pytest.fixture
def dual_placements():
    return {
        "left": ArmPlacement(pos=[-0.3, 0.3, 0.0]),
        "right": ArmPlacement(pos=[-0.3, -0.3, 0.0]),
    }


def _count_joints(model):
    n = 0
    for i in range(model.njnt):
        if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE:
            n += 1
    return n


class TestDualArmAssembly:
    """双臂自动合并。"""

    def test_dual_arm_has_double_joints(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(placements=dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert _count_joints(model) == 12

    def test_dual_arm_has_double_bodies(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        # source has 8 bodies (base, link1..link6, hand) + worldbody = 9
        # dual = 8×2 + worldbody = 17
        assert model.nbody == 8 * 2 + 1

    def test_dual_arm_base_positions(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)

        left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_l")
        right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_r")
        assert left_id >= 0
        assert right_id >= 0

        np.testing.assert_allclose(model.body_pos[left_id], [-0.3, 0.3, 0.0], atol=1e-6)
        np.testing.assert_allclose(model.body_pos[right_id], [-0.3, -0.3, 0.0], atol=1e-6)

    def test_joints_have_suffix(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)

        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1_l") >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1_r") >= 0

    def test_metadata_has_tcp_sites(self, assembler, dual_placements):
        _, meta = assembler.build_dual_arm(dual_placements, ee_body="hand")
        assert "left" in meta.tcp_sites
        assert "right" in meta.tcp_sites

    def test_tcp_sites_exist_in_model(self, assembler, dual_placements):
        xml, meta = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)

        left_tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["left"])
        right_tcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["right"])
        assert left_tcp >= 0
        assert right_tcp >= 0

    def test_actuators_doubled(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nu == 12

    def test_actuators_reference_suffixed_joints(self, assembler, dual_placements):
        xml, _ = assembler.build_dual_arm(dual_placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)

        act_names = {model.actuator(i).name for i in range(model.nu)}
        assert "act1_l" in act_names
        assert "act1_r" in act_names


class TestSingleArmAssembly:
    """单臂组装（不合并，但做 TCP/actuator 增强）。"""

    def test_single_arm_preserves_joints(self, assembler):
        xml, _ = assembler.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert _count_joints(model) == 6

    def test_single_arm_tcp_site(self, assembler):
        xml, meta = assembler.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["single"])
        assert tcp_id >= 0


class TestTCPSiteCreation:
    """TCP site 在指定末端 body 上自动创建。"""

    def test_creates_tcp_when_missing(self, tmp_path):
        """源 MJCF 没有 TCP site 时自动创建。"""
        xml_no_tcp = """<mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
              <body name="hand" pos="0 0 0.1">
                <geom type="sphere" size="0.02"/>
              </body>
            </body>
          </worldbody>
        </mujoco>"""
        p = tmp_path / "no_tcp.xml"
        p.write_text(xml_no_tcp)
        asm = MjcfAssembler(str(p))
        xml, meta = asm.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["single"])
        assert tcp_id >= 0

    def test_no_duplicate_tcp_when_exists(self, assembler):
        """源 MJCF 已有 TCP site 时不重复创建。"""
        xml, _ = assembler.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        tcp_count = sum(1 for i in range(model.nsite) if "tcp" in model.site(i).name)
        assert tcp_count == 1

    def test_warns_when_ee_body_not_found(self, tmp_path, caplog):
        """ee_body 不存在时记录 WARNING 且不崩溃。"""
        xml_no_hand = """<mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </worldbody>
        </mujoco>"""
        p = tmp_path / "no_hand.xml"
        p.write_text(xml_no_hand)
        asm = MjcfAssembler(str(p))
        with caplog.at_level("WARNING"):
            xml, meta = asm.build_single_arm(ee_body="nonexistent_body")
        assert "nonexistent_body" in caplog.text
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nsite == 0


class TestActuatorInjection:
    """Position actuator 自动注入。"""

    NO_ACTUATOR_XML = """<mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="base">
          <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
          <geom type="sphere" size="0.05"/>
          <body name="hand" pos="0 0 0.1">
            <joint name="j2" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
            <geom type="sphere" size="0.02"/>
            <site name="tcp" size="0.01"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""

    @pytest.fixture
    def no_act_assembler(self, tmp_path):
        p = tmp_path / "no_act.xml"
        p.write_text(self.NO_ACTUATOR_XML)
        return MjcfAssembler(str(p))

    def test_injects_when_missing(self, no_act_assembler):
        xml, _ = no_act_assembler.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nu == 2

    def test_preserves_existing_actuators(self, assembler):
        xml, _ = assembler.build_single_arm(ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nu == 6

    def test_injected_dual_arm_actuators(self, no_act_assembler):
        """双臂场景下 actuator 注入正确。"""
        placements = {
            "left": ArmPlacement(pos=[-0.3, 0.3, 0.0]),
            "right": ArmPlacement(pos=[-0.3, -0.3, 0.0]),
        }
        xml, _ = no_act_assembler.build_dual_arm(placements, ee_body="hand")
        model = mujoco.MjModel.from_xml_string(xml)
        assert model.nu == 4


class TestSingleArmLightDedup:
    """单臂组装不应重复复制 worldbody 非 body 元素（如 light）。"""

    def test_single_arm_no_duplicate_lights(self, tmp_path):
        xml_with_light = """<mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <light pos="0 0 3" dir="0 0 -1"/>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
              <body name="hand" pos="0 0 0.1">
                <geom type="sphere" size="0.02"/>
                <site name="tcp" size="0.01"/>
              </body>
            </body>
          </worldbody>
        </mujoco>"""
        p = tmp_path / "light.xml"
        p.write_text(xml_with_light)
        asm = MjcfAssembler(str(p))
        xml, _ = asm.build_single_arm(ee_body="hand")
        assert xml.count("<light") == 1


class TestAssetPreservation:
    """源 MJCF 的 <asset> 段（mesh 声明等）应在组装后保留。"""

    def test_asset_section_preserved(self, tmp_path):
        xml_with_asset = """<mujoco>
          <compiler angle="radian"/>
          <asset>
            <mesh name="link_mesh" file="link.stl"/>
          </asset>
          <worldbody>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="mesh" mesh="link_mesh" size="0.05"/>
              <body name="hand" pos="0 0 0.1">
                <geom type="sphere" size="0.02"/>
                <site name="tcp" size="0.01"/>
              </body>
            </body>
          </worldbody>
        </mujoco>"""
        p = tmp_path / "asset.xml"
        p.write_text(xml_with_asset)
        asm = MjcfAssembler(str(p))
        xml, _ = asm.build_single_arm(ee_body="hand")
        assert "<mesh" in xml
        assert 'file="link.stl"' in xml


class TestPerArmEeBodyAndSuffixGuard:
    """per-arm ee_body dict 支持 + 已带后缀的 ee_body 不重复加后缀。"""

    def test_per_arm_ee_body_dict(self, assembler, dual_placements):
        """per-arm dict 模式下两臂 TCP site 均正确创建。"""
        ee_body_map = {"left": "hand", "right": "hand"}
        xml, meta = assembler.build_dual_arm(
            placements=dual_placements,
            ee_body=ee_body_map,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["left"]
        ) >= 0
        assert mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["right"]
        ) >= 0

    def test_already_suffixed_ee_body_not_doubled(self, assembler, dual_placements):
        """传入已带后缀的 ee_body（如 'hand_l'）时，不变成 'hand_l_l'。

        _apply_suffix('hand_l', '_l') 应返回 'hand_l'，而非 'hand_l_l'。
        若 guard 失效，TCP site 会创建在 'hand_l_l'（不存在）上，导致 WARNING。
        """
        ee_body_map = {"left": "hand_l", "right": "hand_r"}
        xml, meta = assembler.build_dual_arm(
            placements=dual_placements,
            ee_body=ee_body_map,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        left_tcp = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["left"]
        )
        right_tcp = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, meta.tcp_sites["right"]
        )
        assert left_tcp >= 0
        assert right_tcp >= 0
