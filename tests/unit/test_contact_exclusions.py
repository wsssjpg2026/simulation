"""回归测试：contact exclusions 在双臂组装中保留。

Bug: MjcfAssembler 不复制 <contact><exclude> 元素，导致双臂模型中
相邻 Link 碰撞网格互相穿透（2mm），MuJoCo 生成碰撞阻力阻止关节运动，
特别是 joint_1（基座关节）完全无法旋转。
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim_teleop.robots.mjcf_assembler import ArmPlacement, MjcfAssembler

TEST_ARM = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


class TestContactExclusions:
    """双臂组装后 contact exclusions 应正确复制并加后缀。"""

    def test_dual_arm_has_contact_exclusions(self, tmp_path):
        """有 contact exclusions 的 MJCF 组装后应保留。"""
        xml_with_contact = """<mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
              <body name="hand" pos="0 0 0.1">
                <joint name="j2" type="hinge" axis="0 1 0"/>
                <geom type="sphere" size="0.02"/>
              </body>
            </body>
          </worldbody>
          <contact>
            <exclude body1="base" body2="hand"/>
          </contact>
        </mujoco>"""
        p = tmp_path / "contact.xml"
        p.write_text(xml_with_contact)
        asm = MjcfAssembler(str(p))

        placements = {
            "left": ArmPlacement(pos=[-0.3, 0.3, 0.0]),
            "right": ArmPlacement(pos=[-0.3, -0.3, 0.0]),
        }
        xml, _ = asm.build_dual_arm(placements=placements, ee_body="hand")

        root = ET.fromstring(xml)
        contact = root.find("contact")
        assert contact is not None, "contact section missing from assembled MJCF"

        excludes = contact.findall("exclude")
        assert len(excludes) == 2, f"Expected 2 exclusions (1 per arm), got {len(excludes)}"

        pairs = {(ex.get("body1"), ex.get("body2")) for ex in excludes}
        assert ("base_l", "hand_l") in pairs
        assert ("base_r", "hand_r") in pairs

    def test_no_contact_section_when_source_has_none(self, tmp_path):
        """源 MJCF 无 contact 时，组装后也不应有。"""
        xml_no_contact = """<mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base">
              <joint name="j1" type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </worldbody>
        </mujoco>"""
        p = tmp_path / "no_contact.xml"
        p.write_text(xml_no_contact)
        asm = MjcfAssembler(str(p))

        placements = {"left": ArmPlacement(pos=[0, 0, 0]), "right": ArmPlacement(pos=[1, 0, 0])}
        xml, _ = asm.build_dual_arm(placements=placements, ee_body="base")

        root = ET.fromstring(xml)
        assert root.find("contact") is None

    def test_single_arm_also_gets_exclusions(self, tmp_path):
        """单臂组装也应保留 contact exclusions。"""
        xml_with_contact = """<mujoco>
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
          <contact>
            <exclude body1="base" body2="hand"/>
          </contact>
        </mujoco>"""
        p = tmp_path / "single_contact.xml"
        p.write_text(xml_with_contact)
        asm = MjcfAssembler(str(p))
        xml, _ = asm.build_single_arm(ee_body="hand")

        root = ET.fromstring(xml)
        contact = root.find("contact")
        assert contact is not None
        excludes = contact.findall("exclude")
        assert len(excludes) == 1


jaka_available = pytest.mark.skipif(
    not Path("assets/jaka_zu12/robot.xml").exists(),
    reason="JAKA MJCF not found",
)


@jaka_available
@pytest.mark.integration
class TestJakaContactExclusions:
    """JAKA 场景组装后应排除相邻 Link 碰撞。"""

    def test_jaka_dual_arm_has_all_exclusions(self):
        from sim_teleop.scene.builder import SceneBuilder

        builder = SceneBuilder.from_yaml("configs/jaka_dual_table.yaml")
        model, meta = builder.build()

        # JAKA 有 6 对相邻 Link × 2 臂 = 12 个 exclusion
        n_excluded = 0
        for i in range(model.nexclude):
            n_excluded += 1

        assert n_excluded >= 12, (
            f"Expected ≥12 contact exclusions (6 pairs × 2 arms), got {n_excluded}"
        )

    def test_no_penetration_between_adjacent_links(self):
        """组装后相邻 Link 之间不应有穿透。"""
        from sim_teleop.scene.builder import SceneBuilder

        builder = SceneBuilder.from_yaml("configs/jaka_dual_table.yaml")
        model, meta = builder.build()
        data = mujoco.MjData(model)

        # 设置 home 位姿
        home = np.array([0, 1.5708, -1.5708, 0, 0, 0])
        for side in ["left", "right"]:
            joints = meta.joint_names[side]
            adr = [
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in joints
            ]
            for a, v in zip(adr, home):
                data.qpos[a] = v
        mujoco.mj_forward(model, data)

        # 检查相邻 Link 之间无穿透
        for i in range(data.ncon):
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom1)
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[i].geom2)
            if g1 and g2 and "collision" in g1 and "collision" in g2:
                # 允许物体碰撞，但相邻 Link 不应碰撞
                link_nums_1 = [s for s in g1.split("_") if s.startswith("Link")]
                link_nums_2 = [s for s in g2.split("_") if s.startswith("Link")]
                if link_nums_1 and link_nums_2:
                    pytest.fail(
                        f"Adjacent link collision: {g1} <-> {g2}, "
                        f"depth={data.contact[i].dist:.4f}m"
                    )
