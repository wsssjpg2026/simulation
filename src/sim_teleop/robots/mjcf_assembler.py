"""MJCF 增强：双臂自动合并、TCP site 创建、Position actuator 注入。

用户只需提供一个单臂 MJCF 路径，框架自动：
1. 复制单臂 body 树为左右两份，加 _l/_r 后缀
2. 在指定末端 body 上创建 TCP site（若不存在）
3. 注入 position actuator（若 MJCF 缺失则用默认 kp/kv）

配合 SceneBuilder 使用：SceneBuilder 调用 build_dual_arm/build_single_arm 获取臂层 XML，
再叠加基础环境和任务物体层。
"""

from __future__ import annotations

import copy
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sim_teleop.cameras.injector import CameraConfig

logger = logging.getLogger(__name__)


@dataclass
class ArmPlacement:
    """单臂在场景中的基座放置。

    Attributes:
        pos: 世界坐标基座位置 [x, y, z]（米）
        quat: 朝向四元数 [w, x, y, z]
    """

    pos: list[float]
    quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])


@dataclass
class AssemblyMetadata:
    """组装后场景的元数据。

    Attributes:
        tcp_sites: 各臂 TCP site 名称，如 {"left": "tcp_l", "right": "tcp_r"}
        joint_names: 各臂关节名列表（已加后缀），如 {"left": ["joint1_l", ...]}
        gripper_joints: 各臂夹爪关节名（已加后缀），如 {"left": "gripper_joint_l"}
        camera_configs: 相机配置列表（由 SceneBuilder 填充，供渲染层使用）
        reset_config: 重置配置 dict（来自 YAML robot.reset 段），
                      如 {"type": "smooth_home", "duration_s": 3.0, "home_qpos": {...}}
    """

    tcp_sites: dict[str, str] = field(default_factory=dict)
    joint_names: dict[str, list[str]] = field(default_factory=dict)
    gripper_joints: dict[str, str | None] = field(default_factory=dict)
    camera_configs: list[CameraConfig] = field(default_factory=list)
    reset_config: dict[str, Any] = field(default_factory=dict)


class MjcfAssembler:
    """单臂 → 双臂 MJCF 增强器。

    Args:
        mjcf_path: 单臂 MJCF 文件路径
    """

    def __init__(self, mjcf_path: str | Path):
        self._mjcf_path = str(mjcf_path)
        self._tree = ET.parse(self._mjcf_path)
        self._root = self._tree.getroot()

    def build_dual_arm(
        self,
        placements: dict[str, ArmPlacement],
        ee_body: str | dict[str, str],
        suffixes: dict[str, str] | None = None,
        actuator_kp: float = 200.0,
        actuator_kv: float = 5.0,
    ) -> tuple[str, AssemblyMetadata]:
        """构建双臂 MJCF XML。

        Args:
            placements: 各臂基座放置，如 {"left": ArmPlacement(...), "right": ...}
            ee_body: 源 MJCF 中末端 body 名。可以是统一字符串（所有臂共用），
                     也可以是 per-arm dict，如 {"left": "link_6_l", "right": "link_6_r"}。
                     输入的 body 名应是无后缀的源 MJCF 名称；若已含后缀则自动适配。
            suffixes: 各臂后缀，默认 {"left": "_l", "right": "_r"}
            actuator_kp: 注入 actuator 的 P 增益（仅当源 MJCF 缺失时使用）
            actuator_kv: 注入 actuator 的 D 增益

        Returns:
            (MJCF XML 字符串, 元数据)
        """
        if suffixes is None:
            suffixes = {"left": "_l", "right": "_r"}

        new_root, new_worldbody = self._new_skeleton("dual_arm")

        meta = AssemblyMetadata()

        for side, placement in placements.items():
            suffix = suffixes.get(side, f"_{side[0]}")
            arm_ee = ee_body[side] if isinstance(ee_body, dict) else ee_body
            ee_name_suffixed = MjcfAssembler._apply_suffix(arm_ee, suffix)

            arm_bodies = self._root.findall("./worldbody/body")
            for src_body in arm_bodies:
                cloned = copy.deepcopy(src_body)
                self._suffix_names(cloned, suffix)
                cloned.set("pos", " ".join(str(v) for v in placement.pos))
                cloned.set("quat", " ".join(str(v) for v in placement.quat))
                new_worldbody.append(cloned)

            tcp_name = f"tcp{suffix}"
            self._ensure_tcp_site(new_worldbody, ee_name_suffixed, tcp_name)
            meta.tcp_sites[side] = tcp_name
            meta.joint_names[side] = self._collect_joint_names(new_worldbody, suffix)

        new_actuator = ET.SubElement(new_root, "actuator")
        for side in placements:
            suffix = suffixes.get(side, f"_{side[0]}")
            self._build_actuators(new_actuator, suffix, actuator_kp, actuator_kv)

        self._build_contact_exclusions(new_root, suffixes)

        xml = ET.tostring(new_root, encoding="unicode")
        logger.info(
            "Dual-arm MJCF assembled: %d sides, TCP sites=%s",
            len(placements),
            meta.tcp_sites,
        )
        return xml, meta

    def build_single_arm(
        self,
        ee_body: str,
        actuator_kp: float = 200.0,
        actuator_kv: float = 5.0,
    ) -> tuple[str, AssemblyMetadata]:
        """构建单臂 MJCF XML（不合并，但增强 TCP site 和 actuator）。

        Returns:
            (MJCF XML 字符串, 元数据)
        """
        new_root, new_worldbody = self._new_skeleton("single_arm")
        for child in self._root.findall("./worldbody/body"):
            new_worldbody.append(copy.deepcopy(child))

        meta = AssemblyMetadata()
        tcp_name = "tcp"
        self._ensure_tcp_site(new_worldbody, ee_body, tcp_name)
        meta.tcp_sites["single"] = tcp_name
        meta.joint_names["single"] = self._collect_joint_names(new_worldbody, "")

        new_actuator = ET.SubElement(new_root, "actuator")
        self._build_actuators(new_actuator, "", actuator_kp, actuator_kv)

        self._build_contact_exclusions(new_root, {"single": ""})

        xml = ET.tostring(new_root, encoding="unicode")
        logger.info("Single-arm MJCF assembled, TCP site='%s'", tcp_name)
        return xml, meta

    # ── 内部工具 ──────────────────────────────────────────────────

    def _new_skeleton(self, model_name: str) -> tuple[ET.Element, ET.Element]:
        """创建新 MJCF 骨架。

        保留源 compiler/option/default/asset + worldbody 非 body 元素（如 light）。
        asset 段（mesh 等）被保留以支持 mesh-based 机械臂 MJCF——双臂共享同一组
        asset 声明是正确的，因为 _suffix_names 不修改 geom 的 mesh 引用。

        Returns:
            (root element, worldbody element)
        """
        new_root = ET.Element("mujoco", attrib={"model": model_name})
        for tag in ("compiler", "option", "default", "asset"):
            src = self._root.find(tag)
            if src is not None:
                new_root.append(copy.deepcopy(src))

        new_worldbody = ET.SubElement(new_root, "worldbody")
        for child in self._root.findall("./worldbody/*"):
            if child.tag != "body":
                new_worldbody.append(copy.deepcopy(child))
        return new_root, new_worldbody

    @staticmethod
    def _suffix_names(element: ET.Element, suffix: str) -> None:
        """递归地为 element 及其所有子元素中含 name 属性的标签加后缀。

        处理 body、joint、site、geom 的 name 属性。
        """
        if element.tag in ("body", "joint", "site", "geom"):
            name = element.get("name")
            if name:
                element.set("name", name + suffix)
        for child in element:
            MjcfAssembler._suffix_names(child, suffix)

    @staticmethod
    def _apply_suffix(name: str, suffix: str) -> str:
        """给名称加后缀，若已含该后缀则不再重复添加。"""
        if name.endswith(suffix):
            return name
        return name + suffix

    @staticmethod
    def _ensure_tcp_site(worldbody: ET.Element, ee_body_name: str, tcp_name: str) -> None:
        """在指定 ee body 上创建 TCP site（若不存在）。"""
        ee_body = MjcfAssembler._find_body(worldbody, ee_body_name)
        if ee_body is None:
            logger.warning("ee_body '%s' not found for TCP site", ee_body_name)
            return

        for site in ee_body.findall("site"):
            if site.get("name") == tcp_name:
                logger.debug("TCP site '%s' already exists on '%s'", tcp_name, ee_body_name)
                return

        for site in ee_body.findall("site"):
            if "tcp" in (site.get("name") or ""):
                logger.debug("TCP-like site already exists: '%s'", site.get("name"))
                return

        site = ET.SubElement(ee_body, "site")
        site.set("name", tcp_name)
        site.set("pos", "0 0 0")
        site.set("size", "0.01")
        logger.info("Created TCP site '%s' on body '%s'", tcp_name, ee_body_name)

    @staticmethod
    def _find_body(parent: ET.Element, name: str) -> ET.Element | None:
        """在 XML 树中按 name 查找 body 元素。"""
        for body in parent.iter("body"):
            if body.get("name") == name:
                return body
        return None

    @staticmethod
    def _collect_joint_names(worldbody: ET.Element, suffix: str) -> list[str]:
        """收集 worldbody 树中所有 joint 名称。"""
        names = []
        for joint in worldbody.iter("joint"):
            name = joint.get("name") or ""
            if suffix and name.endswith(suffix):
                names.append(name)
            elif not suffix:
                names.append(name)
        return names

    def _build_actuators(
        self,
        actuator_el: ET.Element,
        suffix: str,
        kp: float,
        kv: float,
    ) -> None:
        """构建 actuator。保留源 actuator（加后缀），缺失时注入 position actuator。"""
        src_actuator = self._root.find("actuator")

        if src_actuator is not None and len(list(src_actuator)) > 0:
            for act in src_actuator:
                cloned = copy.deepcopy(act)
                name = cloned.get("name")
                if name:
                    cloned.set("name", name + suffix)
                joint_ref = cloned.get("joint")
                if joint_ref:
                    cloned.set("joint", joint_ref + suffix)
                actuator_el.append(cloned)
        else:
            joints = self._root.findall("./worldbody//joint")
            for joint in joints:
                jname = joint.get("name") or ""
                pos_act = ET.SubElement(actuator_el, "position")
                pos_act.set("name", f"act_{jname}{suffix}")
                pos_act.set("joint", f"{jname}{suffix}")
                pos_act.set("kp", str(kp))
                pos_act.set("kv", str(kv))
            logger.info("Injected %d position actuators (suffix='%s')", len(joints), suffix)

    def _build_contact_exclusions(
        self,
        new_root: ET.Element,
        suffixes: dict[str, str],
    ) -> None:
        """从源 MJCF 复制 contact exclusions，为每臂添加后缀。

        源 MJCF 中 <exclude body1="Link_0" body2="Link_1"/> 排除相邻 Link 碰撞。
        不复制会导致双臂模型中相邻 Link 碰撞网格互相穿透，产生阻力阻止关节运动。
        """
        src_contact = self._root.find("contact")
        if src_contact is None:
            return

        src_excludes = src_contact.findall("exclude")
        if not src_excludes:
            return

        new_contact = ET.SubElement(new_root, "contact")
        for suffix in suffixes.values():
            for ex in src_excludes:
                b1 = ex.get("body1")
                b2 = ex.get("body2")
                if b1 and b2:
                    new_ex = ET.SubElement(new_contact, "exclude")
                    new_ex.set("body1", b1 + suffix)
                    new_ex.set("body2", b2 + suffix)

        logger.info(
            "Copied %d contact exclusions × %d arms",
            len(src_excludes),
            len(suffixes),
        )
