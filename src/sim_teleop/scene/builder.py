"""三层场景构建器。

用 MjSpec + ElementTree 程序化组装三层场景：
1. 基础环境层（地面、灯光）
2. 机械臂层（单臂 / 双臂，通过 MjcfAssembler）
3. 任务物体层（桌面 + 声明式物体，通过 SceneConfig）

用户只需提供 YAML 配置 + 单臂 MJCF 路径，框架自动生成完整场景。
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco

from sim_teleop.cameras.injector import CameraConfig, inject_cameras
from sim_teleop.robots.mjcf_assembler import (
    ArmPlacement,
    AssemblyMetadata,
    MjcfAssembler,
)
from sim_teleop.scene.objects import SceneConfig

logger = logging.getLogger(__name__)


class SceneBuilder:
    """三层场景构建器。

    从 YAML 配置 dict 构建 MuJoCo 场景，返回编译后的 MjModel + 元数据。

    配置结构（对应 YAML 文件）::

        robot:
          mjcf_path: "..."
          mode: "dual" | "single"
          dual_arm_layout:
            left: {pos: [...], quat: [...]}
            right: {pos: [...], quat: [...]}
          arms:
            left: {ee_body: "...", joints: [...]}
            right: {ee_body: "...", joints: [...]}
          actuator_defaults: {kp: 200, kv: 5}
        scene:
          table: {enabled: true, ...}
          objects: [...]
    """

    DEFAULT_GRAVITY = [0.0, 0.0, -9.81]

    def __init__(self, config: dict[str, Any]):
        self._robot_cfg = config.get("robot", {})
        self._scene_cfg = SceneConfig.from_dict(config.get("scene", {}))
        cameras_dict = config.get("cameras", {})
        self._camera_configs = CameraConfig.list_from_dict(cameras_dict) if cameras_dict else []

    @classmethod
    def from_yaml(cls, path: str | Path) -> SceneBuilder:
        """从 YAML 文件创建 SceneBuilder。"""
        import yaml

        with open(path) as f:
            cfg = yaml.safe_load(f)
        logger.info("Scene config loaded from %s", path)
        return cls(cfg)

    def build(self) -> tuple[mujoco.MjModel, AssemblyMetadata]:
        """构建完整场景，返回 (MjModel, 元数据)。

        三层组装顺序：基础环境 → 机械臂 → 任务物体。
        """
        mjcf_path = self._robot_cfg["mjcf_path"]
        mode = self._robot_cfg.get("mode", "dual")
        assembler = MjcfAssembler(mjcf_path)

        if mode == "dual":
            arm_xml, meta = self._build_dual(assembler)
        else:
            arm_xml, meta = self._build_single(assembler)

        self._apply_user_overrides(meta)

        meta.reset_config = self._robot_cfg.get("reset", {})

        final_xml = self._inject_environment(arm_xml)
        model = mujoco.MjModel.from_xml_string(final_xml)

        meta.camera_configs = self._camera_configs

        logger.info(
            "Scene built: nbody=%d, njnt=%d, nu=%d, nsite=%d",
            model.nbody,
            model.njnt,
            model.nu,
            model.nsite,
        )
        return model, meta

    # ── 臂层构建 ──────────────────────────────────────────────────

    def _build_dual(self, assembler: MjcfAssembler) -> tuple[str, AssemblyMetadata]:
        layout_cfg = self._robot_cfg.get("dual_arm_layout", {})
        arms_cfg = self._robot_cfg.get("arms", {})
        act_defaults = self._robot_cfg.get("actuator_defaults", {})

        placements = {}
        for side, p in layout_cfg.items():
            placements[side] = ArmPlacement(
                pos=list(p.get("pos", [0, 0, 0])),
                quat=list(p.get("quat", [1.0, 0.0, 0.0, 0.0])),
            )

        ee_body = {
            side: cfg.get("ee_body", "hand") for side, cfg in arms_cfg.items()
        } if arms_cfg else "hand"

        return assembler.build_dual_arm(
            placements=placements,
            ee_body=ee_body,
            actuator_kp=float(act_defaults.get("kp", 200.0)),
            actuator_kv=float(act_defaults.get("kv", 5.0)),
        )

    def _build_single(self, assembler: MjcfAssembler) -> tuple[str, AssemblyMetadata]:
        arms_cfg = self._robot_cfg.get("arms", {})
        act_defaults = self._robot_cfg.get("actuator_defaults", {})

        ee_body = list(arms_cfg.values())[0].get("ee_body", "hand") if arms_cfg else "hand"

        return assembler.build_single_arm(
            ee_body=ee_body,
            actuator_kp=float(act_defaults.get("kp", 200.0)),
            actuator_kv=float(act_defaults.get("kv", 5.0)),
        )

    def _apply_user_overrides(self, meta: AssemblyMetadata) -> None:
        """用 YAML arms 配置覆盖自动检测的关节名和夹爪关节名。

        如果用户在 YAML 中显式指定了 ``joints``，则覆盖 MjcfAssembler 自动
        收集的关节名。同时填充 ``gripper_joints`` 元数据。
        """
        arms_cfg = self._robot_cfg.get("arms", {})

        for side, arm_cfg in arms_cfg.items():
            user_joints = arm_cfg.get("joints")
            if user_joints:
                meta.joint_names[side] = list(user_joints)

            gripper = arm_cfg.get("gripper_joint")
            if gripper:
                meta.gripper_joints[side] = gripper

    # ── 环境层注入 ────────────────────────────────────────────────

    def _inject_environment(self, arm_xml: str) -> str:
        """在臂层 XML 中注入基础环境（地面、灯光）和任务物体层。

        解析臂 XML → 添加 ground plane、light → 添加桌面 + 物体 → 序列化。
        """
        tree = ET.ElementTree(ET.fromstring(arm_xml))
        root = tree.getroot()
        worldbody = root.find("worldbody")
        if worldbody is None:
            worldbody = ET.SubElement(root, "worldbody")

        # 覆盖 option 中的 gravity（源 MJCF 可能为 0）
        self._set_option(root)

        # 确保离屏帧缓冲足够大（相机分辨率可能超过 MuJoCo 默认 640×480）
        self._ensure_visual(root)

        ground = ET.SubElement(worldbody, "geom")
        ground.set("name", "ground")
        ground.set("type", "plane")
        ground.set("size", "2 2 0.001")
        ground.set("rgba", "0.3 0.4 0.3 1")

        has_light = any(child.tag == "light" for child in worldbody)
        if not has_light:
            light = ET.SubElement(worldbody, "light")
            light.set("pos", "0 0 3")
            light.set("dir", "0 0 -1")

        scene_xml = self._scene_cfg.to_xml()
        if scene_xml.strip():
            self._append_xml_bodies(worldbody, scene_xml)

        if self._camera_configs:
            inject_cameras(worldbody, self._camera_configs)

        asset_xml = self._scene_cfg.to_asset_xml()
        if asset_xml.strip():
            asset_el = root.find("asset")
            if asset_el is None:
                asset_el = ET.SubElement(root, "asset")
            for child in ET.fromstring(f"<wrapper>{asset_xml}</wrapper>"):
                asset_el.append(child)

        self._resolve_mesh_paths(root)

        result = ET.tostring(root, encoding="unicode")
        logger.debug("Environment injected into scene XML")
        return result

    def _resolve_mesh_paths(self, root: ET.Element) -> None:
        """将 mesh file 路径解析为绝对路径。

        ``MjModel.from_xml_string`` 无基目录，相对 mesh 路径无法解析。
        以源 MJCF 所在目录为基准，结合 compiler.meshdir，将 mesh file 解析为绝对路径。
        已是绝对路径的 mesh file 保持不变。
        """
        mjcf_path = self._robot_cfg.get("mjcf_path")
        if not mjcf_path:
            return

        base_dir = Path(mjcf_path).resolve().parent
        compiler = root.find("compiler")
        meshdir = compiler.get("meshdir", ".") if compiler is not None else "."

        asset = root.find("asset")
        if asset is None:
            return

        mesh_root = base_dir / meshdir
        for mesh in asset.iter("mesh"):
            f = mesh.get("file")
            if f and not Path(f).is_absolute():
                resolved = (mesh_root / f).resolve()
                mesh.set("file", str(resolved))

    def _set_option(self, root: ET.Element) -> None:
        """设置 option 中的 gravity 和 timestep。"""
        opt = root.find("option")
        if opt is None:
            opt = ET.Element("option")
            root.insert(0, opt)

        g = " ".join(str(v) for v in self.DEFAULT_GRAVITY)
        opt.set("gravity", g)

        sim_freq = self._robot_cfg.get("sim_freq", 500)
        timestep = 1.0 / float(sim_freq)
        opt.set("timestep", str(timestep))

    def _ensure_visual(self, root: ET.Element) -> None:
        """确保 <visual><global> 的 offscreen 帧缓冲足够容纳所有相机分辨率。

        MuJoCo 默认 offwidth/offheight 为 640×480；相机分辨率可能超过此值。
        取所有相机最大宽高并向上取整到 16 的倍数。
        """
        max_w = max((c.width for c in self._camera_configs), default=0)
        max_h = max((c.height for c in self._camera_configs), default=0)
        if max_w <= 640 and max_h <= 480:
            return

        off_w = ((max_w + 15) // 16) * 16
        off_h = ((max_h + 15) // 16) * 16

        visual = root.find("visual")
        if visual is None:
            visual = ET.Element("visual")
            root.insert(0, visual)

        glob = visual.find("global")
        if glob is None:
            glob = ET.SubElement(visual, "global")
        glob.set("offwidth", str(off_w))
        glob.set("offheight", str(off_h))

    @staticmethod
    def _append_xml_bodies(worldbody: ET.Element, xml_fragment: str) -> None:
        """将 XML 片段中的 body 元素追加到 worldbody。"""
        wrapper = ET.fromstring(f"<wrapper>{xml_fragment}</wrapper>")
        for child in wrapper:
            worldbody.append(child)
