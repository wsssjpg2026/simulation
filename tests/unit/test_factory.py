"""factory 单元测试 — pose_source 构建。

聚焦 _build_pose_source 在各 type（ros/tf/mock）下返回正确的 PoseSource 实现，
以及 tf 模式下 child_frame 的解析（config → 环境变量 → 报错）。
"""

from __future__ import annotations

import pytest

from sim_teleop.factory import _build_pose_source
from sim_teleop.pose.mock_source import MockPoseSource
from sim_teleop.pose.ros_source import ROSPoseSource
from sim_teleop.pose.tf_source import TFPoseSource

# ── ros / mock 分支（回归保护）────────────────────────────────────


def test_build_ros_source():
    source = _build_pose_source("ros", "left")
    assert isinstance(source, ROSPoseSource)
    assert source._side == "left"


def test_build_mock_source():
    source = _build_pose_source("mock", "left")
    assert isinstance(source, MockPoseSource)


# ── tf 分支：child_frame 解析 ────────────────────────────────────


def test_build_tf_source_uses_config_frames():
    source = _build_pose_source(
        "tf", "left",
        {"parent_frame": "world", "left_child_frame": "LHR-AAA"},
    )
    assert isinstance(source, TFPoseSource)
    assert source._parent_frame == "world"
    assert source._child_frame == "LHR-AAA"


def test_build_tf_source_falls_back_to_env_var(monkeypatch):
    """config 未指定 child_frame 时，从环境变量 pika_L_code/pika_R_code 解析。"""
    monkeypatch.setenv("pika_L_code", "LHR-ENVLEFT")
    monkeypatch.setenv("pika_R_code", "LHR-ENVRIGHT")

    left = _build_pose_source("tf", "left", {})
    right = _build_pose_source("tf", "right", {})

    assert left._child_frame == "LHR-ENVLEFT"
    assert right._child_frame == "LHR-ENVRIGHT"


def test_build_tf_source_raises_without_frame(monkeypatch):
    """config 和环境变量都没有 child_frame 时，应明确报错。"""
    monkeypatch.delenv("pika_L_code", raising=False)
    with pytest.raises(ValueError, match="child_frame"):
        _build_pose_source("tf", "left", {})


def test_build_tf_source_primary_requires_explicit_config(monkeypatch):
    """单臂 'primary' 标识无约定环境变量，必须在 config 显式配置 child_frame。"""
    monkeypatch.delenv("pika_L_code", raising=False)
    monkeypatch.delenv("pika_R_code", raising=False)
    with pytest.raises(ValueError, match="child_frame"):
        _build_pose_source("tf", "primary", {})


def test_build_tf_source_primary_uses_explicit_config():
    source = _build_pose_source(
        "tf", "primary", {"primary_child_frame": "LHR-SINGLE"}
    )
    assert source._child_frame == "LHR-SINGLE"


def test_build_tf_source_default_parent_is_base_link():
    source = _build_pose_source(
        "tf", "left", {"left_child_frame": "LHR-X"}
    )
    assert source._parent_frame == "base_link"


# ── build_teleop: type 从 config 解析 ────────────────────────────


def test_build_teleop_reads_type_from_config(tmp_path):
    """pose_source_type=None 时，从 config 的 pose_source.type 解析。"""
    import yaml

    cfg = {
        "robot": {
            "arms": {
                "left": {"joints": ["j1"], "ee_body": "b", "gripper_joint": "g"},
            }
        },
        "pose_source": {
            "type": "tf",
            "parent_frame": "base_link",
            "left_child_frame": "LHR-CFG",
        },
    }
    p = tmp_path / "scene.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    from sim_teleop.factory import build_teleop

    teleop = build_teleop(str(p))  # type=None → 读 config
    source = teleop._pose_source
    assert isinstance(source, TFPoseSource)
    assert source._child_frame == "LHR-CFG"
    assert source._parent_frame == "base_link"


def test_build_teleop_cli_overrides_config(tmp_path):
    """显式 pose_source_type 覆盖 config 中的 type。"""
    import yaml

    cfg = {
        "robot": {
            "arms": {
                "left": {"joints": ["j1"], "ee_body": "b", "gripper_joint": "g"},
            }
        },
        "pose_source": {"type": "tf", "left_child_frame": "LHR-CFG"},
    }
    p = tmp_path / "scene.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    from sim_teleop.factory import build_teleop

    teleop = build_teleop(str(p), pose_source_type="mock")  # CLI 覆盖
    source = teleop._pose_source
    assert isinstance(source, MockPoseSource)
