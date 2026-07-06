"""write_r_adjust 配置写回测试。

接缝：``sim_teleop.calibration.write_r_adjust`` —— 把标定出的 r_adjust 写回
YAML，保留所有注释与缩进，先备份 ``.bak``。

关键不变量：只改 r_adjust 的值行，其它行（注释、结构）逐字不变。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sim_teleop.calibration import write_r_adjust

# 模拟真实 config 的最小片段（含注释、两臂）
_FIXTURE = """\
# JAKA 双臂配置（片段）
robot:
  arms:
    left:
      # 平移系对齐 [roll, pitch, yaw]
      r_adjust: [0.0, 0.0, 1.5708]
    right:
      r_adjust: [0.0, 0.0, 1.5708]
# 末尾注释
"""


@pytest.fixture
def cfg_path(tmp_path: Path) -> Path:
    p = tmp_path / "jaka_dual_table.yaml"
    p.write_text(_FIXTURE)
    return p


def test_updates_r_adjust_for_both_arms(cfg_path: Path):
    write_r_adjust(cfg_path, r_adjust_rpy=[0.0162, 0.2047, 0.9766])
    txt = cfg_path.read_text()
    assert "1.5708" not in txt
    assert txt.count("r_adjust: [0.0162, 0.2047, 0.9766]") == 2


def test_preserves_comments_and_structure(cfg_path: Path):
    before = cfg_path.read_text()
    write_r_adjust(cfg_path, r_adjust_rpy=[0.1, 0.2, 0.3])
    after = cfg_path.read_text()
    for line in [
        "# JAKA 双臂配置（片段）",
        "robot:",
        "  arms:",
        "    left:",
        "      # 平移系对齐 [roll, pitch, yaw]",
        "    right:",
        "# 末尾注释",
    ]:
        assert line in after, f"注释/结构行丢失: {line!r}"
    assert before.count("\n") == after.count("\n")


def test_creates_bak_backup(cfg_path: Path):
    original = cfg_path.read_text()
    write_r_adjust(cfg_path, r_adjust_rpy=[0.1, 0.2, 0.3])
    bak = cfg_path.with_suffix(".yaml.bak")
    assert bak.exists()
    assert bak.read_text() == original


def test_idempotent_second_write_stable(cfg_path: Path):
    write_r_adjust(cfg_path, r_adjust_rpy=[0.0162, 0.2047, 0.9766])
    once = cfg_path.read_text()
    write_r_adjust(cfg_path, r_adjust_rpy=[0.0162, 0.2047, 0.9766])
    twice = cfg_path.read_text()
    assert once == twice


def test_raises_when_no_r_adjust_line(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text("robot: {}\n")
    with pytest.raises(ValueError, match="r_adjust"):
        write_r_adjust(p, r_adjust_rpy=[0, 0, 0])
