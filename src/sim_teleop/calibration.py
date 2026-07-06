"""标定编排：把标定结果写回 YAML 配置（保留注释）。

标定数学在 ``scripts/calibrate_r_adjust.py``（Gram-Schmidt 正交化）；本模块只
负责配置 IO——把 r_adjust 写回 ``configs/*.yaml``，保留所有注释与缩进，先备份
``.bak``。

接缝：``write_r_adjust``。只替换 r_adjust 的值行，其它逐字不动。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# 匹配值行（保留前导缩进 + 键名），不碰注释行。
_R_ADJUST_RE = re.compile(r"^(\s*r_adjust:\s*)\[.*?\]\s*$", re.MULTILINE)


def _fmt_rpy(rpy) -> str:
    """格式化 rpy 为 YAML 内联列表字符串（%g 去尾零，与现有 config 风格一致）。"""
    vals = [f"{float(v):.6g}" for v in np.asarray(rpy, dtype=float).ravel()]
    return "[" + ", ".join(vals) + "]"


def write_r_adjust(config_path: str | Path, r_adjust_rpy) -> None:
    """把标定出的 r_adjust 写回 YAML（保留注释，先备份 .bak）。

    Args:
        config_path: YAML 配置路径。
        r_adjust_rpy: 平移 r_adjust [roll, pitch, yaw]（rad），写进所有 r_adjust 行。

    两臂共用同一 base_link，故所有 r_adjust 行写同一组值。
    """
    path = Path(config_path)
    original = path.read_text(encoding="utf-8")

    r_adjust_str = _fmt_rpy(r_adjust_rpy)
    n_adj = len(_R_ADJUST_RE.findall(original))
    if n_adj == 0:
        raise ValueError(f"配置 {path} 中未找到 r_adjust 行")

    new_text = _R_ADJUST_RE.sub(lambda m: m.group(1) + r_adjust_str, original)

    bak = path.with_suffix(path.suffix + ".bak")
    bak.write_text(original, encoding="utf-8")
    path.write_text(new_text, encoding="utf-8")
    logger.info("标定写回 %s：r_adjust=%s（%d 处）；备份 %s", path, r_adjust_str, n_adj, bak)
