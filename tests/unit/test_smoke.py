import importlib

import sim_teleop


def test_package_importable():
    """sim_teleop 包可以被导入。"""
    assert sim_teleop is not None


def test_all_subpackages_importable():
    """所有声明的子包都可以被导入（骨架已就位）。"""
    subpackages = [
        "robots",
        "teleoperators",
        "pose",
        "ik",
        "scene",
        "cameras",
        "events",
        "record",
        "sim",
        "math",
        "safety",
    ]
    for sub in subpackages:
        importlib.import_module(f"sim_teleop.{sub}")
