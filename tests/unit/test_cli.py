"""CLI 入口测试。

验证 pyproject.toml 注册的两个 entry point 能正确导入。
"""

from sim_teleop.cli import record, teleoperate


def test_record_is_callable():
    """record 函数可以被导入且是可调用的。"""
    assert callable(record)


def test_teleoperate_is_callable():
    """teleoperate 函数可以被导入且是可调用的。"""
    assert callable(teleoperate)
