"""PoseSource 抽象基类的测试。

验证接口行为：定义了正确的抽象方法，不能直接实例化，
子类必须实现所有抽象方法才能实例化。
"""

import pytest

from sim_teleop.pose.base import PoseSource


def test_cannot_instantiate_abc():
    """PoseSource 是抽象基类，不能直接实例化。"""
    with pytest.raises(TypeError):
        PoseSource()


def test_abstract_methods_exist():
    """PoseSource 声明了四个抽象方法。"""
    expected = {"connect", "disconnect", "get_latest_pose", "get_latest_gripper"}
    assert expected.issubset(PoseSource.__abstractmethods__)


def test_incomplete_subclass_cannot_instantiate():
    """缺少抽象方法实现的子类不能实例化。"""

    class Incomplete(PoseSource):
        def connect(self):
            pass

    with pytest.raises(TypeError):
        Incomplete()
