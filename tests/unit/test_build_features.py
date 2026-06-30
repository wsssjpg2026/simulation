"""build_features_dict 纯函数单元测试。

无线程、无 MuJoCo、无 I/O，属单元级测试。
"""

from sim_teleop.record.record_loop import build_features_dict


class TestBuildFeaturesDict:
    def test_merges_obs_and_action(self):
        obs = {"joint1.pos": float, "joint2.pos": float}
        act = {"joint1.pos": float, "joint2.pos": float}
        features = build_features_dict(obs, act)
        assert "joint1.pos" in features
        assert "joint2.pos" in features
        assert features["joint1.pos"]["dtype"] == "float32"
        assert features["joint1.pos"]["shape"] == (1,)

    def test_no_duplicates(self):
        obs = {"a.pos": float}
        act = {"a.pos": float, "b.pos": float}
        features = build_features_dict(obs, act)
        assert len(features) == 2  # a.pos and b.pos, no duplicates
