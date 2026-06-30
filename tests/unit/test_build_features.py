"""build_features_dict 纯函数单元测试。

无线程、无 MuJoCo、无 I/O，属单元级测试。
"""

from sim_teleop.record.record_loop import build_features_dict


class TestBuildFeaturesDict:
    def test_has_observation_state_key(self):
        obs = {"joint1.pos": float, "joint2.pos": float}
        act = {"joint1.pos": float, "joint2.pos": float}
        features = build_features_dict(obs, act)
        assert "observation.state" in features

    def test_has_action_key(self):
        obs = {"joint1.pos": float}
        act = {"joint1.pos": float}
        features = build_features_dict(obs, act)
        assert "action" in features

    def test_observation_state_shape_matches_n_joints(self):
        obs = {"joint1.pos": float, "joint2.pos": float, "joint3.pos": float}
        act = {"joint1.pos": float}
        features = build_features_dict(obs, act)
        assert features["observation.state"]["shape"] == (3,)

    def test_action_shape_matches_n_joints(self):
        obs = {"joint1.pos": float}
        act = {"joint1.pos": float, "joint2.pos": float}
        features = build_features_dict(obs, act)
        assert features["action"]["shape"] == (2,)

    def test_names_preserve_key_order(self):
        obs = {"joint1.pos": float, "joint2.pos": float}
        act = {"joint1.pos": float, "joint2.pos": float}
        features = build_features_dict(obs, act)
        assert features["observation.state"]["names"] == ["joint1.pos", "joint2.pos"]
        assert features["action"]["names"] == ["joint1.pos", "joint2.pos"]

    def test_dtype_is_float32(self):
        obs = {"a.pos": float}
        act = {"a.pos": float}
        features = build_features_dict(obs, act)
        assert features["observation.state"]["dtype"] == "float32"
        assert features["action"]["dtype"] == "float32"

    def test_no_key_collision(self):
        """observation.state 和 action 是不同 key，不会覆盖。"""
        obs = {"joint1.pos": float}
        act = {"joint1.pos": float}
        features = build_features_dict(obs, act)
        assert len(features) == 2  # observation.state + action, no collision
