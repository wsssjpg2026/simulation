"""Regression test: viewer must not share MjData with the physics thread.

Bug: _ViewerContext passed sim_thread.data directly to launch_passive,
causing mj_copyDataVisual "stack is in use" errors because mj_step
runs concurrently on the same MjData.

Fix invariant: the viewer uses its own MjData, synced from snapshots.
"""
from pathlib import Path

import numpy as np

TEST_ARM_XML = str(Path(__file__).parent.parent / "assets" / "test_arm_6dof.xml")


def test_viewer_uses_separate_data():
    """_ViewerContext must create a separate MjData, not sim_thread._data."""
    from sim_teleop.cli import _ViewerContext
    from sim_teleop.robots.sim_robot import SimRobot

    robot = SimRobot(TEST_ARM_XML)
    robot.connect()
    try:
        ctx = _ViewerContext(robot, show_viewer=False)
        assert ctx._viewer_data is not None, "viewer_data should be created"
        assert ctx._viewer_data is not robot._sim_thread._data, (
            "viewer must use a SEPARATE MjData — sharing causes "
            "mj_copyDataVisual 'stack in use' errors"
        )
    finally:
        robot.disconnect()


def test_viewer_sync_copies_snapshot():
    """_sync_once copies snapshot qpos into viewer_data (not sim thread data)."""
    import time

    from sim_teleop.cli import _ViewerContext
    from sim_teleop.robots.sim_robot import SimRobot

    robot = SimRobot(TEST_ARM_XML)
    robot.connect()
    try:
        ctx = _ViewerContext(robot, show_viewer=False)
        time.sleep(0.1)  # let sim thread step

        ctx._sync_once()

        snap = robot._sim_thread.get_snapshot()
        np.testing.assert_allclose(ctx._viewer_data.qpos, snap.qpos)
        assert ctx._viewer_data is not robot._sim_thread._data
    finally:
        robot.disconnect()
