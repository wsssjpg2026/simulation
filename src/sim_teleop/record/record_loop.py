"""自定义录制循环 sim_record()（ADR-0005）。

与 LeRobot 标准 record_loop 的核心差异：存储 send_action() 的返回值
（关节角度），而非 Teleop 的输出（笛卡尔增量 ΔT）。

不 fork LeRobot，不 monkey-patch。复用 Robot/Teleoperator 接口。

帧格式遵循 LeRobot 惯例：observation.state 和 action 作为独立向量 key，
避免命名空间冲突（observation 记录动作前的状态，action 记录 IK 目标角度）。

可选传入 EventTrigger（Issue 007）时，episode 生命周期由事件驱动：
- 等待 'start' 信号 → 倒计时 → 录制
- 'end' 信号后继续录制 end_delay_s 秒 → 停止
- 录制结束后 confirm 提示保留/丢弃
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from sim_teleop.events.base import EventTrigger

logger = logging.getLogger(__name__)


def build_features_dict(
    observation_features: dict,
    action_features: dict,
) -> dict[str, dict]:
    """将 SimRobot 的 features 描述转为 LeRobotDataset 格式。

    使用 LeRobot 惯例的向量 key：
    - observation.state：所有关节状态拼成一个向量
    - action：所有关节目标角度拼成一个向量

    Args:
        observation_features: {"joint1.pos": float, ...}
        action_features: {"joint1.pos": float, ...}

    Returns:
        {"observation.state": {"dtype": ..., "shape": (n,), "names": [...]},
         "action": {"dtype": ..., "shape": (n,), "names": [...]}}
    """
    obs_names = list(observation_features.keys())
    act_names = list(action_features.keys())
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(obs_names),),
            "names": obs_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(act_names),),
            "names": act_names,
        },
    }


def _dict_to_vector(d: dict[str, float], keys: list[str]) -> np.ndarray:
    """按 key 顺序提取值，拼成 float32 向量。"""
    return np.array([d[k] for k in keys], dtype=np.float32)


def sim_record(
    robot: Any,
    teleop: Any,
    dataset: Any | None = None,
    fps: int = 30,
    n_frames: int = 100,
    single_task: str = "teleop",
    n_episodes: int = 1,
    event_trigger: EventTrigger | None = None,
) -> None:
    """自定义录制循环。

    每帧：
    1. teleop.step() → 推进输入设备（Mock 中推进帧，ROS 中 no-op）
    2. robot.get_observation() → 关节状态（observation）
    3. teleop.get_action() → ΔT（笛卡尔增量）
    4. robot.send_action(ΔT) → 关节角度（action，写入 dataset）
    5. dataset.add_frame({"observation.state": ..., "action": ..., "task": ...})

    observation 记录的是动作前的当前状态，action 记录的是 IK 目标角度。

    **无 EventTrigger 时**（默认）：按 n_frames × n_episodes 固定录制。
    **有 EventTrigger 时**（Issue 007）：episode 生命周期由事件驱动——
    等待 'start' 信号 + 倒计时后开始录制，'end' 信号后缓冲 end_delay_s
    秒再停止，结束后 confirm 提示保留/丢弃。

    多 episode 时，episode 之间调用 robot.reset()（平滑归位 + 物体重置），
    不录制重置阶段。

    Args:
        robot: 实现 LeRobot Robot 接口的对象（SimRobot）
        teleop: 实现 LeRobot Teleoperator 接口的对象（PikaSenseTeleoperator）
        dataset: LeRobotDataset 实例（None 时不录制，仅运行管线）
        fps: 控制帧率（Hz）
        n_frames: 每个 episode 录制帧数（event_trigger 模式下忽略）
        single_task: 任务标签字符串
        n_episodes: 录制 episode 数上限（>1 时 episode 间自动重置）
        event_trigger: EventTrigger 实例。提供时启用事件驱动模式。
    """
    obs_keys = list(robot.observation_features.keys())
    act_keys = list(robot.action_features.keys())
    frame_dt = 1.0 / fps
    # 每 ~2 秒检查一次 ROS topic 健康（fps * 2 帧 = 2 秒）
    health_check_interval = max(1, fps * 2)

    if event_trigger is not None:
        event_trigger.connect()

    try:
        episode_idx = 0
        needs_reset = False

        while episode_idx < n_episodes:
            if needs_reset:
                if hasattr(robot, "reset"):
                    robot.reset()
                if hasattr(teleop, "reset_reference"):
                    teleop.reset_reference()
                logger.info("Episode %d reset complete", episode_idx)
                needs_reset = False

            if event_trigger is not None:
                if not _wait_for_start(event_trigger, episode_idx):
                    return
                event_trigger.run_start_countdown()

            logger.info("Episode %d/%d started", episode_idx + 1, n_episodes)

            if event_trigger is not None:
                result = _record_episode_events(
                    robot, teleop, dataset, obs_keys, act_keys,
                    frame_dt, single_task, episode_idx, event_trigger,
                    health_check_interval=health_check_interval,
                )
            else:
                result = "end"
                _record_episode_fixed(
                    robot, teleop, dataset, obs_keys, act_keys,
                    frame_dt, n_frames, single_task, episode_idx,
                    health_check_interval=health_check_interval,
                )

            if result == "stop":
                _safe_save_episode(dataset, episode_idx, "(stop)")
                logger.info("Recording stopped by user")
                return

            if result == "rerecord":
                if dataset is not None:
                    dataset.clear_episode_buffer()
                    logger.info("Episode %d discarded (rerecord)", episode_idx + 1)
                needs_reset = True
                continue

            if dataset is not None:
                if event_trigger is not None and not event_trigger.ask_confirm():
                    dataset.clear_episode_buffer()
                    logger.info("Episode %d discarded", episode_idx + 1)
                else:
                    _safe_save_episode(dataset, episode_idx, "")

            needs_reset = True
            episode_idx += 1
    finally:
        if event_trigger is not None:
            event_trigger.disconnect()

    logger.info("sim_record completed: %d episode(s)", n_episodes)


def _safe_save_episode(
    dataset: Any | None, episode_idx: int, suffix: str = ""
) -> None:
    """安全保存 episode，空 buffer 时跳过而非崩溃。

    通过检查 episode_buffer["size"] > 0 预判是否有帧，
    避免裸 except 吞没磁盘满/权限等真实 I/O 错误。
    """
    if dataset is None:
        return
    if dataset.episode_buffer.get("size", 0) == 0:
        logger.warning(
            "Episode %d has no frames, skipping save%s",
            episode_idx + 1,
            suffix,
        )
        return
    dataset.save_episode()
    logger.info("Episode %d saved%s", episode_idx + 1, suffix)


def _wait_for_start(trigger: EventTrigger, episode_idx: int) -> bool:
    """阻塞等待 'start' 信号。返回 False 如果收到 'stop'。"""
    logger.info(
        "Waiting for start signal (episode %d)...", episode_idx + 1
    )
    while True:
        event = trigger.poll()
        if event == "start":
            return True
        if event == "stop":
            return False
        time.sleep(0.01)


def _record_frame(
    robot: Any,
    teleop: Any,
    dataset: Any | None,
    obs_keys: list[str],
    act_keys: list[str],
    single_task: str,
) -> None:
    """录制单帧：step → obs → action → send → add_frame。"""
    if hasattr(teleop, "step"):
        teleop.step()

    obs = robot.get_observation()
    action = teleop.get_action()
    sent_action = robot.send_action(action)

    if dataset is not None:
        frame = {
            "observation.state": _dict_to_vector(obs, obs_keys),
            "action": _dict_to_vector(sent_action, act_keys),
            "task": single_task,
        }
        dataset.add_frame(frame)


def _check_pose_health(teleop: Any) -> None:
    """如果有 check_health 方法则调用，检测 ROS topic 频率/数据过期。"""
    if hasattr(teleop, "check_health"):
        teleop.check_health()


def _record_episode_fixed(
    robot: Any,
    teleop: Any,
    dataset: Any | None,
    obs_keys: list[str],
    act_keys: list[str],
    frame_dt: float,
    n_frames: int,
    single_task: str,
    episode_idx: int,
    health_check_interval: int,
) -> None:
    """固定帧数录制（无 EventTrigger 时的原有行为）。"""
    for frame_idx in range(n_frames):
        loop_start = time.perf_counter()

        _record_frame(robot, teleop, dataset, obs_keys, act_keys, single_task)

        if (frame_idx + 1) % health_check_interval == 0:
            _check_pose_health(teleop)

        elapsed = time.perf_counter() - loop_start
        sleep_time = frame_dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        if (frame_idx + 1) % 30 == 0:
            total_dt = time.perf_counter() - loop_start
            actual_fps = 1.0 / max(total_dt, 1e-6)
            logger.info(
                "Episode %d: frame %d/%d (%.1f Hz)",
                episode_idx + 1, frame_idx + 1, n_frames, actual_fps,
            )

    logger.info(
        "Episode %d ended (%d frames)", episode_idx + 1, n_frames,
    )


def _record_episode_events(
    robot: Any,
    teleop: Any,
    dataset: Any | None,
    obs_keys: list[str],
    act_keys: list[str],
    frame_dt: float,
    single_task: str,
    episode_idx: int,
    trigger: EventTrigger,
    health_check_interval: int,
) -> str:
    """事件驱动录制。

    Returns:
        'stop' — 停止全部录制
        'end' — episode 正常结束
        'rerecord' — 用户请求重录（丢弃当前 episode）

    录制循环中每帧 poll() 一次：
    - 'stop' → 立即返回 'stop'
    - 'start' → 立即返回 'rerecord'（录制中按左箭头 = 丢弃重录）
    - 'end' → trigger.start_end_buffer()，继续录制 end_delay_s 秒后返回 'end'
    - None → 继续录制

    end_delay_s=0 时收到 'end' 后不再录制额外帧。
    """
    trigger.reset_end_buffer()
    end_received = False
    frame_idx = 0

    while True:
        loop_start = time.perf_counter()

        event = trigger.poll()
        if event == "stop":
            logger.info("Episode %d ended (stop, %d frames)", episode_idx + 1, frame_idx)
            return "stop"
        if event == "start":
            logger.info("Episode %d ended (rerecord, %d frames)", episode_idx + 1, frame_idx)
            return "rerecord"
        if event == "end" and not end_received:
            trigger.start_end_buffer()
            end_received = True

        # 检查缓冲是否结束（在录制帧之前，避免 off-by-one）
        if end_received and trigger.is_end_buffer_done():
            logger.info(
                "Episode %d ended after buffer (%d frames)",
                episode_idx + 1, frame_idx,
            )
            return "end"

        _record_frame(robot, teleop, dataset, obs_keys, act_keys, single_task)

        frame_idx += 1
        if frame_idx % health_check_interval == 0:
            _check_pose_health(teleop)

        elapsed = time.perf_counter() - loop_start
        sleep_time = frame_dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        if frame_idx % 30 == 0:
            total_dt = time.perf_counter() - loop_start
            actual_fps = 1.0 / max(total_dt, 1e-6)
            logger.info(
                "Episode %d: frame %d (%.1f Hz)",
                episode_idx + 1, frame_idx, actual_fps,
            )
