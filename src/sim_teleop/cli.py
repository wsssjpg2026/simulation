"""CLI 入口点。

两个命令对应 pyproject.toml 中的 entry points:
- sim-teleop-record: 数据采集录制
- sim-teleop-teleoperate: 纯遥操（不录制）

解析 --robot.scene_path / --teleop.pose_source.type 等 LeRobot 风格点分参数，
通过 factory 构建组件后调用 sim_record。
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import mujoco

from sim_teleop.logging_config import setup_logging
from sim_teleop.record.record_loop import sim_record

logger = logging.getLogger(__name__)


@dataclass
class LoggingOptions:
    """日志初始化选项（收敛 dataset_name + module_levels 的 Data Clump）。

    Attributes:
        dataset_name: 数据集名（决定日志路径 ``data/<dataset>/logs/``）；
            None 时落地 ``data/default/logs/``
        module_levels: 按模块过滤（spec 第 17 行）；None 时无过滤
    """

    dataset_name: str | None = None
    module_levels: dict[str, str] | None = None


@dataclass
class RecordConfig:
    """录制配置（从 CLI 点分参数解析）。

    Attributes:
        scene_path: 场景 YAML 路径（必填）
        pose_source_type: 位姿源类型 "ros" 或 "mock"
        repo_id: LeRobotDataset repo id
        root: 数据集本地根目录
        fps: 控制帧率
        n_frames: 每 episode 帧数（event 模式下忽略）
        n_episodes: episode 数上限
        task: 任务标签
        use_videos: 是否用 mp4 存储相机视频
        use_keyboard: 是否启用键盘 EventTrigger
        start_delay_s: 开始倒计时秒数
        end_delay_s: 结束缓冲秒数
        confirm: episode 后是否确认保留
        record_dataset: 是否写入数据集（teleoperate 模式为 False）
    """

    scene_path: str | None = None
    pose_source_type: str | None = None
    repo_id: str = "sim_teleop/jaka_dual"
    root: str | None = None
    fps: int = 30
    n_frames: int = 100
    n_episodes: int = 1
    task: str = "teleop"
    use_videos: bool = True
    use_keyboard: bool = True
    show_viewer: bool = True
    start_delay_s: float = 3.0
    end_delay_s: float = 0.0
    confirm: bool = False
    record_dataset: bool = True


def _init_logging(
    opts: LoggingOptions,
    log_dir: str | Path | None = None,
) -> None:
    """初始化结构化日志（文件 + 终端双输出）。

    默认日志目录为 ``data/<dataset>/logs/``，按 Issue 008 spec 要求。
    ``opts.module_levels`` 透传给 setup_logging，支持按模块过滤（spec 第 17 行）。
    """
    if log_dir is None:
        name = opts.dataset_name or "default"
        log_dir = Path("data") / name / "logs"
    setup_logging(log_dir=log_dir, module_levels=opts.module_levels)


def record(opts: LoggingOptions | None = None, cfg: RecordConfig | None = None) -> None:
    """启动数据采集录制。

    Args:
        opts: 日志选项
        cfg: 录制配置；None 时从 sys.argv 解析
    """
    opts = opts or LoggingOptions()
    if cfg is None:
        cfg = _parse_record_config(sys.argv[1:])
    _init_logging(opts)
    _run_pipeline(cfg)


def teleoperate(opts: LoggingOptions | None = None, cfg: RecordConfig | None = None) -> None:
    """启动纯遥操（不录制数据集）。

    Args:
        opts: 日志选项
        cfg: 录制配置；None 时从 sys.argv 解析，record_dataset 和
             use_keyboard 强制为 False（纯遥操无需键盘 episode 控制）
    """
    opts = opts or LoggingOptions()
    if cfg is None:
        cfg = _parse_record_config(sys.argv[1:])
    cfg.record_dataset = False
    cfg.use_keyboard = False
    _init_logging(opts)
    _run_pipeline(cfg)


def _run_pipeline(cfg: RecordConfig) -> None:
    """构建组件并运行遥操/录制管线。"""
    from sim_teleop.factory import build_dataset, build_robot, build_teleop, build_trigger

    if not cfg.scene_path:
        raise ValueError(
            "--robot.scene_path is required. "
            "Example: sim-teleop-record --robot.scene_path=configs/jaka_dual_table.yaml"
        )

    logger.info(
        "Starting pipeline: scene=%s, pose_source=%s, dataset=%s, viewer=%s",
        cfg.scene_path,
        cfg.pose_source_type,
        cfg.record_dataset,
        cfg.show_viewer,
    )

    robot = build_robot(cfg.scene_path)
    teleop = build_teleop(cfg.scene_path, cfg.pose_source_type)
    trigger = build_trigger(
        use_keyboard=cfg.use_keyboard,
        start_delay_s=cfg.start_delay_s,
        end_delay_s=cfg.end_delay_s,
        confirm=cfg.confirm,
    )

    robot.connect()
    teleop.connect()

    # rospy.init_node()（在 ROSPoseSource.connect 内调用）会替换 SIGINT handler
    # 为 _ros_signal，导致 Ctrl+C 无法中断 time.sleep()。恢复默认 handler。
    import signal

    signal.signal(signal.SIGINT, signal.default_int_handler)

    dataset = None
    if cfg.record_dataset:
        dataset = build_dataset(
            robot,
            repo_id=cfg.repo_id,
            root=cfg.root,
            fps=cfg.fps,
            use_videos=cfg.use_videos,
        )

    viewer_ctx = _ViewerContext(robot, cfg.show_viewer)
    try:
        with viewer_ctx:
            if cfg.record_dataset or trigger is not None:
                sim_record(
                    robot,
                    teleop,
                    dataset=dataset,
                    fps=cfg.fps,
                    n_frames=cfg.n_frames,
                    n_episodes=cfg.n_episodes,
                    single_task=cfg.task,
                    event_trigger=trigger,
                )
            else:
                _teleop_loop(robot, teleop, viewer_ctx, cfg)
    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C)")
    finally:
        if viewer_ctx is not None:
            viewer_ctx.__exit__(None, None, None)
        teleop.disconnect()
        robot.disconnect()


class _RecenterTrigger:
    """Re-center 触发器：stdin 回车 + 两个 ROS topic，按来源区分模式。

    consume() 返回触发的模式：
    - "full"   ← /sim_teleop/recenter：重锁基准 + 朝向同步 + 两臂 y 间距对齐
    - "orient" ← /sim_teleop/recenter_orient：重锁基准 + 朝向同步，**位置不变**
    - None     ← 无待处理请求

    stdin 回车映射到 stdin_mode（默认 "orient"，与 scripts/recenter.sh 默认一致）；
    stdin 不可用（EOF，如默认 conda run 不转发 stdin）时监听线程自动退出，不影响遥操。
    """

    MODE_FULL = "full"
    MODE_ORIENT = "orient"
    RECENTER_TOPIC_FULL = "/sim_teleop/recenter"
    RECENTER_TOPIC_ORIENT = "/sim_teleop/recenter_orient"

    def __init__(self, poll_interval: float = 0.2, stdin_mode: str = MODE_ORIENT):
        self._pending: str | None = None
        self._lock = threading.Lock()
        self._poll_interval = poll_interval
        self._stdin_mode = stdin_mode
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """启动 stdin 监听线程（尽力而为）+ ROS topic 订阅（稳定）。"""
        import select

        def _watch() -> None:
            while True:
                try:
                    ready, _, _ = select.select(
                        [sys.stdin], [], [], self._poll_interval
                    )
                    if ready:
                        # readline() 在 EOF（stdin 被关闭/未转发，如默认 conda run）
                        # 时返回 ''。此时必须退出，否则 select 会立即反复返回
                        # ready → 持续触发 re-center → 每帧重锁 T_begin/T_zero
                        # → 机械臂无法累积运动（"卡死"）。
                        if not self._on_line(sys.stdin.readline()):
                            logger.info(
                                "Re-center: stdin 不可用（EOF），改用 ROS topic："
                                "full=%s | orient=%s",
                                self.RECENTER_TOPIC_FULL, self.RECENTER_TOPIC_ORIENT,
                            )
                            break
                except (OSError, ValueError):
                    break  # stdin 不可选 → 退出监听（不影响遥操）
                except Exception:  # noqa: BLE001 - 监听线程不得拖垮遥操
                    break

        self._thread = threading.Thread(target=_watch, daemon=True)
        self._thread.start()

        # ROS topic 订阅（稳定通道，不依赖 stdin/TTY）
        try:
            import rospy
            from std_msgs.msg import Empty

            rospy.Subscriber(
                self.RECENTER_TOPIC_FULL, Empty,
                lambda _msg: self.request(self.MODE_FULL),
            )
            rospy.Subscriber(
                self.RECENTER_TOPIC_ORIENT, Empty,
                lambda _msg: self.request(self.MODE_ORIENT),
            )
            logger.info(
                "Re-center (ROS topic): full=%s | orient=%s",
                self.RECENTER_TOPIC_FULL, self.RECENTER_TOPIC_ORIENT,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("Re-center ROS topic 订阅失败: %s", e)

    def _on_line(self, line: str) -> bool:
        """处理一行 stdin 输入。返回 False 表示 EOF，调用方应停止监听。

        - 空串 '' = EOF（stdin 关闭/未转发）→ 不触发，返回 False
        - 任何非空（含纯 '\\n' 回车）→ 触发 stdin_mode 一次，返回 True
        """
        if line == "":
            return False
        self.request(self._stdin_mode)
        return True

    def request(self, mode: str = MODE_FULL) -> None:
        """记录一次 re-center 请求及其模式（ROS 回调 / 测试用）。

        Args:
            mode: "full" 或 "orient"；默认 "full"（向后兼容无参调用）。
        """
        with self._lock:
            self._pending = mode

    def consume(self) -> str | None:
        """主循环调用：返回待处理请求的模式（"full"/"orient"）并清掉，无则 None。

        连续多次不同模式触发时，最后一次为准（合并为一次 consume）。
        """
        with self._lock:
            mode = self._pending
            self._pending = None
            return mode


def _teleop_loop(
    robot, teleop, viewer_ctx: "_ViewerContext", cfg: RecordConfig
) -> None:
    """纯遥操循环（不录制数据集）。

    启动前先 robot.reset() 归位到 home_qpos（避免从 qpos0 奇异点出发），
    再按控制帧率循环 step → get_action → send_action，直到 viewer 窗口关闭。

    在终端按回车可 re-center：重新锁定 T_begin + T_zero 于当前位姿，
    使"当前 pika 位姿 ↔ 当前机械臂位姿"成为新中立位，便于用户建立控制映射。
    """
    import time

    logger.info("Moving arms to home position...")
    robot.reset()
    teleop.reset_reference()

    recenter = _RecenterTrigger()
    recenter.start()
    logger.info(
        "Re-center: 拿起 pika 摆好握姿后，在任一 ROS 终端执行：\n"
        "  rostopic pub /sim_teleop/recenter_orient std_msgs/Empty --once  "
        "# 仅同步姿态（默认，位置不变）\n"
        "  rostopic pub /sim_teleop/recenter       std_msgs/Empty --once  "
        "# 完整（姿态 + 两臂 y 间距）\n"
        "（或 bash scripts/recenter.sh [full]）"
    )

    frame_dt = 1.0 / cfg.fps
    logger.info("Teleop loop started (close viewer window to exit)")
    while viewer_ctx.is_running():
        mode = recenter.consume()
        if mode is not None:
            teleop.reset_reference()
            get_poses = getattr(teleop, "get_latest_poses", None)
            if get_poses is not None:
                try:
                    poses = get_poses()
                    rots = {s: r for s, (_p, r) in poses.items()}
                    poss = {s: p for s, (p, _r) in poses.items()}
                    # full=朝向 + y 间距对齐；orient=仅朝向，位置不变（见 ADR-0010）
                    robot.recenter_to_pika(
                        rots, poss, align_spacing=(mode == recenter.MODE_FULL)
                    )
                    if mode == recenter.MODE_FULL:
                        detail = "臂朝向 + 两臂 y 间距已对齐 pika"
                    else:
                        detail = "臂朝向已同步 pika，位置不变"
                    logger.info(
                        "Re-centered (%s): T_begin + T_zero re-locked; %s",
                        mode, detail,
                    )
                except Exception as e:  # noqa: BLE001
                    # 对齐失败也要重锁 Robot 侧基准（ADR-0010：仅重锁基准）。
                    # recenter_to_pika 未执行或中途失败 → 这里兜底重锁 T_zero。
                    robot.reset_reference()
                    logger.warning("对齐失败（仅重锁基准）: %s", e)
            else:
                # 单臂 teleop 无 get_latest_poses → 仅重锁基准，不做多臂对齐
                robot.reset_reference()
                logger.info("Re-centered: T_begin + T_zero re-locked at current pose")
        teleop.step()
        action = teleop.get_action()
        robot.send_action(action)
        time.sleep(frame_dt)
    logger.info("Teleop loop ended (viewer closed)")


class _ViewerContext:
    """MuJoCo 被动 viewer 管理器。

    **关键线程安全设计**：viewer 使用独立的 ``MjData``（``_viewer_data``），
    而非 SimThread 正在步进的 ``_data``。否则 ``viewer.sync()`` 内部的
    ``mj_copyDataVisual`` 会因物理线程占用 mjData 栈而报错
    ("attempting to copy mjData while stack is in use")。

    同步流程：snapshot → 复制 qpos/qvel → mj_forward(viewer_data) → sync()。
    """

    def __init__(self, robot, show_viewer: bool):
        self._robot = robot
        self._show_viewer = show_viewer
        self._viewer = None
        self._sync_thread = None
        sim_thread = robot._sim_thread
        self._model = sim_thread.model
        self._viewer_data = mujoco.MjData(self._model)

    def __enter__(self):
        if not self._show_viewer:
            return self
        try:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(
                self._model, self._viewer_data
            )
            import threading
            import time

            def _sync_loop():
                while self._viewer is not None and self._viewer.is_running():
                    self._sync_once()
                    time.sleep(1.0 / 30)

            self._sync_thread = threading.Thread(target=_sync_loop, daemon=True)
            self._sync_thread.start()
            logger.info("MuJoCo viewer launched")
        except Exception as e:
            logger.warning("Viewer launch failed (headless?): %s", e)
            self._viewer = None
        return self

    def _sync_once(self) -> None:
        """从 SimThread 快照同步到 viewer_data，刷新渲染。

        1. get_snapshot() 返回锁内冻结的 qpos/qvel 副本（安全）
        2. 复制到 _viewer_data（独立 MjData，不被物理线程触碰）
        3. mj_forward 重算 body/site 位置供渲染
        4. viewer.sync() 在干净的 _viewer_data 上渲染
        """
        sim_thread = self._robot._sim_thread
        snap = sim_thread.get_snapshot()
        self._viewer_data.qpos[:] = snap.qpos
        self._viewer_data.qvel[:] = snap.qvel
        mujoco.mj_forward(self._model, self._viewer_data)
        if self._viewer is not None:
            self._viewer.sync()

    def __exit__(self, *args):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        logger.info("Viewer closed")

    def is_running(self) -> bool:
        """viewer 是否仍在运行（无 viewer 时返回 True，由其他机制控制退出）。"""
        if self._viewer is None:
            return True
        return self._viewer.is_running()


def _parse_module_levels(pairs: list[str] | None) -> dict[str, str] | None:
    """解析 ``--module-level`` 重复选项为字典。

    Args:
        pairs: 形如 ``["rospy:WARNING", "sim:DEBUG"]`` 的列表

    Returns:
        ``{"rospy": "WARNING", "sim": "DEBUG"}``；输入为空/None 时返回 None

    Raises:
        ValueError: 任一条目不含 ``:`` 分隔符
    """
    if not pairs:
        return None
    result: dict[str, str] = {}
    for p in pairs:
        if ":" not in p:
            raise ValueError(
                f"Invalid --module-level '{p}', expected format module:LEVEL"
            )
        mod, _, lvl = p.partition(":")
        result[mod] = lvl
    return result


def _parse_opts(opts: list[str]) -> LoggingOptions:
    """解析 ``--dataset``/``--module-level`` 选项为 LoggingOptions。"""
    parser = argparse.ArgumentParser(prog="sim-teleop", add_help=False)
    parser.add_argument(
        "--dataset", default=None, help="数据集名（日志路径 data/<dataset>/logs/）"
    )
    parser.add_argument(
        "--module-level",
        action="append",
        default=None,
        help="按模块过滤，格式 module:LEVEL（如 rospy:WARNING），可重复",
    )
    ns = parser.parse_known_args(opts)[0]
    return LoggingOptions(
        dataset_name=ns.dataset,
        module_levels=_parse_module_levels(ns.module_level),
    )


def _parse_record_config(opts: list[str]) -> RecordConfig:
    """解析 LeRobot 风格点分 CLI 参数为 RecordConfig。"""
    parser = argparse.ArgumentParser(prog="sim-teleop-record", add_help=False, allow_abbrev=False)
    parser.add_argument("--robot.scene_path", dest="scene_path", default=None)
    parser.add_argument(
        "--teleop.pose_source.type", dest="pose_source_type", default=None
    )
    parser.add_argument("--dataset.repo_id", dest="repo_id", default="sim_teleop/jaka_dual")
    parser.add_argument("--dataset.root", dest="root", default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--n-frames", dest="n_frames", type=int, default=100)
    parser.add_argument("--n-episodes", dest="n_episodes", type=int, default=1)
    parser.add_argument("--task", default="teleop")
    parser.add_argument(
        "--no-videos", dest="use_videos", action="store_false", default=True
    )
    parser.add_argument(
        "--no-keyboard", dest="use_keyboard", action="store_false", default=True
    )
    parser.add_argument(
        "--no-viewer", dest="show_viewer", action="store_false", default=True
    )
    parser.add_argument("--start-delay", dest="start_delay_s", type=float, default=3.0)
    parser.add_argument("--end-delay", dest="end_delay_s", type=float, default=0.0)
    parser.add_argument(
        "--confirm", action="store_true", default=False
    )
    ns = parser.parse_known_args(opts)[0]
    return RecordConfig(
        scene_path=ns.scene_path,
        pose_source_type=ns.pose_source_type,
        repo_id=ns.repo_id,
        root=ns.root,
        fps=ns.fps,
        n_frames=ns.n_frames,
        n_episodes=ns.n_episodes,
        task=ns.task,
        use_videos=ns.use_videos,
        use_keyboard=ns.use_keyboard,
        show_viewer=ns.show_viewer,
        start_delay_s=ns.start_delay_s,
        end_delay_s=ns.end_delay_s,
        confirm=ns.confirm,
    )


def _main(argv: list[str] | None = None) -> None:
    """命令行派发（可测试核心）。

    解析命令（record/teleoperate）与选项，贯通到 record/teleoperate → _init_logging，
    使 spec 第 17 行「按模块过滤」与第 21 行「``data/<dataset>/logs``」生效。

    Args:
        argv: 参数列表（不含程序名）；None 时取 sys.argv[1:]
    """
    args = sys.argv[1:] if argv is None else argv
    # 命令为首个非选项参数；缺省/以 - 开头时默认 record
    if not args or args[0].startswith("-"):
        cmd, opts = "record", args
    else:
        cmd, opts = args[0], args[1:]

    log_opts = _parse_opts(opts)
    if cmd == "record":
        record(log_opts)
    elif cmd == "teleoperate":
        teleoperate(log_opts)
    else:
        print(f"Unknown command: {cmd}. Use 'record' or 'teleoperate'.")
        sys.exit(1)


def record_entry() -> None:
    """console_scripts 入口（sim-teleop-record）：从 sys.argv 解析并派发到 record。

    setuptools console_scripts 零参调用目标函数，故 sys.argv 中的
    --dataset/--module-level 必须由此入口解析（否则 spec 第 17/21 行生产失效）。
    """
    _main(["record", *sys.argv[1:]])


def teleoperate_entry() -> None:
    """console_scripts 入口（sim-teleop-teleoperate）：从 sys.argv 解析并派发到 teleoperate。"""
    _main(["teleoperate", *sys.argv[1:]])


if __name__ == "__main__":
    _main()
