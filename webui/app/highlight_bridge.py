#!/usr/bin/env python3
"""
高光剪辑桥接层
==============
**不重写高光逻辑**，而是以模块方式加载 `src/pingpong_highlight.py` 并调用它的
`main()`，只负责构造 argv、把它的 stdout 转发成日志行、捕获 SystemExit。

这样业务逻辑永远与源脚本一致（参数默认值、回合判定、特效渲染全部沿用），
以后改源脚本，WebUI 自动跟着变。

用法:
    from highlight_bridge import run_highlight
    r = run_highlight(video, jsonl, output, {"highlight_top_n": 10}, log=print)
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import time
import traceback

# 允许通过环境变量指定脚本位置（打包后脚本会随程序一起放进资源目录）
_ENV_PATH = "PPH_HIGHLIGHT_SCRIPT"

_PARAM_FLAGS = {
    # 通用
    "output_height": "--output-height",
    "no_audio": "--no-audio",
    "encoder": "--encoder",
    "debug": "--debug",
    # 剪辑开关（值为 True 用 --cut，False 用 --no-cut）
    "cut": "--cut",
    # 回合判定
    "min_rally_seconds": "--min-rally-seconds",
    "min_rally_frames": "--min-rally-frames",
    "rally_start": "--rally-start",
    "min_rally_bounce_count": "--min-rally-bounce-count",
    "min_rally_speed_top_n": "--min-rally-speed-top-n",
    "min_static_ball_count": "--min-static-ball-count",
    "ball_conf": "--ball-conf",
    "table_conf": "--table-conf",
    "table_edge_tol": "--table-edge-tol",
    "out_of_table_timeout": "--out-of-table-timeout",
    "rally_lost_timeout": "--rally-lost-timeout",
    "no_bounce_timeout": "--no-bounce-timeout",
    "near_player_timeout": "--near-player-timeout",
    "near_player_held_ratio": "--near-player-held-ratio",
    "end_confirm_window": "--end-confirm-window",
    "fault_confirm_window": "--fault-confirm-window",
    "max_jump_ratio": "--max-jump-ratio",
    "corridor_margin": "--corridor-margin",
    "corridor_extend": "--corridor-extend",
    "corridor_max_drop": "--corridor-max-drop",
    "center_dist_ratio": "--center-dist-ratio",
    "court_cluster": "--court-cluster",
    "match_algo": "--match-algo",
    "camera_mode": "--camera-mode",
    # 片段与缓冲
    "pre_buffer": "--pre-buffer",
    "post_buffer": "--post-buffer",
    "merge_gap": "--merge-gap",
    # 前置精彩回合
    "highlight_top_n": "--highlight-top-n",
    "highlight_min_duration": "--highlight-min-duration",
    "highlight_min_bounce_count": "--highlight-min-bounce-count",
    "highlight_black_gap": "--highlight-black-gap",
    "no_highlight_prepend": "--no-highlight-prepend",
    # 特效
    "fx_level": "--fx-level",
    "trail_sec": "--trail-sec",
    "prepend_fx": "--prepend-fx",
    "main_fx": "--main-fx",
    "no_player_fx": "--no-player-fx",
}

_BOOL_FLAGS = {"no_audio", "debug", "court_cluster", "no_highlight_prepend", "no_player_fx"}
# 这些参数本身是"布尔对"：True 走 --flag，False 走 --no-flag
_NEGATED_FLAGS = {"cut"}


# 高光脚本的两份实现：
#   yolo   -> src/pingpong_highlight.py            (YOLO / RF-DETR / 默认链路)
#   rtmdet -> src_rtmdet/pingpong_highlight_rtmdet.py  (RTMDet 960x544 专用阈值分支)
_SCRIPTS = {
    "yolo": ("src", "pingpong_highlight.py", "pingpong_highlight.py"),
    "rtmdet": ("src_rtmdet", "pingpong_highlight_rtmdet.py",
               "pingpong_highlight_rtmdet.py"),
}
_ENV_OVERRIDE = {"yolo": _ENV_PATH, "rtmdet": "PPH_HIGHLIGHT_SCRIPT_RTMDET"}


def _candidate_paths(kind: str = "yolo") -> list[str]:
    sub, name, flat = _SCRIPTS.get(kind, _SCRIPTS["yolo"])
    here = os.path.dirname(os.path.abspath(__file__))
    # webui/app -> 项目根
    root = os.path.abspath(os.path.join(here, "..", ".."))
    cands = [os.environ.get(_ENV_OVERRIDE.get(kind, _ENV_PATH), "")]
    try:
        from paths import resource  # 打包版/非打包版都能解析资源目录
        cands.append(resource(sub, name))
        cands.append(resource(flat))
    except Exception:
        pass
    cands.append(os.path.join(root, sub, name))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.insert(0, os.path.join(meipass, flat))
        cands.insert(0, os.path.join(meipass, sub, name))
    cands.insert(0, os.path.join(here, name))
    # 明文优先；打包后只有 .enc，也认
    return [c for c in cands if c and (os.path.exists(c) or os.path.exists(c + ".enc"))]


def find_script(kind: str = "yolo") -> str:
    """返回要执行的高光脚本路径（kind='yolo' | 'rtmdet'）。"""
    cands = _candidate_paths(kind)
    if not cands:
        name = _SCRIPTS.get(kind, _SCRIPTS["yolo"])[1]
        raise FileNotFoundError(
            f"找不到 {name}（kind={kind}）；打包时需把它放进 src/ 或 src_rtmdet/")
    return cands[0]


def _load_module(path: str | None = None, kind: str = "yolo"):
    """加载高光脚本（明文 .py 或加密 .py.enc，按路径缓存）。"""
    import asset_io
    return asset_io.load_module(path or find_script(kind))


class _LineWriter(io.TextIOBase):
    """把脚本 stdout（含 \r 刷新的进度行）按行切出来回调上去。"""

    def __init__(self, cb):
        super().__init__()
        self._cb = cb
        self._buf = ""

    def write(self, s):  # noqa: D102
        if not s:
            return 0
        self._buf += s
        while True:
            positions = [p for p in (self._buf.find("\n"), self._buf.find("\r")) if p >= 0]
            if not positions:
                break
            j = min(positions)
            line, self._buf = self._buf[:j], self._buf[j + 1:]
            line = line.strip()
            if line:
                self._cb(line)
        return len(s)

    def flush(self):
        if self._buf.strip():
            self._cb(self._buf.strip())
            self._buf = ""


def build_argv(video: str, jsonl: str, output: str,
               params: dict | None = None) -> list[str]:
    argv = ["pingpong_highlight.py",
            "--video", os.path.abspath(video),
            "--raw-detections", os.path.abspath(jsonl),
            "--output", os.path.abspath(output)]
    for key, val in (params or {}).items():
        flag = _PARAM_FLAGS.get(key)
        if not flag or val is None or val == "":
            continue
        if key in _NEGATED_FLAGS:
            argv.append(flag if val else flag.replace("--", "--no-", 1))
        elif key in _BOOL_FLAGS:
            if val:
                argv.append(flag)
        else:
            argv += [flag, str(val)]
    return argv



def run_highlight(video: str, jsonl: str, output: str,
                  params: dict | None = None,
                  log=None, script_kind: str = "yolo") -> dict:
    """调用源脚本完成高光剪辑。返回 {ok, returncode, output, duration_sec}。"""
    log = log or (lambda _m: None)
    os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)

    argv = build_argv(video, jsonl, output, params)
    log("高光剪辑: " + " ".join(argv))

    script_path = find_script(script_kind)
    argv[0] = os.path.basename(script_path)[: -len(".enc")] \
        if script_path.endswith(".enc") else os.path.basename(script_path)
    log(f"高光脚本: {os.path.basename(script_path)} (kind={script_kind})")
    mod = _load_module(script_path, script_kind)
    old_argv, old_stdout, old_stderr = sys.argv, sys.stdout, sys.stderr
    writer = _LineWriter(log)
    t0 = time.perf_counter()
    code = 0
    err = None
    try:
        sys.argv = argv
        sys.stdout = writer  # type: ignore[assignment]
        sys.stderr = writer  # type: ignore[assignment]
        mod.main()
    except SystemExit as e:
        code = int(e.code or 0)
    except Exception as e:  # 让脚本内部的异常变成任务失败而不是进程崩溃
        code = 1
        err = f"{type(e).__name__}: {e}"
        log("❌ 高光脚本异常: " + err)
        log(traceback.format_exc())
    finally:
        try:
            writer.flush()
        finally:
            sys.argv, sys.stdout, sys.stderr = old_argv, old_stdout, old_stderr

    dur = time.perf_counter() - t0
    exists = os.path.exists(output)
    ok = (code == 0) and exists
    # 源脚本的退出码语义: 0=成功, 1=参数/IO问题, 2=没有有效回合(业务结果不是故障)
    if code == 2:
        log("ℹ️ 未检测到有效回合（源脚本返回 2），这是业务结果而非故障")
    if ok:
        log(f"高光完成: {output} ({os.path.getsize(output) / 1024 / 1024:.1f} MB, "
            f"{dur:.1f}s)")
    return {
        "ok": ok,
        "returncode": code,
        "no_rally": code == 2,
        "output": output if exists else None,
        "duration_sec": round(dur, 1),
        "error": err,
    }
