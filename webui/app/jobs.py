#!/usr/bin/env python3
"""
任务管理与编排
==============
语义对齐 `src/run_pipeline.py`：
  - 输入可以是单个视频文件，也可以是目录（目录只扫当前层，按文件名排序）
  - 目录批量时**模型只加载一次**，所有视频复用同一个 OnnxDetector
  - 每个视频走：推理 -> 高光（调用 src/pingpong_highlight.py 本体）-> 日志压缩

单 GPU，任务队列串行；一个"任务"可包含多个视频。
"""

from __future__ import annotations

import gzip
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import inference_job
from highlight_bridge import run_highlight
from onnx_engine import DetectorConfig, OnnxDetector
from rtmdet_engine import RtmDetDetector
from postprocess_bridge import run_narration, run_watermark

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv",
              ".wmv", ".m4v", ".mpg", ".mpeg", ".ts", ".3gp"}


def _now() -> float:
    return time.time()


def find_video_files(directory: str) -> list[str]:
    """与 run_pipeline.find_video_files 一致：只扫当前层，按文件名排序。"""
    out = []
    try:
        for entry in sorted(os.scandir(directory), key=lambda e: e.name.lower()):
            if entry.is_file(follow_symlinks=False) and \
                    Path(entry.name).suffix.lower() in VIDEO_EXTS:
                out.append(entry.path)
    except OSError:
        pass
    return out


def list_dir(path: str) -> dict:
    """给前端文件浏览器用：子目录 + 视频文件。"""
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(p):
        raise NotADirectoryError(p)
    dirs, videos = [], []
    try:
        for e in sorted(os.scandir(p), key=lambda x: x.name.lower()):
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    dirs.append(e.name)
                elif Path(e.name).suffix.lower() in VIDEO_EXTS:
                    videos.append({"name": e.name,
                                   "mb": round(e.stat().st_size / 1024 / 1024, 1)})
            except OSError:
                continue
    except PermissionError:
        pass
    parent = os.path.dirname(p)
    return {"path": p, "parent": parent if parent != p else None,
            "dirs": dirs, "videos": videos}


@dataclass
class VideoItem:
    index: int
    name: str
    src_path: str
    out_dir: str
    status: str = "pending"      # pending / running / done / failed / cancelled
    result: dict = field(default_factory=dict)
    error: str = ""

    def brief(self) -> dict:
        out = self.result.get("output")
        return {
            "index": self.index,
            "name": self.name,
            "status": self.status,
            "error": self.error,
            "size_mb": out["size_mb"] if out else None,
            "frames": self.result.get("inference", {}).get("frames"),
            "fps": self.result.get("inference", {}).get("fps"),
            "video_url": (f"/api/jobs/{self.result.get('job_id')}/videos/{self.index}"
                          if out else None),
        }

    # ---- 持久化 ----
    def to_persist(self) -> dict:
        return {"index": self.index, "name": self.name, "src_path": self.src_path,
                "out_dir": self.out_dir, "status": self.status,
                "error": self.error, "result": self.result}

    @classmethod
    def from_persist(cls, d: dict) -> "VideoItem":
        item = cls(index=int(d.get("index", 0)), name=d.get("name", ""),
                   src_path=d.get("src_path", ""), out_dir=d.get("out_dir", ""),
                   status=d.get("status", "done"), error=d.get("error", ""))
        item.result = d.get("result") or {}
        return item


class Job:
    def __init__(self, videos: list[VideoItem], params: dict, source: str,
                 job_id: str | None = None):
        self.id = job_id or uuid.uuid4().hex[:12]
        self.videos = videos
        self.params = params or {}
        self.source = source              # 显示用的输入（文件或目录路径）
        self.status = "queued"
        self.stage = ""
        self.progress: dict = {}
        self.logs: deque[str] = deque(maxlen=4000)
        self.result: dict = {}
        self.error = ""
        self.created_at = _now()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.cancel_requested = False
        self.current_index = -1
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        for v in videos:
            v.result.setdefault("job_id", self.id)

    # ---- 对外 ----
    def to_dict(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "source": self.source,
                "status": self.status,
                "stage": self.stage,
                "progress": dict(self.progress),
                "result": dict(self.result),
                "error": self.error,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "current_index": self.current_index,
                "videos": [v.brief() for v in self.videos],
                "log_tail": list(self.logs)[-40:],
            }

    def summary(self) -> dict:
        done = sum(1 for v in self.videos if v.status == "done")
        failed = sum(1 for v in self.videos if v.status == "failed")
        return {"total": len(self.videos), "done": done, "failed": failed,
                "pending": len(self.videos) - done - failed}

    # ---- 事件广播 ----
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=800)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def _broadcast(self, msg: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def add_log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            self.logs.append(line)
        self._broadcast({"type": "log", "data": line})

    def update_progress(self, patch: dict) -> None:
        with self._lock:
            self.progress.update(patch)
            snap = dict(self.progress)
        self._broadcast({"type": "progress", "data": snap})

    def set_status(self, status: str, stage: str | None = None) -> None:
        with self._lock:
            self.status = status
            if stage is not None:
                self.stage = stage
        self._broadcast({"type": "status", "data": {"status": status,
                                                    "stage": self.stage}})

    def video_changed(self, index: int) -> None:
        with self._lock:
            self.current_index = index
            snap = [v.brief() for v in self.videos]
        self._broadcast({"type": "videos", "data": snap})

    # ---- 持久化 ----
    def to_persist(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "params": self.params,
            "status": self.status,
            "stage": self.stage,
            "progress": dict(self.progress),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "videos": [v.to_persist() for v in self.videos],
        }

    @classmethod
    def from_persist(cls, d: dict) -> "Job":
        videos = [VideoItem.from_persist(v) for v in (d.get("videos") or [])]
        job = cls(videos, d.get("params") or {}, d.get("source") or "",
                  job_id=d.get("id") or uuid.uuid4().hex[:12])
        job.status = d.get("status") or "done"
        job.stage = d.get("stage") or "done"
        job.progress = d.get("progress") or {}
        job.result = d.get("result") or {}
        job.error = d.get("error") or ""
        job.created_at = float(d.get("created_at") or time.time())
        job.started_at = d.get("started_at")
        job.finished_at = d.get("finished_at")
        return job


class JobManager:
    """串行任务队列；模型按档位分别常驻，批量视频共用。"""

    def __init__(self, workspace: str, models: dict[str, str], default_model: str,
                 model_kinds: dict[str, str] | None = None,
                 model_defaults: dict[str, dict] | None = None):
        self.workspace = os.path.abspath(workspace)
        self.models = dict(models)
        self.default_model = default_model
        self.model_kinds = dict(model_kinds or {})
        self.model_defaults = dict(model_defaults or {})
        os.makedirs(self.workspace, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._detectors: dict[str, OnnxDetector] = {}
        self._worker = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._worker.start()
        restored = self._restore_jobs()
        if restored:
            print(f"[jobs] 已从磁盘恢复 {restored} 条历史记录（{self.workspace}）")

    @property
    def model_loaded(self) -> bool:
        return bool(self._detectors)

    @property
    def loaded_models(self) -> list[str]:
        return sorted(self._detectors.keys())

    def has_active_jobs(self) -> bool:
        """是否有排队中或正在跑的任务（退程序前要拦一下）。"""
        with self._lock:
            return any(j.status in ("queued", "running") for j in self.jobs.values())

    # ---- 历史持久化 ----
    MAX_RESTORE = 80

    def _meta_path(self, job_id: str) -> str:
        return os.path.join(self.workspace, job_id, "job.json")

    def _persist(self, job: Job) -> None:
        """把任务快照写到 <workspace>/<job_id>/job.json：刷新页面、重启程序后都能恢复记录。"""
        path = self._meta_path(job.id)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(job.to_persist(), f, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            pass

    def _restore_jobs(self) -> int:
        """启动时从 workspace 恢复历史任务（只读，不重新排队）。"""
        try:
            entries = [e for e in os.scandir(self.workspace) if e.is_dir()]
        except OSError:
            return 0
        try:
            entries.sort(key=lambda e: e.stat().st_mtime, reverse=True)
        except OSError:
            pass
        n = 0
        for e in entries[:self.MAX_RESTORE]:
            try:
                job = self._job_from_disk(e.path)
            except Exception:
                job = None
            if job is None:
                continue
            with self._lock:
                self.jobs[job.id] = job
            n += 1
        return n

    def _job_from_disk(self, job_dir: str) -> Job | None:
        meta = os.path.join(job_dir, "job.json")
        if not os.path.exists(meta):
            return self._job_from_legacy_dirs(job_dir)
        with open(meta, encoding="utf-8") as f:
            job = Job.from_persist(json.load(f))

        was_live = job.status in ("queued", "running")

        # 成品在 = 这个视频确实跑完了；成品没了就不假装能播放
        for v in job.videos:
            out = v.result.get("output") or {}
            if out and os.path.exists(out.get("path") or ""):
                v.status, v.error = "done", ""
            elif out:
                v.result.pop("output", None)
                if v.status == "done":
                    v.status, v.error = "failed", "成品文件已不存在"
            elif v.status in ("pending", "running"):
                v.status = "interrupted"
                v.error = v.error or "程序重启，任务被中断"
            elif v.status == "done":
                v.status, v.error = "failed", "成品文件已不存在"

        # 上次没跑完（进程被关掉）→ 不要显示成"进行中"
        if was_live:
            unfinished = any(v.status in ("pending", "running", "interrupted")
                             for v in job.videos)
            job.status = "interrupted" if unfinished else "done"
            job.stage = "done"
            if unfinished:
                job.error = job.error or "程序重启，任务已中断"
                job.add_log("⚠️ 程序重启，该任务被中断（未完成的视频需重新处理）")

        job.result["summary"] = job.summary()
        return job

    @staticmethod
    def _job_from_legacy_dirs(job_dir: str) -> Job | None:
        """老任务目录（没有 job.json）：从 00_xxx/highlight.mp4 反推一条记录。"""
        try:
            subs = [d for d in os.scandir(job_dir) if d.is_dir()]
        except OSError:
            return None
        subs.sort(key=lambda d: d.name)
        items: list[VideoItem] = []
        for d in subs:
            out = os.path.join(d.path, "highlight.mp4")
            if not os.path.exists(out):
                continue
            name = d.name.split("_", 1)[1] if "_" in d.name else d.name
            item = VideoItem(index=len(items), name=name, src_path="", out_dir=d.path,
                             status="done")
            item.result["output"] = {
                "path": out,
                "size_mb": round(os.path.getsize(out) / 1024 / 1024, 1)}
            items.append(item)
        if not items:
            return None
        job = Job(items, {}, "（历史记录）", job_id=os.path.basename(job_dir))
        job.status = "done"
        job.stage = "done"
        job.created_at = os.path.getmtime(job_dir)
        job.finished_at = job.created_at
        job.result = {"summary": job.summary()}
        return job

    # ---- 提交 ----
    def create(self, source: str, params: dict) -> Job:
        """source 可以是视频文件或目录（目录只扫当前层）。"""
        source = os.path.abspath(os.path.expanduser(source))
        if not os.path.exists(source):
            raise FileNotFoundError(source)

        if os.path.isdir(source):
            paths = find_video_files(source)
            if not paths:
                raise ValueError(f"目录中没有视频文件: {source}")
        else:
            if Path(source).suffix.lower() not in VIDEO_EXTS:
                raise ValueError(f"不支持的视频格式: {source}")
            paths = [source]

        job_id = uuid.uuid4().hex[:12]
        job_root = os.path.join(self.workspace, job_id)
        os.makedirs(job_root, exist_ok=True)

        items: list[VideoItem] = []
        used: dict[str, int] = {}
        for i, p in enumerate(paths):
            stem = Path(p).stem
            used[stem] = used.get(stem, 0) + 1
            safe = stem if used[stem] == 1 else f"{stem}_{used[stem]}"
            out_dir = os.path.join(job_root, f"{i:02d}_{safe}")
            items.append(VideoItem(index=i, name=Path(p).name,
                                   src_path=p, out_dir=out_dir))

        job = Job(items, params, source, job_id=job_id)
        job.add_log(f"任务创建: {'目录' if os.path.isdir(source) else '单文件'} "
                    f"-> {len(items)} 个视频")
        for v in items:
            job.add_log(f"  [{v.index + 1}/{len(items)}] {v.name}")
        with self._lock:
            self.jobs[job.id] = job
        self._persist(job)
        self._q.put(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self.jobs.values(), key=lambda j: -j.created_at)
        out = []
        for j in jobs:
            d = j.to_dict()
            d.pop("log_tail", None)
            d["summary"] = j.summary()
            out.append(d)
        return out

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status in ("done", "failed", "cancelled"):
            return False
        job.cancel_requested = True
        job.add_log("收到取消请求（当前视频的推理会立即停止；高光渲染需等当前帧结束）")
        return True

    def queue_position(self, job: Job) -> int:
        with self._lock:
            pending = [j for j in self.jobs.values() if j.status == "queued"]
        pending.sort(key=lambda j: j.created_at)
        try:
            return pending.index(job) + 1
        except ValueError:
            return 0

    # ---- worker ----
    def _loop(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            try:
                self._run(job)
            except Exception as e:
                job.error = f"{type(e).__name__}: {e}"
                job.add_log("❌ 任务异常: " + job.error)
                job.add_log(traceback.format_exc())
                job.set_status("failed", "done")
                job.finished_at = _now()
            finally:
                self._persist(job)
                job._broadcast({"type": "done", "data": job.to_dict()})

    @staticmethod
    def _resolve_output_path(job: Job, item: "VideoItem") -> str:
        """视频输出位置：用户指定了目录就写到那里，否则放任务自己的目录。

        指定目录时用「原视频名_highlight.mp4」，重名自动加序号，不覆盖已有文件。
        """
        target_dir = (job.params.get("output_dir") or "").strip()
        if not target_dir:
            return os.path.join(item.out_dir, "highlight.mp4")

        os.makedirs(target_dir, exist_ok=True)
        stem = Path(item.src_path).stem
        candidate = os.path.join(target_dir, f"{stem}_highlight.mp4")
        k = 2
        while os.path.exists(candidate):
            candidate = os.path.join(target_dir, f"{stem}_highlight_{k}.mp4")
            k += 1
        return candidate

    def _ensure_detector(self, job: Job):
        """按任务选择的精度档位取（或懒加载）对应的 detector。"""
        mid = str(job.params.get("model") or self.default_model)
        if mid not in self.models:
            job.add_log(f"未知模型档位 {mid}，回退到 {self.default_model}")
            mid = self.default_model

        # 该模型位的默认阈值（UI 没给值时兜底；rd960 走 RTMDet 口径）
        md = self.model_defaults.get(mid, {})

        def _p(key):
            v = job.params.get(key)
            return md.get(key) if (v is None or v == "") else v

        def _optf(val):
            if val is None or val == "":
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        cfg = DetectorConfig(
            conf_ball=_optf(_p("conf_ball")) or 0.10,
            conf_player=_optf(_p("conf_player")),
            conf_racket=_optf(_p("conf_racket")),
            conf_table=_optf(_p("conf_table")),
            conf_net=_optf(_p("conf_net")),
            iou=float(job.params.get("iou", 0.45)),
        )
        det = self._detectors.get(mid)
        if det is None:
            job.add_log(f"加载模型[{mid}]: {os.path.basename(self.models[mid])} ...")
            cls = RtmDetDetector if self.model_kinds.get(mid, "yolo") == "rtmdet" else OnnxDetector
            det = cls(self.models[mid], cfg)
            self._detectors[mid] = det
            job.add_log(f"模型就绪[{mid}]: 后端 {det.providers}, "
                        f"输入 {det.imgsz}, dtype {det.input_dtype.__name__}")
        else:
            # 复用已加载的会话，只替换检测参数（阈值/NMS）
            cfg.imgsz = det.imgsz
            if hasattr(det, "set_cfg"):
                det.set_cfg(cfg)
            else:
                det.cfg = cfg
            job.add_log(f"复用已加载模型[{mid}]（不重新冷启动）")
        return det, mid

    def _run(self, job: Job) -> None:
        job.started_at = _now()
        job.set_status("running", "inference")
        self._persist(job)          # 一开始就把"进行中"落盘，崩溃后能看出是被中断的
        detector, model_id = self._ensure_detector(job)
        total = len(job.videos)

        for item in job.videos:
            if job.cancel_requested:
                item.status = "cancelled"
                continue
            item.status = "running"
            item.result.setdefault("job_id", job.id)
            job.video_changed(item.index)
            job.add_log(f"===== [{item.index + 1}/{total}] {item.name} =====")
            job.set_status("running", "inference")
            job.update_progress({"video_index": item.index, "video_total": total,
                                 "video_name": item.name, "percent": 0.0})

            try:
                inf = inference_job.infer_video(
                    item.src_path, item.out_dir, detector.cfg,
                    model=self.models[model_id], compress=False,
                    should_cancel=lambda: job.cancel_requested,
                    log=job.add_log, progress=job.update_progress,
                    detector=detector)
                inf["model"] = model_id
            except Exception as e:
                item.status = "failed"
                item.error = f"推理失败: {type(e).__name__}: {e}"
                job.add_log("❌ " + item.error)
                job.add_log(traceback.format_exc())
                job.video_changed(item.index)
                continue

            if inf.get("cancelled") or job.cancel_requested:
                item.status = "cancelled"
                job.add_log("已取消")
                job.video_changed(item.index)
                continue

            item.result["inference"] = inf
            job.set_status("running", "highlight")
            job.add_log("推理完成，开始高光剪辑")

            highlight_video = inf.get("cfr_video") or inf["video"]

            # 去水印必须在渲染特效之前：否则会把迷你球台 / 雷达 / 连击面板一起抹掉
            if job.params.get("remove_watermark"):
                job.set_status("running", "watermark")
                job.update_progress({"stage": "watermark", "percent": 100.0})
                job.add_log("推理完成，先在源视频上去水印（不经过渲染特效）")
                clean_video = os.path.join(item.out_dir, "video_clean.mp4")
                wm = run_watermark(highlight_video, clean_video, job.params,
                                   log=job.add_log)
                item.result["watermark"] = {
                    "ok": wm.get("ok"), "duration_sec": wm.get("duration_sec"),
                    "error": wm.get("error"),
                }
                job.video_changed(item.index)
                self._persist(job)
                if not wm.get("ok"):
                    item.status = "failed"
                    item.error = "去水印失败: " + (wm.get("error") or "未知错误")
                    job.add_log(f"❌ {item.name} {item.error}")
                    job.video_changed(item.index)
                    self._persist(job)
                    continue
                highlight_video = clean_video

            output = self._resolve_output_path(job, item)
            params = {k: v for k, v in job.params.items()
                      if k not in ("model", "output_dir", "conf_ball", "iou",
                                   "conf_player", "conf_racket",
                                   "conf_table", "conf_net")}
            # 该模型位的默认高光阈值兜底（rd960 = RTMDet 口径 0.43 / 0.61）；
            # UI 显式填了就以 UI 为准
            _md = self.model_defaults.get(model_id, {})
            for _k in ("ball_conf", "table_conf"):
                if _md.get(_k) is not None and job.params.get(_k) in (None, ""):
                    params.setdefault(_k, _md[_k])
            # WebUI 默认输出详细日志；用户显式关掉时 params 里已有 False，不会覆盖
            params.setdefault("debug", True)
            script_kind = "rtmdet" if self.model_kinds.get(model_id) == "rtmdet" else "yolo"
            hl = run_highlight(highlight_video, inf["jsonl"], output, params,
                               log=job.add_log, script_kind=script_kind)
            item.result["highlight"] = hl

            self._compress_jsonl(job, inf["jsonl"])

            if hl["ok"]:
                # 去人声只处理音频，放在成片之后，不影响画面特效
                if job.params.get("remove_narration"):
                    job.set_status("running", "postprocess")
                    job.update_progress({"stage": "postprocess", "percent": 100.0})
                    job.add_log("高光完成，开始去人声")
                    pp = run_narration(output, output, job.params, log=job.add_log)
                    item.result["postprocess"] = {
                        "ok": pp.get("ok"), "steps": ["narration"],
                        "duration_sec": pp.get("duration_sec"),
                        "error": pp.get("error"),
                    }
                    job.video_changed(item.index)
                    self._persist(job)
                    if not pp.get("ok"):
                        item.status = "failed"
                        item.error = "去人声失败: " + (pp.get("error") or "未知错误")
                        job.add_log(f"❌ {item.name} {item.error}（高光成片已保留）")
                        job.video_changed(item.index)
                        self._persist(job)
                        continue
                item.status = "done"
                item.result["output"] = {
                    "path": output,
                    "size_mb": round(os.path.getsize(output) / 1024 / 1024, 1),
                }
                job.add_log(f"✅ {item.name} 完成")
            elif hl.get("no_rally"):
                item.status = "done"
                item.result["no_rally"] = True
                job.add_log(f"ℹ️ {item.name}: 有效回合不足，未生成高光（非故障）")
            else:
                item.status = "failed"
                item.error = hl.get("error") or f"高光脚本返回码 {hl['returncode']}"
                job.add_log(f"❌ {item.name} 高光失败: {item.error}")
            job.video_changed(item.index)
            self._persist(job)      # 每完成一个视频就落盘，程序意外退出也能保住已完成的

        s = job.summary()
        job.result = {"summary": s,
                      "videos": [v.brief() for v in job.videos]}
        if job.cancel_requested:
            job.set_status("cancelled", "done")
        elif s["failed"] and s["done"] == 0:
            job.error = "全部视频失败"
            job.set_status("failed", "done")
        else:
            job.set_status("done", "done")
        job.add_log(f"任务结束: 成功 {s['done']} / 失败 {s['failed']} / 共 {s['total']}")
        job.finished_at = _now()

    @staticmethod
    def _compress_jsonl(job: Job, path: str) -> None:
        if not path or not os.path.exists(path) or path.endswith(".gz"):
            return
        try:
            t0 = time.perf_counter()
            with open(path, "rb") as fi, gzip.open(path + ".gz", "wb", compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
            before = os.path.getsize(path) / 1024 / 1024
            after = os.path.getsize(path + ".gz") / 1024 / 1024
            os.remove(path)
            job.add_log(f"检测日志已压缩: {before:.0f} MB -> {after:.1f} MB "
                        f"({time.perf_counter() - t0:.1f}s)")
        except Exception as e:
            job.add_log(f"⚠️ 日志压缩失败（不影响结果）: {e}")


def _opt_float(params: dict, key: str) -> float | None:
    v = params.get(key)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
