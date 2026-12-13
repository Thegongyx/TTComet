#!/usr/bin/env python3
"""
RTMDet-Ins 推理引擎（WebUI 用，纯 onnxruntime）
=================================================
WebUI 原本只有 YOLO26-seg 一条链路（`onnx_engine.OnnxDetector`）。这里补上
RTMDet-Ins（`models/rd_tiny_fp16_v3.onnx`，960x544）这一支，**直接复用
`src_rtmdet/inference_video_rtmdet.py` 的 ONNX 前向/解码**，保证 WebUI
和命令行（`run_pipeline_rtmdet.py`）逐字段一致：

  - 预处理：长边归一 + 居中补边到 960x544，RGB 0..1（与移动端/导出脚本一致）
  - 输出：[1,300,178]（boxes/score/cls/prior+stride/kernel[169]）+ [1,8,68,120]（proto）
  - NMS/逐类阈值：`_onnx_forward` 里做（导出图里没有 NMS）
  - 掩码：proto + 逐实例 kernel 动态卷积，按 proto 网格对齐裁到原图像素精度

外部接口与 `OnnxDetector` 对齐（`inference_job.infer_video` 直接可用）：
    detector.cfg / imgsz / input_dtype / providers / logic_names
    preprocess(frame) -> (tensor, (sx, sy), pad_x, pad_y)
    infer(tensor)     -> (pack, None)          # pack 由 _onnx_forward 产出
    postprocess(pack, None, frame_shape, scale, pad_x, pad_y) -> (dets, counts, ball, timing)
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import traceback

import numpy as np

from onnx_engine import BALL_LOGIC_NAME, DetectorConfig

_ENV_PATH = "PPH_RTMDET_SCRIPT"

# RTMDet 的逐类检测下限（= EVAL_REPORT 最佳阈值 - 0.07 / 更低；球故意放宽给轨迹关联）
RTMDet_DEFAULT_CONF = {
    "pingpangball": 0.10,
    "otherball": 0.09,
    "player": 0.33,
    "racket": 0.30,
    "table": 0.30,
    "net": 0.30,
}

_MODULE = None


def _candidate_paths() -> list[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    cands = [os.environ.get(_ENV_PATH, "")]
    try:
        from paths import resource
        cands.append(resource("src_rtmdet", "inference_video_rtmdet.py"))
        cands.append(resource("inference_video_rtmdet.py"))
    except Exception:
        pass
    cands.append(os.path.join(root, "src_rtmdet", "inference_video_rtmdet.py"))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.insert(0, os.path.join(meipass, "src_rtmdet", "inference_video_rtmdet.py"))
        cands.insert(0, os.path.join(meipass, "inference_video_rtmdet.py"))
    cands.insert(0, os.path.join(here, "inference_video_rtmdet.py"))
    return [c for c in cands if c and (os.path.exists(c) or os.path.exists(c + ".enc"))]


def find_script() -> str:
    cands = _candidate_paths()
    if not cands:
        raise FileNotFoundError(
            "找不到 inference_video_rtmdet.py，请用环境变量 "
            f"{_ENV_PATH} 指定路径（WebUI 打包时需一起带上该脚本）")
    return cands[0]


def _load_module():
    """加载推理脚本（明文 .py 或加密 .py.enc，按路径缓存）。"""
    import asset_io
    return asset_io.load_module(find_script())


class RtmDetDetector:
    """RTMDet-Ins ONNX 的 WebUI 适配层（接口对齐 OnnxDetector）。"""

    def __init__(self, model_path: str, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()
        self.model_path = model_path
        self.logic_names: dict[int, str] = {}
        self.load_ms = 0.0

        mod = _load_module()
        self._M = mod

        import types
        ns = types.SimpleNamespace(**self._conf_of(self.cfg))
        ns.no_polygon = not self.cfg.want_polygon
        ns.poly_approx = 0.002
        ns.pad_mode = "content"
        try:
            from asset_io import session_arg
            ns.onnx_model = session_arg(model_path)   # 加密资产 → bytes（不落盘）
        except Exception:
            ns.onnx_model = model_path
        ns.ort_provider = "auto"
        ns.iou = float(self.cfg.iou)
        ns.max_det = int(self.cfg.max_det or 100)
        ns.score_thr = None
        names = ["乒乓球", "其他比赛球", "球员", "球拍", "球桌", "球网"]

        t0 = time.perf_counter()
        ctx = mod.build_context(None, names, 960, False, "cpu", ns)
        ctx.update(mod._load_onnx(None, ns, "cpu"))
        self.load_ms = (time.perf_counter() - t0) * 1000

        self.ctx = ctx
        self.sess = ctx["onnx_sess"]
        self.providers = list(self.sess.get_providers())
        self.input_name = ctx["onnx_input"]
        self.input_dtype = np.float32
        self.imgsz = int(ctx["imgsz"])
        self.cfg.imgsz = self.imgsz
        self._canvas_w = int(ctx["onnx_w"])
        self._canvas_h = int(ctx["onnx_h"])

        # 类 ID -> 逻辑名（jsonl 的 class 字段用这个，与 YOLO 链路一致）
        self.logic_names = {int(k): v for k, v in ctx["CLASS_NAMES"].items()}
        self.set_cfg(self.cfg)

    @staticmethod
    def _conf_of(cfg: DetectorConfig) -> dict:
        """DetectorConfig -> build_context 需要的逐类阈值（空值走 RTMDet 口径）。"""
        conf = dict(RTMDet_DEFAULT_CONF)
        for attr, logic in (("conf_ball", "pingpangball"), ("conf_player", "player"),
                            ("conf_racket", "racket"), ("conf_table", "table"),
                            ("conf_net", "net")):
            val = getattr(cfg, attr, None)
            if val is not None and val != "":
                try:
                    conf[logic] = float(val)
                except (TypeError, ValueError):
                    pass
        return {
            "conf_ball": conf["pingpangball"], "conf": conf["otherball"],
            "conf_player": conf["player"], "conf_racket": conf["racket"],
            "conf_table": conf["table"], "conf_net": conf["net"],
        }

    def set_cfg(self, cfg: DetectorConfig) -> None:
        """会话复用时热更新阈值/NMS/上限（不用重载 onnx）。"""
        self.cfg = cfg
        conf = self._conf_of(cfg)
        by_logic = {"pingpangball": conf["conf_ball"], "otherball": conf["conf"],
                    "player": conf["conf_player"], "racket": conf["conf_racket"],
                    "table": conf["conf_table"], "net": conf["conf_net"]}
        self.ctx["CONF_THRESHOLDS"] = {cid: by_logic.get(name, 0.30)
                                       for cid, name in self.logic_names.items()}
        self.ctx["onnx_nms_iou"] = float(cfg.iou)
        self.ctx["max_per_img"] = int(cfg.max_det or 100)
        self.ctx["want_polygons"] = bool(cfg.want_polygon)
        self.conf_table = dict(self.ctx["CONF_THRESHOLDS"])

    # ---------------- 与 OnnxDetector 对齐的三个阶段 ----------------
    def preprocess(self, frame: np.ndarray):
        """letterbox 到 960x544（居中，RGB 0..1）→ (tensor, (sx, sy), 0, 0)。"""
        payload = self._M._onnx_prep(self.ctx, [frame])[0]
        arr, sf, off, _fs = payload
        return arr, (float(sf[0]), float(sf[1])), float(off[0]), float(off[1])

    def infer(self, tensor: np.ndarray):
        """前向 + NMS + 逐类阈值（都在 _onnx_forward 里）；返回 (pack, None)。"""
        # sf 传 (1,1)：坐标保持画布像素，原图换算留给 postprocess（scale 走管道传过来）
        pack = self._M._onnx_forward(
            self.ctx, [(tensor, (1.0, 1.0), (0, 0), (0, 0))])[0]
        return pack, None

    def postprocess(self, pack: dict, proto, frame_shape, scale, pad_x, pad_y):
        """pack → (detections, counts, best_ball, timing)，坐标换回原图。"""
        t0 = time.perf_counter()
        frame_h, frame_w = frame_shape[:2]
        # 兼容 scale 可能是标量（YOLO 链路）或 (sx, sy) 元组
        if isinstance(scale, (tuple, list)):
            sx, sy = float(scale[0]), float(scale[1])
        else:
            sx = sy = float(scale)
        ox, oy = float(pad_x or 0.0), float(pad_y or 0.0)

        n = int(pack.get("n") or 0)
        boxes = pack.get("bboxes")
        scores = pack.get("scores")
        labels = pack.get("labels")
        pending = pack.get("rtm_pending") or {}
        rtm_proto = pack.get("rtm_proto")
        rtm_geom = pack.get("rtm_geom")

        detections: list[dict] = []
        counts: dict[str, int] = {}
        best_ball = None
        for i in range(n):
            cls_id = int(labels[i])
            logic = self.logic_names.get(cls_id)
            if logic is None:
                continue
            x1 = float(np.clip((boxes[i][0] - ox) / sx, 0, frame_w - 1))
            y1 = float(np.clip((boxes[i][1] - oy) / sy, 0, frame_h - 1))
            x2 = float(np.clip((boxes[i][2] - ox) / sx, 0, frame_w - 1))
            y2 = float(np.clip((boxes[i][3] - oy) / sy, 0, frame_h - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            polygon = None
            ent = pending.get(i)
            if ent is not None and rtm_proto is not None and rtm_geom is not None:
                gw, gh, _gsx, _gsy = rtm_geom
                try:
                    polygon = self._M._mask_polygon(
                        rtm_proto, ent[0], ent[1], gw, gh, (sx, sy), 0.002)
                except Exception:
                    polygon = None

            conf = round(float(scores[i]), 3)
            detections.append({
                "class": logic,
                "confidence": conf,
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "polygon": polygon,
            })
            counts[logic] = counts.get(logic, 0) + 1
            if logic == BALL_LOGIC_NAME and (best_ball is None
                                             or conf > best_ball["confidence"]):
                best_ball = {"confidence": conf,
                             "pos": ((x1 + x2) * 0.5, (y1 + y2) * 0.5)}

        timing = {"nms_ms": 0.0, "poly_ms": (time.perf_counter() - t0) * 1000}
        return detections, counts, best_ball, timing

    # ---------------- 便捷入口（CLI/自测用） ----------------
    def detect(self, frame: np.ndarray, frame_idx: int = 0, fps: float = 30.0):
        t0 = time.perf_counter()
        tensor, scale, px, py = self.preprocess(frame)
        t1 = time.perf_counter()
        out0, proto = self.infer(tensor)
        t2 = time.perf_counter()
        dets, counts, best, tms = self.postprocess(
            out0, proto, frame.shape[:2], scale, px, py)
        t3 = time.perf_counter()
        rec = {
            "frame": frame_idx,
            "timestamp": round(frame_idx / fps, 2) if fps else 0.0,
            "counts": {name: counts.get(name, 0) for name in self.logic_names.values()},
            "ball_pos": ([round(best["pos"][0], 1), round(best["pos"][1], 1)]
                         if best else None),
            "detections": dets,
        }
        return rec, {"pre_ms": (t1 - t0) * 1000, "infer_ms": (t2 - t1) * 1000,
                     "post_ms": (t3 - t2) * 1000, **tms}


def load_error_hint() -> str:
    """给 jobs 层在加载失败时用的诊断信息。"""
    try:
        return find_script()
    except Exception:
        return traceback.format_exc(limit=2)
