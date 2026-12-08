#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTMDet-Ins 乒乓球逐帧推理脚本（tiny / s）
============================================================
用 RTMDet-Ins 微调权重（runs_rtmdet/*/weights/*.pth）替代 YOLO26 / RF-DETR 做逐帧推理。

输出与 src/inference_video.py 完全一致（同 schema 的 raw_detections.jsonl），
因此可直接被 src/pingpong_highlight.py 消费，无需改动高光脚本：
    <output>/raw_detections.jsonl   每行:
        {
          "frame": int,
          "timestamp": float,
          "counts": {"乒乓球": n, ...},
          "ball_pos": [x, y] | null,
          "detections": [
             {"class": "球桌", "confidence": 0.93,
              "bbox": [x1, y1, x2, y2],
              "polygon": [[x, y], ...] | null}
          ]
        }
    <output>/pingpong_detection.mp4  可视化检测视频（--no-detection-video 可跳过）

模型结构来源（按优先级）:
  1. --config 指定的训练配置 py（train_rtmdet_ins.py 训练时会自动 dump 到
     runs_rtmdet/<name>/rtmdet_ins_<size>_pingpong_cfg.py）
  2. 自动在 checkpoint 所在目录 / 上一级目录搜索 *_pingpong_cfg.py
  3. 都没有时按 _MODEL_PRESETS（--size tiny|s + --p2/--decoupled-mask/--mask-classes）
     重建，并打印醒目提示（结构与训练时不一致会表现为精度下降，务必核对）

关键实现细节（与训练/验证口径严格对齐，改之前先看这里）:
  * 预处理 = 验证流水线: Resize(scale=(S,S), keep_ratio=True) + Pad(114)，
    S 默认取训练配置里的 imgsz（这两个 checkpoint 都是 960）。
    训练/验证是 **960×960 的正方形画布**：1080p 视频 → 内容 960×540 + 底部 420 行灰边。
    本脚本默认 `--pad-mode content`：只补到内容的下一档 32 倍数（960×544），
    内容像素与 square 完全一致、仅少了灰边，算力省 ~43%（实测约 1.2x），
    val 上代价是球 AP50 0.858→0.828、其它类几乎不变
    （详见 runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_e300/EVAL_REPORT.md §12/§15）。
    要「与训练完全一致」的最保守口径用 `--pad-mode square`；
  * 归一化沿用模型自带的 DetDataPreprocessor（mean/std / bgr_to_rgb=False），
    所以送进去的必须是 **BGR** 的 CHW uint8 张量；
  * 后处理走 WeightedRTMDetInsSepBNHead._bbox_mask_post_process(rescale=True)，
    mask 直接还原到原始分辨率；且 mask 只在 mask_class_ids（球桌 4 / 球网 5）
    上解码，其余类别 mask 全 0（不要拿去提 polygon）；
  * 类别阈值在 head 的 score_thr（默认 0.05）之上再做逐类别过滤，
    与 inference_video.py 的 --conf / --conf-ball / ... 语义一致。

用法示例（conda 环境 rtmdet）:
  # 单个视频（自动找 run 目录里的 cfg）
  conda run -n rtmdet python src_rtmdet/inference_video_rtmdet.py `
      --model runs_rtmdet/rtmdet_ins_s_p2box_p3mask_e300/weights/best_class_0_map50.pth `
      --video Videos/match.mp4 `
      --output inference_output/rtmdet_s_match

  # tiny 模型 + 快测
  conda run -n rtmdet python src_rtmdet/inference_video_rtmdet.py `
      --model runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_e300/weights/best_class_0_map50.pth `
      --video Videos/match.mp4 --max-frames 100

  # 批处理: 文本文件每行一个视频绝对路径
  conda run -n rtmdet python src_rtmdet/inference_video_rtmdet.py `
      --model <ckpt.pth> --video-list-file tmp/video_list.txt --output inference_output
"""

# ---------------------------------------------------------------------------
# MIOpen / HIP 环境变量（必须在 import torch 之前）
# ---------------------------------------------------------------------------
import os
import sys
import time
import platform

_IS_WINDOWS = (platform.system() == "Windows")

if _IS_WINDOWS:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    _DEF_MIOPEN_CACHE = os.path.join(
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "miopen"
    )
else:
    _DEF_MIOPEN_CACHE = os.path.expanduser("~/.cache/miopen")
os.makedirs(_DEF_MIOPEN_CACHE, exist_ok=True)
os.environ.setdefault("MIOPEN_USER_DB_PATH",     _DEF_MIOPEN_CACHE)
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", _DEF_MIOPEN_CACHE)
os.environ.setdefault("MIOPEN_FIND_MODE",        "FAST")
os.environ.setdefault("MIOPEN_FIND_ENFORCE",     "NONE")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF",  "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse          # noqa: E402
import copy              # noqa: E402
import json              # noqa: E402
import shutil            # noqa: E402
import statistics        # noqa: E402
import subprocess        # noqa: E402
from contextlib import nullcontext  # noqa: E402
from datetime import datetime       # noqa: E402
from pathlib import Path            # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# 在 import mmdet / mmengine 前应用 mmcv-lite 兼容补丁（batched_nms → torchvision.ops）
from mmcv_compat import apply_mmcv_compat  # noqa: E402

apply_mmcv_compat(verbose=False)

import cv2                    # noqa: E402
import numpy as np            # noqa: E402
import torch                  # noqa: E402
from mmengine.config import Config                 # noqa: E402
from mmengine.registry import init_default_scope    # noqa: E402
from mmdet.registry import MODELS                   # noqa: E402
from mmdet.structures import DetDataSample          # noqa: E402

import custom_hooks  # noqa: E402,F401  # 注册 WeightedRTMDetInsSepBNHead / SmallObjDynamicSoftLabelAssigner

try:
    cv2.setNumThreads(2)
except Exception:
    pass

_SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if _IS_WINDOWS else 0

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv",
                     ".wmv", ".m4v", ".mpg", ".mpeg", ".ts", ".3gp"}


def find_video_files(directory):
    """扫描目录下的视频文件（不递归，按文件名排序）。"""
    vids = []
    try:
        for entry in sorted(os.scandir(str(directory)), key=lambda e: e.name.lower()):
            if entry.is_file(follow_symlinks=False) and \
                    Path(entry.name).suffix.lower() in _VIDEO_EXTENSIONS:
                vids.append(entry.path)
    except OSError as e:
        print(f"❌ 无法读取目录: {directory}: {e}")
    return vids


# ==================== 类别配置（与 inference_video.py 保持一致） ====================
CLASS_CONFIG_TEMPLATE = {
    "pingpangball": {
        "color": (0, 255, 0), "conf": 0.25,
        "aliases": ["pingpangball", "pingpongball", "ppball", "乒乓球"]
    },
    "otherball": {
        "color": (0, 140, 255), "conf": 0.40,
        "aliases": ["otherball", "其他比赛球"]
    },
    "player": {
        "color": (0, 140, 255), "conf": 0.40,
        "aliases": ["player", "players", "球员"]
    },
    "racket": {
        "color": (0, 255, 255), "conf": 0.30,
        "aliases": ["racket", "pingpang paddel", "paddel", "paddle", "bat", "球拍"]
    },
    "table": {
        "color": (255, 0, 255), "conf": 0.30,
        "aliases": ["table", "pingpang table", "pingpong table", "球桌"]
    },
    "net": {
        "color": (255, 255, 255), "conf": 0.30,
        "aliases": ["net", "pingpang net", "pingpong net", "球网"]
    },
}
BALL_LOGIC_NAME = "pingpangball"
POLYGON_NEEDED_LOGIC_NAMES = {"table", "net"}

# 项目默认 6 类顺序（YOLO data.yaml 中 classes 的顺序；类别名编码损坏时按此下标回退）
_DEFAULT_CLASS_NAMES = ("乒乓球", "其他比赛球", "球员", "球拍", "球桌", "球网")

_ALIAS_LOOKUP = {}
for _logic, _cfg in CLASS_CONFIG_TEMPLATE.items():
    for _a in _cfg["aliases"]:
        _ALIAS_LOOKUP[_a.lower()] = _logic

# 与 train_rtmdet_ins.py 完全一致的模型规格（仅在找不到训练配置时用于重建结构）
_MODEL_PRESETS = {
    "tiny": dict(
        deepen_factor=0.167,
        widen_factor=0.375,
        neck_in_channels_3=[96, 192, 384],
        neck_in_channels_4=[48, 96, 192, 384],
        feat_channels=96,
    ),
    "s": dict(
        deepen_factor=0.33,
        widen_factor=0.5,
        neck_in_channels_3=[128, 256, 512],
        neck_in_channels_4=[64, 128, 256, 512],
        feat_channels=128,
    ),
}


# ==================== CLI ====================
def _default_model():
    """默认模型: 优先 runs_rtmdet 下的 s 版球 box mAP50 最优权重。"""
    for name in ("rtmdet_ins_s_p2box_p3mask_e300",
                 "rtmdet_ins_tiny_p2box_p3mask_e300"):
        p = _PROJECT_ROOT / "runs_rtmdet" / name / "weights" / "best_class_0_map50.pth"
        if p.is_file():
            return str(p)
    return str(_PROJECT_ROOT / "runs_rtmdet" / "rtmdet_ins_s_p2box_p3mask_e300"
               / "weights" / "best_class_0_map50.pth")


def _default_output():
    return os.path.join(".", "inference_output")


def parse_args():
    p = argparse.ArgumentParser(
        description="RTMDet-Ins 乒乓球逐帧推理（tiny / s）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # --- 输入输出 ---
    p.add_argument("--video", "-v", type=str, default=None, help="输入视频路径")
    p.add_argument("--video-list-file", type=str, default=None,
                   help="批处理: UTF-8 文本, 每行一个视频绝对路径")
    p.add_argument("--model", "-m", type=str, default=_default_model(),
                   help="RTMDet-Ins 微调 checkpoint(.pth); "
                        "默认=runs_rtmdet 下 s 版 best_class_0_map50.pth")
    p.add_argument("--config", type=str, default=None,
                   help="训练配置 py（默认自动在 checkpoint 同目录/上一级找 *_pingpong_cfg.py）")
    p.add_argument("--output", "-o", type=str, default=_default_output(),
                   help="输出目录（默认 ./inference_output）")

    # --- 模型结构（仅在找不到训练配置时生效） ---
    p.add_argument("--size", type=str, default=None, choices=["tiny", "s"],
                   help="模型规格（默认从 checkpoint 路径自动识别 tiny/s）")
    p.add_argument("--p2", action=argparse.BooleanOptionalAction, default=True,
                   help="[重建结构用] 是否 P2 四层检测头 [4,8,16,32]（默认开启）")
    p.add_argument("--decoupled-mask", action=argparse.BooleanOptionalAction, default=True,
                   help="[重建结构用] Box 走 P2~P5 / Mask 走 P3~P5（默认开启）")
    p.add_argument("--mask-classes", type=str, default="",
                   help="[重建结构用] 只对这些类解码 mask（逗号分隔类名或 ID），"
                        "留空=按类别名自动匹配 球桌,球网")
    p.add_argument("--classes", type=str, default="",
                   help="类别名覆盖（逗号分隔，按类别 ID 顺序；一般不需要）")

    # --- 设备与推理 ---
    p.add_argument("--device", type=str, default="0", help="0 / cuda:0 / cpu")
    p.add_argument("--batch-size", type=int, default=8, help="推理批大小（默认 8）")
    p.add_argument("--imgsz", type=int, default=None,
                   help="推理长边分辨率（默认沿用训练配置的 imgsz，通常 960；须为 32 的倍数）")
    p.add_argument("--pad-mode", type=str, default="content", choices=["square", "content"],
                   help="输入画布模式（默认 content）: "
                        "content=只补到内容的下一档 32 倍数（如 960×544），算力省约 43%%，"
                        "val 实测球 AP50 −0.03（推理速度约快 1.2x）; "
                        "square=补成 imgsz×imgsz，与训练/验证口径 100%% 一致（最保险）")
    p.add_argument("--half", action="store_true",
                   help="FP16 autocast 推理（失败会自动回退 FP32）")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                   help="加载后先跑一帧预热（触发 MIOpen 编译，默认开启）")
    p.add_argument("--empty-cache-every", type=int, default=0,
                   help="每 N 批清一次 GPU 缓存（0=关闭）")
    p.add_argument("--max-frames", type=int, default=0,
                   help="仅处理前 N 帧（0=全部；快速测试用）")

    # --- 阈值（head 级 + 逐类别过滤） ---
    p.add_argument("--score-thr", type=float, default=None,
                   help="检测头 score_thr（默认沿用训练配置 0.05；越低召回越高）")
    p.add_argument("--iou", type=float, default=None,
                   help="NMS IoU 阈值（默认沿用训练配置 0.6）")
    p.add_argument("--max-det", type=int, default=None,
                   help="每帧最大检测数 max_per_img（默认沿用训练配置 100）")
    p.add_argument("--conf", type=float, default=0.30,
                   help="全局基础置信度阈值（未单独指定类别阈值时使用），默认 0.30")
    p.add_argument("--conf-ball", type=float, default=0.10,
                   help="乒乓球置信度阈值，默认 0.10")
    p.add_argument("--conf-player", type=float, default=None)
    p.add_argument("--conf-racket", type=float, default=None)
    p.add_argument("--conf-table", type=float, default=None)
    p.add_argument("--conf-net", type=float, default=None)

    # --- 输出内容 ---
    p.add_argument("--no-polygon", action="store_true", help="不输出 polygon")
    p.add_argument("--poly-approx", type=float, default=0.002,
                   help="mask→polygon 的 approxPolyDP epsilon 比例（越小点越多）")
    p.add_argument("--out-width", type=int, default=640, help="可视化视频宽度")
    p.add_argument("--no-detection-video", action="store_true",
                   help="不生成 pingpong_detection.mp4（raw_detections.jsonl 仍完整输出）")
    p.add_argument("--writer-backend", type=str, default="ffmpeg",
                   choices=["ffmpeg", "opencv"])
    p.add_argument("--encoder", type=str, default="auto",
                   choices=["auto", "libx264", "h264_amf", "hevc_amf", "av1_amf"])
    p.add_argument("--amf-quality", type=str, default="quality",
                   choices=["speed", "balanced", "quality"])
    p.add_argument("--amf-qp", type=int, default=20)
    p.add_argument("--log-flush-interval", type=float, default=0.5,
                   help="JSONL 落盘刷新间隔（秒），默认 0.5")

    # --- VFR→CFR ---
    p.add_argument("--remove-cfr", action="store_true", help="推理后删除 CFR 中间视频")
    p.add_argument("--cfr-highlights", type=float, default=10.0)
    p.add_argument("--cfr-contrast", type=float, default=10.0)
    p.add_argument("--cfr-saturation", type=float, default=6.0)
    return p.parse_args()


# ==================== 类别名解析 ====================
def _repair_mojibake(s):
    """修复「UTF-8 字节被按 GBK 解码」导致的类名乱码（如 '涔掍箵鐞�'）。"""
    try:
        fixed = str(s).encode("gbk", errors="ignore").decode("utf-8", errors="ignore")
        return fixed.strip() or str(s)
    except Exception:
        return str(s)


def _match_logic(name):
    """把原始类名映射到逻辑名（pingpangball / table / ...），失败返回 None。"""
    if not name:
        return None
    low = str(name).strip().lower()
    if low in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[low]
    return _ALIAS_LOOKUP.get(_repair_mojibake(name).strip().lower())


def finalize_class_names(raw_names, nc):
    """归一化类别名列表（长度对齐 nc + 乱码修复 + 整体无法识别时按默认 6 类下标回退）。"""
    names = []
    fixes = []
    for i in range(int(nc)):
        raw = str(raw_names[i]) if raw_names and i < len(raw_names) else f"class_{i}"
        if _match_logic(raw) is None:
            rep = _repair_mojibake(raw)
            if _match_logic(rep) is not None:
                fixes.append((i, raw, rep))
                raw = rep
        names.append(raw)

    matched = [n for n in names if _match_logic(n) is not None]
    if int(nc) == len(_DEFAULT_CLASS_NAMES) and not matched:
        # 一个都认不出来 → 大概率是类名整体编码损坏, 按项目默认 6 类顺序回退
        print("⚠️ 全部类别名都无法识别（疑似编码损坏）, 回退到项目默认 6 类: "
              f"{', '.join(_DEFAULT_CLASS_NAMES)}")
        return list(_DEFAULT_CLASS_NAMES)
    for i, old, new in fixes:
        print(f"⚠️ 类别 {i} 名称无法识别, 已修正: {old!r} → {new!r}")
    unknown = [f"{i}:{n}" for i, n in enumerate(names) if _match_logic(n) is None]
    if unknown:
        print(f"⚠️ 以下类别名不在已知别名表内（将按原名输出, 不参与球/球桌等逻辑）: {unknown}")
    return names


# ==================== 硬件加速探测（AMF） ====================
def _detect_amf_encoder(prefer="auto"):
    if prefer == "libx264":
        return None
    if not shutil.which("ffmpeg"):
        return None
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                           capture_output=True, text=True, timeout=8,
                           creationflags=_SUBPROC_FLAGS)
        out = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return None
    has_h264 = "h264_amf" in out
    has_hevc = "hevc_amf" in out
    has_av1 = "av1_amf" in out
    if prefer == "h264_amf" and has_h264:
        enc = "h264_amf"
    elif prefer == "hevc_amf" and has_hevc:
        enc = "hevc_amf"
    elif prefer == "av1_amf" and has_av1:
        enc = "av1_amf"
    elif has_h264:
        enc = "h264_amf"
    elif has_hevc:
        enc = "hevc_amf"
    elif has_av1:
        enc = "av1_amf"
    else:
        return None
    try:
        probe = subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2:r=25",
            "-c:v", enc, "-f", "null", "-"
        ], capture_output=True, text=True, timeout=15, creationflags=_SUBPROC_FLAGS)
        if probe.returncode != 0:
            return None
    except Exception:
        return None
    return enc


def build_conf_thresholds(args, class_config):
    conf_map = {
        "pingpangball": args.conf_ball, "player": args.conf_player,
        "racket": args.conf_racket, "table": args.conf_table, "net": args.conf_net,
    }
    thresholds = {}
    for cls_id, cfg in class_config.items():
        logic_name = cfg["name"]
        thresholds[cls_id] = (conf_map[logic_name]
                              if conf_map.get(logic_name) is not None
                              else cfg["conf"])
    return thresholds


# ==================== VFR -> CFR（与 inference_video.py / inference_video_detr.py 同步） ====================
_VFR_GAP_BIG_RATIO = 1.6
_VFR_GAP_SMALL_RATIO = 0.6
_VFR_MIN_GAPS = 8


def is_variable_frame_rate(video_path):
    """判定视频是否为可变帧率 (VFR)：新老两套判定都为 CFR 才判 CFR。"""
    gap_vfr = _has_irregular_frame_gaps(video_path)
    fps_vfr = _fps_metadata_vfr(video_path)
    if gap_vfr is None:
        return fps_vfr
    return gap_vfr or fps_vfr


def _fps_metadata_vfr(video_path):
    if not shutil.which("ffprobe"):
        return False
    try:
        cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=r_frame_rate,avg_frame_rate",
               "-of", "default=noprint_wrappers=1", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True,
                                check=True, timeout=30,
                                creationflags=_SUBPROC_FLAGS)
        r_fps, avg_fps = None, None
        for line in result.stdout.strip().splitlines():
            if line.startswith("r_frame_rate="):
                r_fps = line.split("=", 1)[1].strip()
            elif line.startswith("avg_frame_rate="):
                avg_fps = line.split("=", 1)[1].strip()

        def _to_f(x):
            try:
                if "/" in x:
                    a, b = x.split("/", 1)
                    return float(a) / float(b) if float(b) != 0 else 0.0
                return float(x)
            except Exception:
                return 0.0

        r, a = _to_f(r_fps or "0"), _to_f(avg_fps or "0")
        if r > 0 and a > 0 and abs(r - a) / max(r, a) > 0.00001:
            return True
    except Exception:
        pass
    return False


def _has_irregular_frame_gaps(video_path):
    """全片 packet pts 排序后统计帧间隔, 判定是否为 VFR（pts 不可用返回 None）。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "packet=pts_time", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=120,
            creationflags=_SUBPROC_FLAGS)
        pts = []
        for tok in result.stdout.split():
            try:
                pts.append(float(tok))
            except ValueError:
                continue
        pts.sort()
    except Exception:
        return None
    if len(pts) < _VFR_MIN_GAPS + 1:
        return None
    gaps = [b - a for a, b in zip(pts, pts[1:]) if b > a]
    if len(gaps) < _VFR_MIN_GAPS:
        return None
    med = statistics.median(gaps)
    if med <= 0:
        return None
    if any(g >= med * _VFR_GAP_BIG_RATIO or g <= med * _VFR_GAP_SMALL_RATIO
           for g in gaps):
        return True
    chunk = max(1, len(gaps) // 8)
    meds = [statistics.median(gaps[i:i + chunk])
            for i in range(0, len(gaps) - chunk + 1, chunk)]
    if len(meds) >= 2 and min(meds) > 0 and max(meds) / min(meds) > 1.002:
        return True
    return False


def _probe_has_audio(video_path):
    if not shutil.which("ffprobe"):
        return False
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=15,
            creationflags=_SUBPROC_FLAGS)
        return "audio" in (r.stdout or "")
    except Exception:
        return False


def convert_vfr_to_cfr(video_path, output_path, target_fps=None,
                       highlights_pct=10.0, contrast_pct=10.0, saturation_pct=6.0):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found.")
    if target_fps is None:
        cap = cv2.VideoCapture(video_path)
        target_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if target_fps <= 0:
            target_fps = 30.0
    target_fps = round(target_fps, 3)
    has_audio = _probe_has_audio(video_path)
    print(f"  Converting VFR to CFR @ {target_fps} fps (audio: {'yes' if has_audio else 'no'}) ...")

    vf_filters = [f"fps={target_fps}"]
    eq_opts = []
    if contrast_pct != 0.0:
        eq_opts.append(f"contrast={1.0 + contrast_pct / 100.0:.4f}")
    if saturation_pct != 0.0:
        eq_opts.append(f"saturation={1.0 + saturation_pct / 100.0:.4f}")
    if eq_opts:
        vf_filters.append("eq=" + ":".join(eq_opts))
    if highlights_pct != 0.0:
        h_max = max(0.0, 1.0 - highlights_pct / 100.0)
        vf_filters.append(f"curves=master='0/0 0.5/0.5 1/{h_max:.4f}'")
    vf_chain = ",".join(vf_filters)

    if highlights_pct or contrast_pct or saturation_pct:
        print(f"  🎨 画面调整: 高光-{highlights_pct}%  对比度+{contrast_pct}%  饱和度+{saturation_pct}%")
        print(f"     -vf chain: {vf_chain}")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-fflags", "+genpts", "-i", video_path,
        "-vf", vf_chain, "-vsync", "cfr", "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
    ]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-async", "1"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", output_path]
    subprocess.run(cmd, check=True, timeout=3600, creationflags=_SUBPROC_FLAGS)
    return output_path


# ==================== ffmpeg 管道写入器 ====================
class FFmpegWriter:
    def __init__(self, out_path, width, height, fps, prefer="auto",
                 amf_quality="quality", amf_qp=24):
        self.encoder = None
        enc = _detect_amf_encoder(prefer=prefer)
        input_args = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-",
        ]
        if enc:
            self.encoder = enc
            qp = int(amf_qp)
            if enc == "av1_amf":
                enc_args = ["-c:v", enc, "-usage", "transcoding", "-quality", amf_quality,
                            "-rc", "cqp", "-qp_i", str(qp), "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", "-video_track_timescale", "90000", out_path]
            else:
                enc_args = ["-c:v", enc, "-usage", "transcoding", "-quality", amf_quality,
                            "-rc", "cqp", "-qp_i", str(qp), "-qp_p", str(min(51, qp + 2)),
                            "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            "-video_track_timescale", "90000", out_path]
            cmd = input_args + enc_args
        else:
            cmd = input_args + [
                "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "0",
                "-movflags", "+faststart", "-video_track_timescale", "90000", out_path,
            ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=_SUBPROC_FLAGS)

    def write(self, frame):
        try:
            self.proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, IOError):
            pass

    def release(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=60)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


# ==================== 绘图 ====================
def draw_detections(frame, detections_list, colors):
    for det in detections_list:
        b = det["bbox"]
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        cls_id = det.get("class_id", 0)
        color = colors.get(cls_id, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{det['class']} {det['confidence']:.2f}",
                    (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame


def draw_mask_overlay_inplace(frame, bool_mask, color, alpha=0.4):
    if bool_mask is None or not bool_mask.any():
        return frame
    ys, xs = np.where(bool_mask)
    if ys.size == 0:
        return frame
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_frame = frame[y0:y1, x0:x1]
    sub_mask = bool_mask[y0:y1, x0:x1]
    if sub_frame.size == 0 or not sub_mask.any():
        return frame
    color_img = np.empty_like(sub_frame)
    color_img[:] = color
    blended = cv2.addWeighted(sub_frame, 1.0 - alpha, color_img, alpha, 0.0)
    sub_frame[sub_mask] = blended[sub_mask]
    return frame


# ==================== mask -> polygon ====================
def mask_to_polygon(mask_bool, approx_eps_ratio=0.002):
    """由 bool mask 提取最大外轮廓多边形。返回 [[x,y], ...] 或 None。"""
    if mask_bool is None or not mask_bool.any():
        return None
    m = (mask_bool.astype(np.uint8)) * 255
    try:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return None
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4.0:
        return None
    peri = cv2.arcLength(c, True)
    ap = cv2.approxPolyDP(c, max(0.0, approx_eps_ratio) * peri, True)
    pts = ap.reshape(-1, 2) if ap is not None and len(ap) >= 4 else c.reshape(-1, 2)
    if len(pts) > 64:
        step = int(np.ceil(len(pts) / 64))
        pts = pts[::step]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


# ==================== 模型配置 / 加载 ====================
def _find_saved_config(model_path):
    """在 checkpoint 所在目录与其上一级搜索训练时 dump 的 *_pingpong_cfg.py。"""
    try:
        p = Path(model_path).expanduser().resolve()
    except Exception:
        return None
    for d in (p.parent, p.parent.parent):
        if not d.is_dir():
            continue
        hits = sorted(d.glob("*_pingpong_cfg.py"))
        if hits:
            return hits[-1]
    return None


def _infer_size_from_path(model_path):
    blob = (Path(model_path).name + " " + Path(model_path).resolve().parent.name).lower()
    if "tiny" in blob:
        return "tiny"
    for token in blob.replace("-", "_").replace(".", "_").split("_"):
        if token == "s":
            return "s"
    return None


def _classes_from_cfg(cfg):
    """从训练配置里取类别名（优先 test_dataloader.dataset.metainfo.classes）。"""
    for path in (("test_dataloader", "dataset", "metainfo", "classes"),
                 ("val_dataloader", "dataset", "metainfo", "classes")):
        try:
            node = cfg
            for key in path:
                node = node[key]
            if node:
                return [str(x) for x in node]
        except Exception:
            continue
    try:
        for hook in cfg.get("custom_hooks", []):
            if hook.get("type") == "PingPongBestCheckpointHook" and hook.get("class_names"):
                return [str(x) for x in hook["class_names"]]
    except Exception:
        pass
    return None


def _imgsz_from_cfg(cfg):
    """从验证流水线的 Resize 里取训练分辨率。"""
    try:
        pipe = cfg["test_dataloader"]["dataset"]["pipeline"]
        for t in pipe:
            if t.get("type") == "Resize" and t.get("scale"):
                return int(t["scale"][0])
    except Exception:
        pass
    return None


def _resolve_mask_class_ids(mask_classes_arg, class_names):
    """把 '--mask-classes' 解析为类别 ID 列表；留空时按逻辑名自动匹配 球桌/球网。"""
    raw = (mask_classes_arg or "").strip()
    if raw:
        ids = []
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdigit():
                cid = int(tok)
                if 0 <= cid < len(class_names):
                    ids.append(cid)
            elif tok in class_names:
                ids.append(class_names.index(tok))
            else:
                for i, n in enumerate(class_names):
                    if _match_logic(n) == tok or _match_logic(tok) == _match_logic(n):
                        ids.append(i)
                        break
        return list(dict.fromkeys(ids)) or None
    ids = [i for i, n in enumerate(class_names)
           if _match_logic(n) in POLYGON_NEEDED_LOGIC_NAMES]
    return ids or None


def _build_model_cfg_from_presets(args, class_names, imgsz):
    """找不到训练配置时，按 _MODEL_PRESETS 重建与 train_rtmdet_ins.py 一致的结构。"""
    size = args.size or "s"
    preset = _MODEL_PRESETS[size]
    nc = len(class_names)
    p2 = bool(args.p2)
    decoupled = bool(args.decoupled_mask and p2)
    mask_class_ids = _resolve_mask_class_ids(args.mask_classes, class_names)
    strides = [4, 8, 16, 32] if p2 else [8, 16, 32]
    norm_cfg = dict(type="BN", requires_grad=True)

    cfg = dict(
        type="RTMDet",
        data_preprocessor=dict(
            type="DetDataPreprocessor",
            mean=[103.53, 116.28, 123.675],
            std=[57.375, 57.12, 58.395],
            bgr_to_rgb=False,
            batch_augments=None,
        ),
        backbone=dict(
            type="CSPNeXt", arch="P5", expand_ratio=0.5,
            deepen_factor=preset["deepen_factor"],
            widen_factor=preset["widen_factor"],
            out_indices=(1, 2, 3, 4) if p2 else (2, 3, 4),
            channel_attention=True, frozen_stages=-1, norm_eval=False,
            norm_cfg=norm_cfg, act_cfg=dict(type="SiLU", inplace=True),
        ),
        neck=dict(
            type="CSPNeXtPAFPN",
            in_channels=preset["neck_in_channels_4"] if p2 else preset["neck_in_channels_3"],
            out_channels=preset["feat_channels"],
            num_csp_blocks=1, expand_ratio=0.5,
            norm_cfg=norm_cfg, act_cfg=dict(type="SiLU", inplace=True),
        ),
        bbox_head=dict(
            type="WeightedRTMDetInsSepBNHead",
            focus_class_id=-1, focus_class_weight=1.0,
            mask_start_level=1 if decoupled else 0,
            mask_class_ids=mask_class_ids,
            num_classes=nc,
            in_channels=preset["feat_channels"],
            stacked_convs=2, share_conv=True, pred_kernel_size=1,
            feat_channels=preset["feat_channels"],
            act_cfg=dict(type="SiLU", inplace=True),
            norm_cfg=norm_cfg,
            anchor_generator=dict(type="MlvlPointGenerator", offset=0, strides=strides),
            bbox_coder=dict(type="DistancePointBBoxCoder"),
            loss_cls=dict(type="QualityFocalLoss", use_sigmoid=True, beta=2.0, loss_weight=1.0),
            loss_bbox=dict(type="GIoULoss", loss_weight=2.0),
            loss_mask=dict(type="DiceLoss", loss_weight=2.0, eps=5e-6, reduction="mean"),
            test_cfg=dict(
                nms_pre=1000, min_bbox_size=0, score_thr=0.05,
                nms=dict(type="nms", iou_threshold=0.6),
                max_per_img=100, mask_thr_binary=0.5,
            ),
        ),
    )
    print("⚠️ 未找到训练时的 *_pingpong_cfg.py, 正在按内置预设重建模型结构:")
    print(f"   size={size} p2={p2} decoupled_mask={decoupled} "
          f"mask_class_ids={mask_class_ids} nc={nc} imgsz={imgsz}")
    print("   如推理精度明显低于验证指标, 请用 --config 指定训练配置 py")
    return cfg


def _apply_test_cfg_overrides(model_cfg, args):
    """覆盖推理用的 test_cfg（score_thr / max_per_img / nms iou）。

    注意：RTMDet 实际推理走的是 **model 级** `test_cfg`
    （SingleStageDetector.predict 把 `self.test_cfg` 显式传给 bbox_head.predict，
    而 bbox_head 里的同名配置在 build 之后会被 model 级覆盖），
    所以必须改 model 级这一份，改 bbox_head 里的无效。
    """
    test_cfg = dict(model_cfg.get("test_cfg") or {})
    if not test_cfg:
        # 极少数 config 把 test_cfg 写在 head 里
        test_cfg = dict((model_cfg.get("bbox_head") or {}).get("test_cfg") or {})
    if args.score_thr is not None:
        test_cfg["score_thr"] = float(args.score_thr)
    if args.max_det is not None:
        test_cfg["max_per_img"] = int(args.max_det)
    if args.iou is not None:
        nms_cfg = dict(test_cfg.get("nms") or {"type": "nms"})
        nms_cfg["iou_threshold"] = float(args.iou)
        test_cfg["nms"] = nms_cfg
    model_cfg["test_cfg"] = test_cfg
    head = model_cfg.get("bbox_head")
    if isinstance(head, dict):
        head["test_cfg"] = dict(test_cfg)   # 同步一份，避免个别版本 head 自己读
    return model_cfg


def _load_checkpoint_into_model(model, ckpt_path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        meta = ckpt.get("meta", {}) or {}
    else:
        sd = ckpt
        meta = {}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"⚠️ 权重缺失 {len(missing)} 个键（前 5 个）: {missing[:5]}")
    if unexpected:
        print(f"⚠️ 权重多余 {len(unexpected)} 个键（前 5 个）: {unexpected[:5]}")
    if not missing and not unexpected:
        print("✅ 权重完全匹配（strict 一致）")
    if meta:
        info = []
        for key in ("epoch", "is_ema", "metric", "score", "class_name"):
            if key in meta:
                info.append(f"{key}={meta[key]}")
        if info:
            print(f"   checkpoint: {' | '.join(info)}")
    return meta


def load_rtmdet_model(args, device):
    """构建模型 + 载入权重。返回 (model, class_names, imgsz, want_half)。"""
    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        print(f"❌ 模型文件不存在: {model_path}")
        _exit(1)

    # 未显式指定规格时，从 checkpoint 路径推断 tiny / s（仅重建结构时用得上）
    if not args.size:
        args.size = _infer_size_from_path(model_path) or "s"

    cfg_path = None
    if args.config:
        cfg_path = Path(args.config).expanduser()
        if not cfg_path.is_file():
            print(f"❌ 指定的 --config 不存在: {cfg_path}")
            _exit(1)
    else:
        cfg_path = _find_saved_config(model_path)

    raw_classes = None
    imgsz = None
    if cfg_path and cfg_path.is_file():
        cfg = Config.fromfile(str(cfg_path))
        model_cfg = copy.deepcopy(dict(cfg.model))
        raw_classes = _classes_from_cfg(cfg)
        imgsz = _imgsz_from_cfg(cfg)
        print(f"🧩 使用训练配置: {cfg_path}")
    else:
        raw_classes = None
        nc_guess = 6
        print("ℹ️  未找到训练配置, 准备按内置预设重建结构")
        model_cfg = None
        if args.classes:
            raw_classes = [s.strip() for s in args.classes.split(",") if s.strip()]
            nc_guess = len(raw_classes)
        else:
            raw_classes = list(_DEFAULT_CLASS_NAMES)
            nc_guess = len(raw_classes)
        class_names_tmp = finalize_class_names(raw_classes, nc_guess)
        imgsz = args.imgsz or 960
        model_cfg = _build_model_cfg_from_presets(args, class_names_tmp, imgsz)

    nc = int(model_cfg.get("bbox_head", {}).get("num_classes", 0) or 0)
    if args.classes:
        raw_classes = [s.strip() for s in args.classes.split(",") if s.strip()]
    class_names = finalize_class_names(raw_classes, nc)
    if len(class_names) != nc:
        raise RuntimeError(f"类别数不匹配: 权重 num_classes={nc}, 名称数={len(class_names)}")

    imgsz = int(args.imgsz or imgsz or 960)
    if imgsz % 32 != 0:
        print(f"❌ --imgsz={imgsz} 必须是 32 的倍数")
        _exit(1)

    model_cfg = _apply_test_cfg_overrides(model_cfg, args)

    init_default_scope("mmdet")
    model = MODELS.build(model_cfg)
    meta = _load_checkpoint_into_model(model, model_path)

    head = model.bbox_head
    strides = [int(s[0]) for s in head.prior_generator.strides]
    mask_cls_ids = getattr(head, "mask_class_ids", None)
    test_cfg = model.test_cfg or {}
    n_params = sum(p.numel() for p in model.parameters())
    print("=" * 60)
    print(f"🏓 RTMDet-Ins 推理模型: {model_path.name}")
    print(f"   参数量      : {n_params / 1e6:.2f}M")
    print(f"   类别 ({nc})   : {class_names}")
    print(f"   strides     : {strides} | mask_start_level={getattr(head, 'mask_start_level', 0)}")
    print(f"   mask 类别   : {mask_cls_ids if mask_cls_ids is not None else '全部'}")
    print(f"   推理分辨率  : {imgsz} | pad={getattr(args, 'pad_mode', 'content')} "
          f"| score_thr={test_cfg.get('score_thr')} "
          f"| nms_iou={(test_cfg.get('nms') or {}).get('iou_threshold')} "
          f"| max_per_img={test_cfg.get('max_per_img')}")
    print("=" * 60)

    model.eval()
    model.to(device)
    try:
        model.data_preprocessor.to(device)   # 让 cast_data 把输入搬到 GPU
    except Exception:
        pass

    want_half = bool(args.half)
    if want_half and not str(device).startswith("cuda"):
        print("⚠️ CPU 上不支持 FP16 autocast, 已回退 FP32")
        want_half = False

    return model, class_names, imgsz, want_half


# ==================== 推理上下文 ====================
def build_context(model, class_names, imgsz, want_half, device, args):
    CLASS_CONFIG = {}
    for cls_id, raw_name in enumerate(class_names):
        logic = _match_logic(raw_name)
        if logic is not None:
            cfg = CLASS_CONFIG_TEMPLATE[logic]
            CLASS_CONFIG[cls_id] = {"name": logic, "raw_name": raw_name,
                                    "color": cfg["color"], "conf": cfg["conf"]}
        else:
            CLASS_CONFIG[cls_id] = {"name": raw_name, "raw_name": raw_name,
                                    "color": (128, 128, 128), "conf": args.conf}

    BALL_CLASS_ID = next((k for k, v in CLASS_CONFIG.items()
                          if v["name"] == BALL_LOGIC_NAME), None)
    TABLE_CLASS_ID = next((k for k, v in CLASS_CONFIG.items() if v["name"] == "table"), None)
    NET_CLASS_ID = next((k for k, v in CLASS_CONFIG.items() if v["name"] == "net"), None)

    CLASS_NAMES = {k: v["name"] for k, v in CLASS_CONFIG.items()}
    COLORS = {k: v["color"] for k, v in CLASS_CONFIG.items()}
    CONF_THRESHOLDS = build_conf_thresholds(args, CLASS_CONFIG)
    POLYGON_NEEDED_CLASS_IDS = {cls_id for cls_id, v in CLASS_CONFIG.items()
                                if v["name"] in POLYGON_NEEDED_LOGIC_NAMES}
    want_polygons = (not args.no_polygon) and bool(POLYGON_NEEDED_CLASS_IDS)

    head_mask_ids = getattr(getattr(model, "bbox_head", None), "mask_class_ids", None)
    if head_mask_ids is not None:
        mask_capable = {int(c) for c in head_mask_ids}
        lost = POLYGON_NEEDED_CLASS_IDS - mask_capable
        if lost:
            print(f"⚠️ 类别 {sorted(lost)} 不在模型的 mask 类别内, polygon 将退化用 bbox 四角")

    if BALL_CLASS_ID is None:
        print("⚠️ 未识别到乒乓球类别, ball_pos 将全部为 None（高光剪辑会失效）")

    print(f"类别: {CLASS_NAMES}")
    print(f"阈值: { {CLASS_NAMES[k]: v for k, v in CONF_THRESHOLDS.items()} }")
    print("ℹ️ Polygon 已禁用" if not want_polygons
          else f"ℹ️ Polygon 仅对类别 {sorted(POLYGON_NEEDED_CLASS_IDS)} 提取")

    return {
        "model": model, "device": device, "imgsz": imgsz, "want_half": want_half,
        "pad_mode": getattr(args, "pad_mode", "content") or "content",
        "CLASS_CONFIG": CLASS_CONFIG, "CLASS_NAMES": CLASS_NAMES, "COLORS": COLORS,
        "CONF_THRESHOLDS": CONF_THRESHOLDS,
        "BALL_CLASS_ID": BALL_CLASS_ID, "TABLE_CLASS_ID": TABLE_CLASS_ID,
        "NET_CLASS_ID": NET_CLASS_ID,
        "POLYGON_NEEDED_CLASS_IDS": POLYGON_NEEDED_CLASS_IDS,
        "want_polygons": want_polygons,
    }


# ==================== 前处理 / 前向 ====================
def _letterbox(frame_bgr, target_h, target_w, pad_value=114, mode="square",
               pad_multiple=32):
    """Resize(keep_ratio) + Pad，与训练验证流水线一致。

    mode="square" : 内容等比缩到 ≤(target_h, target_w) 后补到 target_h×target_w
                    （与训练完全一致：1080p → 960×540 内容 + 420 行灰边 → 960×960）
    mode="content": 只补到内容的下一档 32 倍数（1080p → 960×544），少算约 43% 像素，
                    内容像素与 square 完全一致，仅底部边缘 padding 变少

    返回 (图像, scale_factor, (canvas_h, canvas_w))
    """
    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        return (np.full((target_h, target_w, 3), pad_value, dtype=np.uint8),
                (1.0, 1.0), (target_h, target_w))
    ratio = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    if (new_w, new_h) != (w, h):
        # 与 mmdet Resize(interpolation='bilinear') 保持一致（mmcv.imresize → INTER_LINEAR）
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr

    if mode == "content":
        canvas_h = min(target_h, int(np.ceil(new_h / pad_multiple)) * pad_multiple)
        canvas_w = min(target_w, int(np.ceil(new_w / pad_multiple)) * pad_multiple)
    else:
        canvas_h, canvas_w = target_h, target_w

    if new_w != canvas_w or new_h != canvas_h:
        canvas = np.full((canvas_h, canvas_w, 3), pad_value, dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        resized = canvas
    return resized, (new_w / float(w), new_h / float(h)), (canvas_h, canvas_w)


def _make_data_sample(frame_bgr, scale_factor, pad_shape):
    h, w = frame_bgr.shape[:2]
    ds = DetDataSample()
    ds.set_metainfo(dict(
        ori_shape=(h, w, 3),
        img_shape=(int(round(h * scale_factor[1])), int(round(w * scale_factor[0])), 3),
        pad_shape=(pad_shape[0], pad_shape[1], 3),
        scale_factor=scale_factor,
    ))
    return ds


def _run_batch(ctx, frames_bgr):
    """一批 BGR 帧 → list[DetDataSample]（pred_instances 已还原到原图坐标）。"""
    model = ctx["model"]
    imgsz = ctx["imgsz"]
    pad_mode = ctx.get("pad_mode", "content")
    letterboxed = []
    samples = []
    for frame in frames_bgr:
        lb, sf, canvas = _letterbox(frame, imgsz, imgsz, mode=pad_mode)
        letterboxed.append(lb)
        samples.append(_make_data_sample(frame, sf, canvas))
    # content 模式下同一视频帧尺寸一致 → canvas 相同；万一不同则补到批内最大尺寸
    max_h = max(x.shape[0] for x in letterboxed)
    max_w = max(x.shape[1] for x in letterboxed)
    if any(x.shape[0] != max_h or x.shape[1] != max_w for x in letterboxed):
        padded = []
        for x in letterboxed:
            if x.shape[0] == max_h and x.shape[1] == max_w:
                padded.append(x)
            else:
                c = np.full((max_h, max_w, 3), 114, dtype=np.uint8)
                c[:x.shape[0], :x.shape[1]] = x
                padded.append(c)
        letterboxed = padded
    inputs = [torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)
              for x in letterboxed]
    data = dict(inputs=inputs, data_samples=samples)
    amp_ctx = (torch.autocast("cuda", dtype=torch.float16)
               if ctx.get("want_half") else nullcontext())
    with torch.inference_mode(), amp_ctx:
        results = model.test_step(data)
    return results


def warmup(ctx, device, batch_size=1):
    """用实际 batch 跑两轮预热：触发 MIOpen 按该 batch 形状编译/查找 kernel + 验证 FP16 是否可用。

    关于耗时（实测，8060S + ROCm 10.2）：
      * **冷缓存**（该显卡 + 该 dtype + 该输入形状第一次跑）：可达 300s+，一次性；
        编译结果落在 MIOPEN_USER_DB_PATH / MIOPEN_CUSTOM_CACHE_DIR（默认
        %LOCALAPPDATA%\\miopen），之后不再重编。
      * **热缓存**：每个进程首次前向仍有 8~16s 的一次性开销（MIOpen 逐层 find/plan），
        与磁盘缓存无关（两个独立进程测同一形状都是 ~15.8s），`--no-warmup` 只是把它
        挪到第一帧，总时长不变。
      * 换 `--batch-size` / `--imgsz` / FP16↔FP32 会增加新的 kernel 条目（N 变了）。
    """
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    bs = max(1, int(batch_size))
    t0 = time.time()
    try:
        for _ in range(2):
            _run_batch(ctx, [dummy] * bs)
    except Exception as e:
        if ctx.get("want_half"):
            print(f"⚠️ FP16 推理失败, 自动回退 FP32: {type(e).__name__}: {e}")
            ctx["want_half"] = False
            try:
                for _ in range(2):
                    _run_batch(ctx, [dummy] * bs)
            except Exception as e2:
                print(f"⚠️ 预热失败（继续执行）: {type(e2).__name__}: {e2}")
                return
        else:
            print(f"⚠️ 预热失败（继续执行）: {type(e).__name__}: {e}")
            return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    elapsed = time.time() - t0
    msg = (f"🔥 预热完成 {elapsed:.2f}s (imgsz={ctx['imgsz']}, batch={bs}, "
           f"{'FP16' if ctx.get('want_half') else 'FP32'})")
    if str(device).startswith("cuda"):
        try:
            msg += f" | GPU 显存 {torch.cuda.memory_allocated() / 1e6:.0f} MB"
        except Exception:
            pass
    print(msg)
    if elapsed >= 30.0:
        print("   ℹ️ 这次编译了很久: 通常是该显卡/dtype/输入形状的首次编译（一次性）, "
              "结果缓存在 %LOCALAPPDATA%\\miopen, 之后同样的 --batch-size/--imgsz/精度组合不会再等。")


# ==================== 单视频推理 ====================
def process_one_video(video_path, args, ctx, output_dir=None):
    if not os.path.isfile(str(video_path)):
        if os.path.isdir(str(video_path)):
            print(f"❌ --video 传进来的是目录: {video_path}")
            print("   直接传视频文件, 或用 --video <目录> (脚本会自动扫描该目录下的视频), "
                  "或用 --video-list-file <txt>")
        else:
            print(f"❌ 视频文件不存在: {video_path}")
        return False, None

    out_dir = output_dir or (os.path.dirname(args.output) if str(args.output).endswith(".json")
                             else args.output)
    os.makedirs(out_dir, exist_ok=True)
    log_path = (args.output if str(args.output).endswith(".json")
                else os.path.join(out_dir, "raw_detections.jsonl"))

    CLASS_CONFIG = ctx["CLASS_CONFIG"]
    CONF_THRESHOLDS = ctx["CONF_THRESHOLDS"]
    CLASS_NAMES = ctx["CLASS_NAMES"]
    COLORS = ctx["COLORS"]
    BALL_CLASS_ID = ctx["BALL_CLASS_ID"]
    TABLE_CLASS_ID = ctx["TABLE_CLASS_ID"]
    NET_CLASS_ID = ctx["NET_CLASS_ID"]
    POLYGON_NEEDED = ctx["POLYGON_NEEDED_CLASS_IDS"]
    want_polygons = ctx["want_polygons"]
    device = ctx["device"]

    try:
        print(f"\n📹 Video: {video_path}")
        if is_variable_frame_rate(video_path):
            print("⚠️ Variable Frame Rate (VFR) detected!")
            cfr_video_path = os.path.join(out_dir, "video_cfr.mp4")
            video_input_path = convert_vfr_to_cfr(
                video_path, cfr_video_path,
                highlights_pct=args.cfr_highlights,
                contrast_pct=args.cfr_contrast,
                saturation_pct=args.cfr_saturation)
        else:
            print("✅ Constant Frame Rate (CFR) confirmed.")
            video_input_path = video_path

        cap = cv2.VideoCapture(video_input_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_input_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.max_frames and args.max_frames > 0:
            total_frames = (min(total_frames, args.max_frames)
                            if total_frames > 0 else args.max_frames)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"视频尺寸异常: {width}x{height}")

        out_w = args.out_width
        out_h = max(2, int(round(height * out_w / width)))
        if out_h % 2 != 0:
            out_h += 1

        output_video_path = os.path.join(out_dir, "pingpong_detection.mp4")
        out_video = None
        if not args.no_detection_video:
            if args.writer_backend == "ffmpeg" and shutil.which("ffmpeg"):
                out_video = FFmpegWriter(output_video_path, out_w, out_h, fps,
                                         prefer=args.encoder, amf_quality=args.amf_quality,
                                         amf_qp=args.amf_qp)
                tag = out_video.encoder or "libx264(software)"
                print(f"🎬 FFmpeg pipe writer ({tag}) @ {out_w}x{out_h} fps={fps}")
            else:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_video = cv2.VideoWriter(output_video_path, fourcc, fps, (out_w, out_h))
                print(f"🎬 OpenCV writer @ {out_w}x{out_h} fps={fps}")
        else:
            print("⏭️  跳过检测可视化视频 (--no-detection-video)")

        total_counts = {c: 0 for c in CLASS_CONFIG}
        empty_frames = 0
        batch_size = max(1, args.batch_size)
        frame_idx = 0
        processed = 0
        start_time = datetime.now()
        last_log = start_time
        last_log_time = time.time()
        last_idx = 0
        ewma_fps = None

        if total_frames > 0:
            print(f"\n🚀 开始推理: {total_frames:,} 帧, batch={batch_size}, "
                  f"imgsz={ctx['imgsz']}, pad={ctx.get('pad_mode')}, "
                  f"half={ctx.get('want_half')}")
        else:
            print(f"\n🚀 开始推理 (总帧数未知), batch={batch_size}")

        with open(log_path, "w", encoding="utf-8") as log_f:
            while True:
                if args.max_frames and args.max_frames > 0 and frame_idx >= args.max_frames:
                    break
                batch_frames = []
                batch_idxs = []
                for _ in range(batch_size):
                    if args.max_frames and args.max_frames > 0 and frame_idx >= args.max_frames:
                        break
                    ret, frame = cap.read()
                    if not ret:
                        break
                    batch_frames.append(frame)
                    batch_idxs.append(frame_idx)
                    frame_idx += 1
                if not batch_frames:
                    break

                # 尾批用零帧 padding 到固定 batch：MIOpen 的卷积算法与 batch 形状相关，
                # 形状一变就要重新编译（实测 960 下约 10s），保持定长可避免尾批卡顿。
                actual_n = len(batch_frames)
                if 0 < actual_n < batch_size:
                    pad = np.zeros_like(batch_frames[-1])
                    batch_frames = batch_frames + [pad] * (batch_size - actual_n)

                results = _run_batch(ctx, batch_frames)
                if actual_n != len(batch_frames):
                    batch_frames = batch_frames[:actual_n]
                    results = results[:actual_n]

                for frame_raw, fidx, res in zip(batch_frames, batch_idxs, results):
                    frame_counts = {c: 0 for c in CLASS_CONFIG}
                    frame_dets = []
                    best = {}

                    inst = getattr(res, "pred_instances", None)
                    n = 0
                    if inst is not None:
                        try:
                            n = int(inst.bboxes.shape[0])
                        except Exception:
                            n = 0
                    bboxes = inst.bboxes.detach().float().cpu().numpy() if n else None
                    scores = inst.scores.detach().float().cpu().numpy() if n else None
                    labels = inst.labels.detach().cpu().numpy() if n else None
                    masks = getattr(inst, "masks", None) if n else None
                    if masks is not None and not torch.is_tensor(masks):
                        masks = None

                    for i in range(n):
                        cls_id = int(labels[i])
                        c = float(scores[i])
                        if cls_id not in CLASS_CONFIG or c < CONF_THRESHOLDS.get(cls_id, 0.0):
                            continue
                        x1, y1, x2, y2 = [float(v) for v in bboxes[i]]
                        if x2 <= x1 or y2 <= y1:
                            continue
                        name = CLASS_CONFIG[cls_id]["name"]
                        poly = None
                        if want_polygons and cls_id in POLYGON_NEEDED and masks is not None:
                            try:
                                m = masks[i].detach().cpu().numpy().astype(bool)
                                poly = mask_to_polygon(m, approx_eps_ratio=args.poly_approx)
                            except Exception:
                                poly = None
                        if poly is None and want_polygons and cls_id in POLYGON_NEEDED:
                            # 退化: 用 bbox 四角作 polygon
                            poly = [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)],
                                    [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]
                        det = {"class_id": cls_id, "class": name, "confidence": round(c, 3),
                               "bbox": [x1, y1, x2, y2], "polygon": poly}
                        frame_dets.append(det)
                        frame_counts[cls_id] += 1
                        if cls_id not in best or c > best[cls_id]["confidence"]:
                            best[cls_id] = det

                    ball_det = best.get(BALL_CLASS_ID)
                    bx = by = 0.0
                    ball_pos = None
                    if ball_det:
                        b = ball_det["bbox"]
                        bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
                        ball_pos = (bx, by)

                    if out_video is not None:
                        out_frame = cv2.resize(frame_raw, (out_w, out_h))
                        if masks is not None:
                            for i in range(n):
                                cid = int(labels[i])
                                if cid not in (TABLE_CLASS_ID, NET_CLASS_ID):
                                    continue
                                try:
                                    mm = masks[i].detach().cpu().numpy().astype(np.uint8)
                                    mm = cv2.resize(mm, (out_w, out_h),
                                                    interpolation=cv2.INTER_NEAREST).astype(bool)
                                except Exception:
                                    continue
                                color = (255, 0, 255) if cid == TABLE_CLASS_ID else (255, 255, 255)
                                alpha = 0.3 if cid == TABLE_CLASS_ID else 0.4
                                draw_mask_overlay_inplace(out_frame, mm, color, alpha)

                        sxd = out_w / float(frame_raw.shape[1])
                        syd = out_h / float(frame_raw.shape[0])
                        scaled = [{**d, "bbox": [d["bbox"][0] * sxd, d["bbox"][1] * syd,
                                                 d["bbox"][2] * sxd, d["bbox"][3] * syd]}
                                  for d in frame_dets]
                        draw_detections(out_frame, scaled, COLORS)
                        out_video.write(out_frame)

                    timestamp = fidx / fps
                    log_obj = {
                        "frame": fidx,
                        "timestamp": round(timestamp, 2),
                        "counts": {CLASS_NAMES[cid]: frame_counts[cid] for cid in CLASS_NAMES},
                        "ball_pos": (round(bx, 1), round(by, 1)) if ball_pos else None,
                        "detections": [
                            {"class": d["class"], "confidence": d["confidence"],
                             "bbox": [round(x, 1) for x in d["bbox"]],
                             "polygon": d.get("polygon")}
                            for d in frame_dets
                        ],
                    }
                    log_f.write(json.dumps(log_obj, ensure_ascii=False) + "\n")

                    for cid, cnum in frame_counts.items():
                        total_counts[cid] += cnum
                    if not any(v > 0 for v in frame_counts.values()):
                        empty_frames += 1
                    processed += 1

                # 定期 flush + 进度
                now = datetime.now()
                if time.time() - last_log_time >= max(0.1, float(args.log_flush_interval)):
                    try:
                        log_f.flush()
                    except Exception:
                        pass
                if args.empty_cache_every and processed and processed % args.empty_cache_every < batch_size:
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                if (now - last_log).total_seconds() >= 2.0:
                    dt = (now - last_log).total_seconds()
                    fps_now = (processed - last_idx) / max(dt, 1e-6)
                    ewma_fps = fps_now if ewma_fps is None else 0.7 * ewma_fps + 0.3 * fps_now
                    gpu_info = ""
                    if str(device).startswith("cuda"):
                        try:
                            gpu_info = f" | GPU显存={torch.cuda.memory_allocated() / 1e6:.0f}MB"
                        except Exception:
                            pass
                    if total_frames > 0:
                        pct = processed / total_frames * 100
                        bar_len = 30
                        filled = int(bar_len * min(processed, total_frames) / total_frames)
                        bar = "█" * filled + "░" * (bar_len - filled)
                        eta = (total_frames - processed) / max(ewma_fps, 1e-6)
                        print(f"  [{bar}] {pct:5.1f}%  "
                              f"帧 {processed:,}/{total_frames:,}  "
                              f"{fps_now:.1f} fps | ETA {eta:.0f}s  "
                              f"| 检出(已写): {sum(total_counts.values())}{gpu_info}",
                              flush=True)
                    else:
                        elapsed_total = (now - start_time).total_seconds()
                        print(f"  帧 {processed:,}  {fps_now:.1f} fps "
                              f"(EWMA {ewma_fps:.1f})  已耗时 {elapsed_total:.0f}s{gpu_info}",
                              flush=True)
                    last_log = now
                    last_idx = processed

        cap.release()
        if out_video is not None:
            out_video.release()
        if video_input_path != video_path and os.path.exists(video_input_path) and args.remove_cfr:
            try:
                os.remove(video_input_path)
            except Exception:
                pass

        elapsed = (datetime.now() - start_time).total_seconds()
        avg_fps = processed / max(elapsed, 1e-6)
        print(f"\n⏱️  Total: {elapsed:.1f}s | Avg: {avg_fps:.2f} fps "
              f"(processed {processed:,} frames)")

        total_detections = sum(total_counts.values())
        print(f"🔍 检测统计: 总检测数={total_detections} | 空帧={empty_frames}")
        for cid, cnum in total_counts.items():
            if cnum > 0:
                print(f"    {CLASS_NAMES[cid]}: {cnum}")

        print(f"✅ Inference Complete! Output: {out_dir}")
        print(f"📄 raw_detections.jsonl: {log_path}")
        if out_video is not None:
            print(f"🎬 pingpong_detection.mp4: {output_video_path}")
        return True, log_path
    except Exception as e:
        print(f"❌ process_one_video error: {e}")
        import traceback
        traceback.print_exc()
        return False, None


# ==================== 主流程 ====================
def _exit(code):
    """干净退出（Windows 下用 TerminateProcess 规避 ROCm/MIOpen DLL 卸载卡死）。"""
    code = int(code)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    if _IS_WINDOWS:
        try:
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            k32.TerminateProcess(k32.GetCurrentProcess(), code)
        except Exception:
            pass
    os._exit(code)


def main():
    args = parse_args()

    if args.device.isdigit():
        device = f"cuda:{args.device}"
    else:
        device = args.device
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("⚠️ 未检测到 GPU, 回退 CPU")
        device = "cpu"

    if torch.cuda.is_available() and device != "cpu":
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    print("=" * 60)
    print(f"🏓 PingPong Video Inference [RTMDet-Ins] [Platform: {platform.system()}]")
    print("=" * 60)
    if device != "cpu":
        try:
            dev_idx = int(args.device) if args.device.isdigit() else 0
            print(f"GPU: {torch.cuda.get_device_name(dev_idx)}")
        except Exception:
            pass

    t0 = time.time()
    model, class_names, imgsz, want_half = load_rtmdet_model(args, device)
    print(f"[BENCHMARK] model_loaded time={time.time() - t0:.1f}s")

    ctx = build_context(model, class_names, imgsz, want_half, device, args)
    if args.warmup:
        warmup(ctx, device, args.batch_size)

    if args.video_list_file:
        with open(args.video_list_file, "r", encoding="utf-8") as f:
            videos = [ln.strip() for ln in f if ln.strip()]
        if not videos:
            print("❌ video-list-file 为空")
            _exit(1)
    elif args.video and os.path.isdir(args.video):
        # 支持直接传目录：自动扫描其中的视频，逐个输出到 <output>/pipeline_<stem>
        videos = find_video_files(args.video)
        if not videos:
            print(f"❌ 目录中未找到视频文件 (支持格式: {', '.join(sorted(_VIDEO_EXTENSIONS))})")
            print(f"   目录: {args.video}")
            _exit(1)
        print("=" * 70)
        print(f"📂 批量模式: 在目录中找到 {len(videos)} 个视频文件, 将串行处理")
        print("=" * 70)
        for i, vp in enumerate(videos, 1):
            print(f"  [{i}] {Path(vp).name}")
        print()
    else:
        videos = None

    if videos is not None:
        failed = []
        for vp in videos:
            stem = os.path.splitext(os.path.basename(vp))[0]
            od = os.path.join(args.output, f"pipeline_{stem}")
            os.makedirs(od, exist_ok=True)
            ok, _ = process_one_video(vp, args, ctx, output_dir=od)
            if not ok:
                failed.append(vp)
        if failed:
            print(f"⚠️ {len(failed)} 个视频失败:")
            for f in failed:
                print(f"  - {f}")
            _exit(1)
    else:
        if not args.video:
            print("❌ 需指定 --video (视频文件或目录) / --video-list-file")
            _exit(1)
        ok, _ = process_one_video(args.video, args, ctx)
        _exit(0 if ok else 1)


if __name__ == "__main__":
    main()
