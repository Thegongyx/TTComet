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
    <output>/pingpong_detection.mp4  可视化检测视频（**默认不生成**，加 --detection-video 才输出）

模型结构来源（按优先级）:
  1. --config 指定的训练配置 py（train_rtmdet_ins.py 训练时会自动 dump 到
     runs_rtmdet/<name>/rtmdet_ins_<size>_pingpong_cfg.py）
  2. 自动在 checkpoint 所在目录 / 上一级目录搜索 *_pingpong_cfg.py
  3. 都没有时按 _MODEL_PRESETS（--size tiny|s + --p2/--decoupled-mask/--mask-classes）
     重建，并打印醒目提示（结构与训练时不一致会表现为精度下降，务必核对）

关键实现细节（与训练/验证口径严格对齐，改之前先看这里）:
  * 流水线（2026-12）: 读帧线程（解码 + letterbox）→ 主线程 GPU 前向 →
    后处理线程池（mask→polygon / 画检测框 / JSON）→ 主线程按序落盘。
    实测（tiny 960×544 FP16，8060S）：无检测视频 32→58 fps，带检测视频 25→55 fps；
    `--post-workers 0` 可退回串行。GPU 显存同时从 ~1.5 GB 降到 ~0.15 GB
    （掩码只保留 球桌/球网 的行，见 custom_hooks 的 masks_only_for_mask_classes）。
  * 预处理 = 验证流水线: Resize(scale=(S,S), keep_ratio=True) + Pad(114)，
    S 默认取训练配置里的 imgsz（这两个 checkpoint 都是 960）。
    训练/验证是 **960×960 的正方形画布**：1080p 视频 → 内容 960×540 + 底部 420 行灰边。
    本脚本默认 `--pad-mode content`：只补到内容的下一档 32 倍数（960×544），
    内容像素与 square 完全一致、仅少了灰边，算力省 ~43%（实测约 1.2x）。
    960×544 那个 checkpoint 就是按 960×544 训的（当前部署权重为 all22_v3，
    val 复算 **球 mAP50 0.8508 / 六类 0.7698**，见
    `runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md`）；
    画布对比（960×544 vs 960×960）的实测数据见历史 e300 报告 §7。
  * 归一化沿用模型自带的 DetDataPreprocessor（mean/std / bgr_to_rgb=False），
    所以送进去的必须是 **BGR** 的 CHW uint8 张量；
  * 后处理走 WeightedRTMDetInsSepBNHead._bbox_mask_post_process(rescale=True)，
    mask 直接还原到原始分辨率；且 mask 只在 mask_class_ids（球桌 4 / 球网 5）
    上解码，其余类别 mask 全 0（不要拿去提 polygon）；
  * 类别阈值在 head 的 score_thr（默认 0.05）之上再做逐类别过滤，
    与 inference_video.py 的 --conf / --conf-ball / ... 语义一致。
    ⚠️ 逐类下限**不得高于** EVAL_REPORT 的「最佳 F1 阈值 − 0.07」（本 run 口径）
    （球 0.47 / 其他球 0.09 / 球员 0.33 / 球拍 0.31 / 球桌 0.49 / 球网 0.61，
    见 runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md §3/§6）；
    调大之前先看那份报告，否则高光链路会因召回不足而丢回合。
  * 两种后端（2026-12），**默认按 `--model` 后缀自动选**（`.onnx` → onnx，
    `.pth/.pt` → torch，等价于自动补 `--backend` + `--onnx-model`；显式 `--backend` 优先）:
      --backend torch（默认）: mmdet 完整 head，训练/验证口径，最准但慢
                               （瓶颈是 head 的 nonzero/布尔索引/NMS 造成的 GPU 同步，
                                卷积只要 3.5 ms/帧，head 要 6~10 ms）
      --backend onnx        : 用 mobile/tools/export_rtmdet_mobile.py 导出的那份模型
                               （RGB 0..1 输入、每类 TopK-50、输出 [1,300,178] +
                                [1,8,68,120]），NMS/阈值在 Python 里补做。
                               DML 纯推理 4.2 ms/帧，端到端实测 125~130 fps。
    实测（tiny 960×544，同 1199 帧片段）: torch 18 fps（FP32）/39 fps（--half），
    onnx 128 fps。精度对拍（--score-thr 0.2 同参）: 逐类检出数差 <1%、
    ball_pos 中位 0.14 px、球桌/球网 polygon IoU 0.982/0.983。
    ⚠️ ONNX 的 letterbox **必须**与 torch 完全一致（左上角摆放 + 32 倍数画布）:
    锚点是网格量化的，画布整体平移 2px 就会让小球/球拍落到别的锚点上
    （实测居中补边时球拍 conf 0.41→0.17、球桌框差 4px）。
    ⚠️ 对拍时给同一个 `--score-thr`。把它放到 head 默认的 0.05 时，torch 会被
    低分噪声灌满并撞上 max_per_img=100 截断，两边噪声集合本来就不可比。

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

  # ONNX 后端（DirectML，最快；模型默认找 mobile/android/app/src/main/assets/
  #   rtmdet_tiny_960x544_fp16.onnx，可用 --onnx-model 指定）
  conda run -n rtmdet python src_rtmdet/inference_video_rtmdet.py `
      --backend onnx --video Videos/match.mp4 --output inference_output/rtmdet_onnx

  # 更省事：直接把 .onnx 交给 --model，后端自动切 onnx
  conda run -n rtmdet python src_rtmdet/inference_video_rtmdet.py `
      --model mobile/android/app/src/main/assets/rtmdet_tiny_960x544_fp16.onnx `
      --video Videos/match.mp4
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
import collections       # noqa: E402
import copy              # noqa: E402
import json              # noqa: E402
import queue             # noqa: E402
import shutil            # noqa: E402
import statistics        # noqa: E402
import subprocess        # noqa: E402
import threading         # noqa: E402
from concurrent.futures import ThreadPoolExecutor   # noqa: E402
from contextlib import nullcontext  # noqa: E402
from datetime import datetime       # noqa: E402
from pathlib import Path            # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# 在 import mmdet / mmengine 前应用 mmcv-lite 兼容补丁（batched_nms → torchvision.ops）
# torch/mmdet 只在 --backend torch 时才需要；ONNX 后端可在无 torch 的环境里跑
# （例如 webui/.venv，它带 onnxruntime-directml）。
torch = None
DetDataSample = None
_TORCH_STACK_ERR = None

try:  # pragma: no cover - 取决于运行环境
    from mmcv_compat import apply_mmcv_compat  # noqa: E402

    apply_mmcv_compat(verbose=False)

    import torch as _torch                              # noqa: E402
    from mmengine.config import Config                 # noqa: E402
    from mmengine.registry import init_default_scope    # noqa: E402
    from mmdet.registry import MODELS                   # noqa: E402
    from mmdet.structures import DetDataSample as _DDS  # noqa: E402

    import custom_hooks  # noqa: E402,F401  # 注册自定义 head / assigner

    torch = _torch
    DetDataSample = _DDS
except Exception as _e:  # noqa: BLE001
    _TORCH_STACK_ERR = _e


def _require_torch():
    """torch 后端入口处调用：缺 torch 时给出可操作的报错。"""
    if torch is None:
        raise RuntimeError(
            "当前环境没有 torch/mmdet，无法使用 --backend torch。"
            f"（导入失败: {type(_TORCH_STACK_ERR).__name__}: {_TORCH_STACK_ERR}）"
            " 请用 conda 环境 rtmdet 运行，或改用 --backend onnx。"
        )
    return torch


import cv2                    # noqa: E402
import numpy as np            # noqa: E402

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
# 这里的 "conf" 是**置信度下限**，规则（2026-12）: 不得高于 EVAL_REPORT 的
#   「该类别最佳 F1 阈值 − 0.05」（本 run 按用户要求取 − 0.07）
#   来源 runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md §3/§6
#     球 0.54→0.47 | 其他球 0.16→0.09 | 球员 0.40→0.33
#     球拍 0.38→0.31 | 球桌 0.56→0.49 | 球网 0.68→0.61
# 球/球拍/球桌/球网 现在都严格低于下限（0.10/0.30/0.30/0.30，有意为之：推理日志要
# 留候选给高光的轨迹关联）；其他球 / 球员 按新下限取值（0.09 / 0.33）。
CLASS_CONFIG_TEMPLATE = {
    "pingpangball": {
        "color": (0, 255, 0), "conf": 0.25,
        "aliases": ["pingpangball", "pingpongball", "ppball", "乒乓球"]
    },
    "otherball": {
        "color": (0, 140, 255), "conf": 0.09,
        "aliases": ["otherball", "其他比赛球"]
    },
    "player": {
        "color": (0, 140, 255), "conf": 0.33,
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
                   help="模型文件: .pth/.pt → mmdet(torch) 后端; .onnx → ONNX Runtime 后端"
                        "（按后缀自动选，等价于同时给 --backend/--onnx-model）。"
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
    p.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto",
                   help="推理后端（默认 auto=按 --model 后缀自动选）: "
                        "torch=mmdet 完整 head（训练/验证口径）; "
                        "onnx=导出模型 + ONNX Runtime（和手机同一条路，DML 上快 2~3 倍）")
    p.add_argument("--onnx-model", default=None,
                   help="ONNX 模型路径（默认自动找 mobile/android/app/src/main/assets/"
                        "rtmdet_tiny_960x544_fp16.onnx）")
    p.add_argument("--ort-provider", default="auto", choices=["auto", "dml", "cuda", "cpu"],
                   help="[onnx] ONNX Runtime 执行后端，auto=DML→CUDA→CPU")
    p.add_argument("--post-workers", type=int, default=2,
                   help="[流水线] 后处理线程数（mask→polygon / 画图 / JSON），默认 2；"
                        "实测 2 比 8 更快（GIL：线程多了只抢锁）；0=关闭流水线（串行）")
    p.add_argument("--prefetch-batches", type=int, default=4,
                   help="[流水线] 读帧线程预取的批数（队列深度），默认 4")
    p.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=False,
                   help="[流水线] GPU 前向放独立线程，与主线程的后处理/写盘重叠"
                        "（对齐 inference_video.py 的 --overlap）。实测本模型基本无收益"
                        "（瓶颈在模型前向本身），默认关闭")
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
    p.add_argument("--detection-video", action="store_true",
                   help="生成 pingpong_detection.mp4 可视化视频（默认不生成，只出 jsonl；"
                        "画框+编码约占 10~15% 耗时、磁盘 200~300 MB/10min）")
    p.add_argument("--no-detection-video", action="store_true",
                   help="[兼容旧命令] 不生成可视化视频（现在也是默认行为）")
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

    # 推理快速路径：掩码只保留"球桌/球网"这些 mask 类别的行（+ masks_indices 索引表）。
    # 否则每个检测框（80~90 个）都会分到一张 (H,W) 的空掩码，1080p 下每帧多出约 160 MB。
    try:
        model.bbox_head.masks_only_for_mask_classes = True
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
        "poly_approx": float(getattr(args, "poly_approx", 0.002) or 0.002),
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


def _prep_batch(ctx, frames_bgr):
    """BGR 帧列表 → 后端专属的预处理产物（在读帧线程里跑，纯 CPU）。

    - torch 后端: (inputs: list[CHW Tensor], samples: list[DetDataSample])
    - onnx  后端: list[(canvas_chw_f32, scale, offset, (frame_w, frame_h))]
    """
    if ctx.get("backend") == "onnx":
        return _onnx_prep(ctx, frames_bgr)

    _require_torch()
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
    return inputs, samples


def _forward(ctx, inputs, samples):
    """torch 后端：已预处理好的 batch → model.test_step 结果（GPU）。"""
    _require_torch()
    model = ctx["model"]
    data = dict(inputs=inputs, data_samples=samples)
    amp_ctx = (torch.autocast("cuda", dtype=torch.float16)
               if ctx.get("want_half") else nullcontext())
    with torch.inference_mode(), amp_ctx:
        return model.test_step(data)


def _forward_packs(ctx, payload):
    """后端统一的"前向"入口：payload → list[pack]（一帧一个 pack，见 _extract_inst_cpu）。"""
    if ctx.get("backend") == "onnx":
        return _onnx_forward(ctx, payload)
    inputs, samples = payload
    results = _forward(ctx, inputs, samples)
    return [_extract_inst_cpu(getattr(r, "pred_instances", None)) for r in results]


def _run_batch(ctx, frames_bgr):
    """一批 BGR 帧 → list[pack]。"""
    return _forward_packs(ctx, _prep_batch(ctx, frames_bgr))


# ==================== ONNX 后端（与手机同一份导出模型）====================
# 输入口径: RGB 0..1 + letterbox（几何与 torch 后端完全一致: 左上角摆放、32 倍数画布）。
# 这点**非常关键**: 锚点按网格量化，画布整体平移 2px 就会让小球/球拍落到别的锚点上
# （实测居中补边 vs 左上角: 球拍 conf 0.41→0.17、球 0.17→0.19、球桌框差 4px）。
def _onnx_prep(ctx, frames_bgr):
    """BGR 帧 → list[(NCHW RGB 0..1, scale, offset, (frame_w, frame_h))]。"""
    H, W = ctx["onnx_h"], ctx["onnx_w"]
    pad_mode = ctx.get("pad_mode", "content")
    items = []
    for frame in frames_bgr:
        lb, sf, _canvas = _letterbox(frame, H, W, mode=pad_mode)
        if lb.shape[0] != H or lb.shape[1] != W:
            fixed = np.full((H, W, 3), 114, dtype=np.uint8)
            h2, w2 = min(H, lb.shape[0]), min(W, lb.shape[1])
            fixed[:h2, :w2] = lb[:h2, :w2]
            lb = fixed
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        items.append((np.ascontiguousarray(rgb.transpose(2, 0, 1))[None, ...],
                      sf, (0, 0), (frame.shape[1], frame.shape[0])))
    return items


def _decode_rtmdet_mask_logits(proto, params, canvas_w, rect=None):
    """proto (8,ph,pw) + row[6:178] → logits（画布坐标系，可只算子区域）。

    与 mobile/core/src/table_mask.cpp::decodeRtmDetLargestComponent 同一套数学
    （3 层 1x1 动态卷积: 10→8 relu → 8→8 relu → 8→1）。params = [prior_x, prior_y,
    prior_stride, kernel[169]]。rect=(px1, py1, px2, py2) 只算这块 proto 子区域。
    """
    ph, pw = proto.shape[-2], proto.shape[-1]
    stride = max(1.0, float(params[2]))
    inv_norm = 1.0 / (stride * 8.0)
    mask_stride = float(canvas_w) / float(pw)
    px1, py1, px2, py2 = rect if rect else (0, 0, pw, ph)

    k = np.asarray(params[3:], dtype=np.float32)
    w0 = k[0:80].reshape(8, 10)
    b0 = k[152:160]
    w1 = k[80:144].reshape(8, 8)
    b1 = k[160:168]
    w2 = k[144:152].reshape(1, 8)
    b2 = float(k[168])

    xs = np.arange(px1, px2, dtype=np.float32) * mask_stride
    ys = np.arange(py1, py2, dtype=np.float32) * mask_stride
    feats = proto[:, py1:py2, px1:px2] if proto.ndim == 3 else proto
    hh, ww = py2 - py1, px2 - px1
    in10 = np.empty((hh, ww, 10), dtype=np.float32)
    in10[..., 0] = (np.float32(params[0]) - xs) * inv_norm
    in10[..., 1] = ((np.float32(params[1]) - ys) * inv_norm)[:, None]
    if feats.shape[0] == 8:            # (8, h, w)
        in10[..., 2:10] = np.transpose(feats, (1, 2, 0))
    else:                              # (h, w, 8)
        in10[..., 2:10] = feats

    h0 = np.maximum(in10 @ w0.T + b0, 0.0)
    h1 = np.maximum(h0 @ w1.T + b1, 0.0)
    return (h1 @ w2.T).squeeze(-1) + b2


def _mask_polygon(proto, params, box_canvas, canvas_w, canvas_h, scale, eps_ratio,
                  pad_cells=1):
    """单实例掩码 → 原图坐标 polygon。

    裁剪范围按 mask proto 网格对齐（一格的 8 倍步长），这样把子区域双线性放大到
    "原图像素"后，轮廓坐标就是原图 1px 精度（不做整图放大，省 20 倍算力）。
    """
    ph, pw = proto.shape[-2], proto.shape[-1]
    cell_x = (float(canvas_w) / float(pw)) / float(scale[0])   # 每格 = 多少原图像素
    cell_y = (float(canvas_h) / float(ph)) / float(scale[1])
    sx, sy = scale
    bx1, by1, bx2, by2 = (box_canvas[0] / sx, box_canvas[1] / sy,
                          box_canvas[2] / sx, box_canvas[3] / sy)
    ix1 = max(0, int(np.floor(bx1 / cell_x)) - pad_cells)
    iy1 = max(0, int(np.floor(by1 / cell_y)) - pad_cells)
    ix2 = min(pw, int(np.ceil(bx2 / cell_x)) + pad_cells + 1)
    iy2 = min(ph, int(np.ceil(by2 / cell_y)) + pad_cells + 1)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    z = _decode_rtmdet_mask_logits(proto, params, canvas_w, (ix1, iy1, ix2, iy2))
    dw = max(1, int(round((ix2 - ix1) * cell_x)))
    dh = max(1, int(round((iy2 - iy1) * cell_y)))
    m = cv2.resize(z, (dw, dh), interpolation=cv2.INTER_LINEAR) > 0.0
    poly = mask_to_polygon(m, approx_eps_ratio=eps_ratio)
    if not poly:
        return None
    ox, oy = ix1 * cell_x, iy1 * cell_y
    return [[round(px + ox, 1), round(py + oy, 1)] for px, py in poly]


def _nms_numpy(boxes, scores, labels, iou_thr):
    """逐类别贪心 NMS，返回下标数组（保持得分降序）。"""
    keep = []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        order = idx[np.argsort(-scores[idx])]
        b = boxes[order]
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        alive = np.ones(len(order), dtype=bool)
        for i in range(len(order)):
            if not alive[i]:
                continue
            keep.append(int(order[i]))
            if i + 1 >= len(order):
                break
            xx1 = np.maximum(x1[i], x1[i + 1:])
            yy1 = np.maximum(y1[i], y1[i + 1:])
            xx2 = np.minimum(x2[i], x2[i + 1:])
            yy2 = np.minimum(y2[i], y2[i + 1:])
            inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
            iou = inter / np.maximum(areas[i] + areas[i + 1:] - inter, 1e-9)
            alive[i + 1:] &= iou < iou_thr
    keep = np.asarray(keep, dtype=np.int64)
    return keep[np.argsort(-scores[keep])] if keep.size else keep


def _onnx_forward(ctx, items):
    """ONNX 后端前向：list[(chw, sf, off, (fw, fh))] → list[pack]。"""
    sess = ctx["onnx_sess"]
    in_name = ctx["onnx_input"]
    canvas_w, canvas_h = ctx["onnx_w"], ctx["onnx_h"]
    conf_thr = ctx["CONF_THRESHOLDS"]
    mask_needed = ctx["POLYGON_NEEDED_CLASS_IDS"]
    want_polygons = ctx["want_polygons"]
    iou_thr = float(ctx.get("onnx_nms_iou", 0.6) or 0.6)
    max_per_img = int(ctx.get("max_per_img", 100) or 100)
    # 与 torch 后端同口径: --score-thr 是"进 NMS 之前"的统一下限
    min_thr = max(min(conf_thr.values()) if conf_thr else 0.05,
                  float(ctx.get("score_thr") or 0.0))
    packs = []
    for arr, sf, _off, _fh in items:
        outs = sess.run(None, {in_name: arr})
        rows = outs[0][0]
        proto = outs[1][0] if len(outs) > 1 else None
        pack = {"n": 0, "bboxes": None, "scores": None, "labels": None,
                "masks": None, "masks_indices": None, "polygons": None}
        if rows.size == 0:
            packs.append(pack)
            continue
        ncol = int(rows.shape[1])
        # 1) 先按"最低类别阈值"粗筛（导出模型每类只有 TopK 50 行）
        pre = np.nonzero(rows[:, 4] >= min_thr)[0]
        if pre.size == 0:
            packs.append(pack)
            continue
        boxes = rows[pre, 0:4].astype(np.float32)
        scores = rows[pre, 4].astype(np.float32)
        labels = rows[pre, 5].astype(np.int64)
        # 2) 逐类 NMS（导出图里没有 NMS，同类会有多行几乎重合的框）
        keep = _nms_numpy(boxes, scores, labels, iou_thr)
        sel = pre[keep]                      # 回到导出表的原始行号（mask 参数从这取）
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        # 3) 逐类别阈值（与 torch 后处理同口径），再按得分截断到 max_per_img
        thr_v = np.array([conf_thr.get(int(c), 0.0) for c in labels.tolist()],
                         dtype=np.float32)
        ok = scores >= thr_v
        if not ok.all():
            boxes, scores, labels, sel = boxes[ok], scores[ok], labels[ok], sel[ok]
        if len(scores) > max_per_img:
            boxes, scores = boxes[:max_per_img], scores[:max_per_img]
            labels, sel = labels[:max_per_img], sel[:max_per_img]
        # 4) 画布坐标 → 原图坐标
        sx, sy = sf
        boxes = np.stack([boxes[:, 0] / sx, boxes[:, 1] / sy,
                          boxes[:, 2] / sx, boxes[:, 3] / sy], axis=1)
        pack.update(n=len(scores), bboxes=boxes, scores=scores, labels=labels)
        # 5) mask 类别只把 proto 行 + kernel 参数带下去，polygon 由后处理线程解
        if want_polygons and ncol >= 178 and proto is not None:
            pend = {}
            for i, c in enumerate(labels.tolist()):
                if int(c) in mask_needed:
                    pend[i] = (rows[sel[i], 6:ncol].astype(np.float32),
                               rows[sel[i], 0:4].astype(np.float32))
            if pend:
                pack["rtm_proto"] = proto
                pack["rtm_pending"] = pend
                pack["rtm_geom"] = (canvas_w, canvas_h, sx, sy)
        packs.append(pack)
    return packs


def _load_onnx(ctx_needed, args, device):
    """加载 ONNX 模型（默认 DirectML，回退 CPU）。"""
    import onnxruntime as ort
    model_path = args.onnx_model or _default_onnx_model()
    from_bytes = isinstance(model_path, (bytes, bytearray))   # WebUI 加密资产解密后的内存字节
    if not from_bytes and not os.path.isfile(model_path):
        print(f"❌ ONNX 模型不存在: {model_path}")
        print("   请用 --onnx-model 指定（例如 mobile/android/app/src/main/assets/"
              "rtmdet_tiny_960x544_fp16.onnx），或先执行 src_rtmdet 的导出脚本。")
        _exit(1)
    avail = ort.get_available_providers()
    prefer = (args.ort_provider or "auto").lower()
    if prefer == "auto":
        order = [ep for ep in ("DmlExecutionProvider", "CUDAExecutionProvider",
                               "CPUExecutionProvider") if ep in avail]
    elif prefer == "dml":
        order = [ep for ep in ("DmlExecutionProvider", "CPUExecutionProvider") if ep in avail]
    elif prefer == "cuda":
        order = [ep for ep in ("CUDAExecutionProvider", "CPUExecutionProvider") if ep in avail]
    else:
        order = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, providers=order)
    inp = sess.get_inputs()[0]
    shape = [d for d in inp.shape]
    if len(shape) != 4 or any(isinstance(d, str) for d in shape):
        print(f"❌ ONNX 输入形状不是静态 NCHW: {shape}")
        _exit(1)
    _, _, h, w = shape
    print(f"🧩 ONNX 后端: {'<内存字节>' if from_bytes else model_path}")
    print(f"   输入 {shape} | 实际 provider: {sess.get_providers()[0]}")
    print(f"   输出: {[ (o.name, o.shape) for o in sess.get_outputs() ]}")
    return {
        "backend": "onnx",
        "onnx_sess": sess,
        "onnx_input": inp.name,
        "onnx_w": int(w),
        "onnx_h": int(h),
        "imgsz": int(w),
        "want_half": False,
        "onnx_nms_iou": float(args.iou) if args.iou is not None else 0.6,
        "max_per_img": int(args.max_det) if args.max_det else 100,
        "score_thr": float(args.score_thr) if args.score_thr is not None else 0.0,
    }


def _default_onnx_model():
    cands = [
        _PROJECT_ROOT / "mobile" / "android" / "app" / "src" / "main" / "assets"
        / "rtmdet_tiny_960x544_fp16.onnx",
    ]
    for p in cands:
        if p.is_file():
            return str(p)
    return str(cands[0])


# ==================== 流水线：读帧线程 + 后处理线程池 ====================
class _Immediate:
    """--post-workers 0 时的替身：结果已算好，接口与 Future 一致。"""
    __slots__ = ("_v",)

    def __init__(self, v):
        self._v = v

    def done(self):
        return True

    def result(self):
        return self._v


def _extract_inst_cpu(inst):
    """GPU 上的 InstanceData → 纯 CPU 数据（必须在主线程调用，避免 worker 里做 GPU 同步）。"""
    pack = {"n": 0, "bboxes": None, "scores": None, "labels": None,
            "masks": None, "masks_indices": None}
    if inst is None:
        return pack
    try:
        n = int(inst.bboxes.shape[0])
    except Exception:
        n = 0
    pack["n"] = n
    if not n:
        return pack
    pack["bboxes"] = inst.bboxes.detach().float().cpu().numpy()
    pack["scores"] = inst.scores.detach().float().cpu().numpy()
    pack["labels"] = inst.labels.detach().cpu().numpy()
    masks = getattr(inst, "masks", None)
    if masks is not None and torch.is_tensor(masks):
        pack["masks"] = masks.detach().cpu().numpy()
        mi = getattr(inst, "masks_indices", None)
        if mi is not None and torch.is_tensor(mi):
            pack["masks_indices"] = mi.detach().cpu().numpy()
    else:
        # 推理快速路径：head 把"只含 mask 类别"的掩码 + 布尔标记放进了 metainfo。
        # 索引映射在这里算（消费者本来就要 .cpu() 同步，不额外增加同步点）。
        meta = getattr(inst, "metainfo", None) or {}
        mc = meta.get("masks_compact")
        mn = meta.get("masks_need")
        if mc is not None and torch.is_tensor(mc):
            need_np = (mn.detach().cpu().numpy().astype(bool)
                       if (mn is not None and torch.is_tensor(mn))
                       else None)
            pack["masks"] = mc.detach().cpu().numpy()
            pack["masks_indices"] = (np.nonzero(need_np)[0] if need_np is not None else None)
    return pack


def _post_frame(ctx, pack, frame_raw, fidx, fps, out_w, out_h):
    """后处理单帧（纯 CPU，可在 worker 线程里跑）。

    返回 dict：json 行、该帧 counts、ball_pos、以及（需要时）画好的检测可视化帧。
    """
    CLASS_CONFIG = ctx["CLASS_CONFIG"]
    CLASS_NAMES = ctx["CLASS_NAMES"]
    CONF_THRESHOLDS = ctx["CONF_THRESHOLDS"]
    COLORS = ctx["COLORS"]
    BALL_CLASS_ID = ctx["BALL_CLASS_ID"]
    TABLE_CLASS_ID = ctx["TABLE_CLASS_ID"]
    NET_CLASS_ID = ctx["NET_CLASS_ID"]
    POLYGON_NEEDED = ctx["POLYGON_NEEDED_CLASS_IDS"]
    want_polygons = ctx["want_polygons"]
    poly_approx = ctx.get("poly_approx", 0.002)
    n = pack["n"]
    frame_counts = {c: 0 for c in CLASS_CONFIG}
    frame_dets = []
    best = {}
    frame_dets_counts = frame_counts

    bboxes = pack["bboxes"]
    scores = pack["scores"]
    labels = pack["labels"]
    masks = pack["masks"]
    # masks 可能是"只含 mask 类别"的紧凑张量 → 用 masks_indices 建 检测下标→行号 映射
    row_of = None
    if masks is not None and pack["masks_indices"] is not None:
        row_of = {int(k): r for r, k in enumerate(pack["masks_indices"].tolist())}

    def _mask_of(i):
        if masks is None:
            return None
        r = i if row_of is None else row_of.get(i)
        if r is None or r >= len(masks):
            return None
        return masks[r]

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
        poly_map = pack.get("polygons")
        if poly_map is not None:
            poly = poly_map.get(i)
        if poly is None and want_polygons and cls_id in POLYGON_NEEDED:
            m = _mask_of(i)
            if m is not None:
                try:
                    poly = mask_to_polygon(m.astype(bool), approx_eps_ratio=poly_approx)
                except Exception:
                    poly = None
        if poly is None and cls_id in POLYGON_NEEDED:
            # ONNX 后端: proto + 逐实例 kernel → 原图像素精度解掩码
            pend = pack.get("rtm_pending")
            ent = pend.get(i) if pend else None
            if ent is not None:
                gw, gh, gsx, gsy = pack["rtm_geom"]
                try:
                    poly = _mask_polygon(pack["rtm_proto"], ent[0], ent[1],
                                         gw, gh, (gsx, gsy), poly_approx)
                except Exception:
                    poly = None
        if poly is None and want_polygons and cls_id in POLYGON_NEEDED:
            # 退化: 用 bbox 四角作 polygon
            poly = [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)],
                    [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]
        det = {"class_id": cls_id, "class": name, "confidence": round(c, 3),
               "bbox": [x1, y1, x2, y2], "polygon": poly}
        frame_dets.append(det)
        frame_dets_counts[cls_id] += 1
        if cls_id not in best or c > best[cls_id]["confidence"]:
            best[cls_id] = det

    ball_det = best.get(BALL_CLASS_ID)
    bx = by = 0.0
    ball_pos = None
    if ball_det:
        b = ball_det["bbox"]
        bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        ball_pos = (bx, by)

    out_frame = None
    if frame_raw is not None:
        out_frame = cv2.resize(frame_raw, (out_w, out_h))
        if masks is not None:
            for i in range(n):
                cid = int(labels[i])
                if cid not in (TABLE_CLASS_ID, NET_CLASS_ID):
                    continue
                m = _mask_of(i)
                if m is None:
                    continue
                try:
                    mm = cv2.resize(m.astype(np.uint8), (out_w, out_h),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
                except Exception:
                    continue
                color = (255, 0, 255) if cid == TABLE_CLASS_ID else (255, 255, 255)
                alpha = 0.3 if cid == TABLE_CLASS_ID else 0.4
                draw_mask_overlay_inplace(out_frame, mm, color, alpha)
        elif want_polygons and frame_dets:
            sxd0 = out_w / float(frame_raw.shape[1])
            syd0 = out_h / float(frame_raw.shape[0])
            for d in frame_dets:
                if d["class"] not in ("table", "net") or not d.get("polygon"):
                    continue
                pts = np.array([[int(px * sxd0), int(py * syd0)]
                                for px, py in d["polygon"]], np.int32)
                if len(pts) < 3:
                    continue
                color = (255, 0, 255) if d["class"] == "table" else (255, 255, 255)
                overlay = out_frame.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.3, out_frame, 0.7, 0, out_frame)
        sxd = out_w / float(frame_raw.shape[1])
        syd = out_h / float(frame_raw.shape[0])
        scaled = [{**d, "bbox": [d["bbox"][0] * sxd, d["bbox"][1] * syd,
                                 d["bbox"][2] * sxd, d["bbox"][3] * syd]}
                  for d in frame_dets]
        draw_detections(out_frame, scaled, COLORS)

    log_obj = {
        "frame": fidx,
        "timestamp": round(fidx / fps, 2),
        "counts": {CLASS_NAMES[cid]: frame_dets_counts[cid] for cid in CLASS_NAMES},
        "ball_pos": (round(bx, 1), round(by, 1)) if ball_pos else None,
        "detections": [
            {"class": d["class"], "confidence": d["confidence"],
             "bbox": [round(x, 1) for x in d["bbox"]],
             "polygon": d.get("polygon")}
            for d in frame_dets
        ],
    }
    return {"line": json.dumps(log_obj, ensure_ascii=False) + "\n",
            "counts": frame_dets_counts, "out_frame": out_frame}


def _post_frame_safe(ctx, pack, frame_raw, fidx, fps, out_w, out_h):
    """worker 入口：单帧后处理失败不影响整片（返回空帧记录）。"""
    try:
        return _post_frame(ctx, pack, frame_raw, fidx, fps, out_w, out_h)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 第 {fidx} 帧后处理失败: {type(e).__name__}: {e}")
        return {"line": json.dumps({"frame": fidx, "timestamp": round(fidx / fps, 2),
                                    "counts": {}, "ball_pos": None, "detections": []},
                                   ensure_ascii=False) + "\n",
                "counts": {}, "out_frame": None}


class _Forwarder(threading.Thread):
    """GPU 前瞻线程：主线程做后处理/写盘时，GPU 已经在算下一批（对齐 v8 的 --overlap）。"""

    def __init__(self, ctx, in_q, out_q):
        super().__init__(name="rtmdet-forward", daemon=True)
        self.ctx = ctx
        self.in_q = in_q
        self.out_q = out_q

    def run(self):
        try:
            while True:
                item = self.in_q.get()
                if item is None:
                    break
                seq, payload = item
                try:
                    res = _forward_packs(self.ctx, payload)
                    self.out_q.put((seq, res, None))
                except Exception as e:  # noqa: BLE001
                    self.out_q.put((seq, None, e))
        finally:
            self.out_q.put(None)


class _BatchReader(threading.Thread):
    """读帧线程：解码 + letterbox + 建 tensor，把 batch 投进有界队列（>=1 即可）。

    `--no-detection-video` 时不保留原始帧（省内存）；需要可视化时把原始帧一起带过去。
    """

    def __init__(self, cap, ctx, batch_size, max_frames, q, keep_frames):
        super().__init__(name="rtmdet-reader", daemon=True)
        self.cap = cap
        self.ctx = ctx
        self.batch_size = batch_size
        self.max_frames = max_frames
        self.q = q
        self.keep_frames = keep_frames

    def run(self):
        idx = 0
        try:
            while True:
                if self.max_frames and idx >= self.max_frames:
                    break
                frames, idxs = [], []
                for _ in range(self.batch_size):
                    if self.max_frames and idx >= self.max_frames:
                        break
                    ret, frame = self.cap.read()
                    if not ret:
                        break
                    frames.append(frame)
                    idxs.append(idx)
                    idx += 1
                if not frames:
                    break
                actual = len(frames)
                # 尾批用零帧 padding 到固定 batch（MIOpen 的卷积算法与 batch 形状相关）
                padded = frames
                if 0 < actual < self.batch_size:
                    pad = np.zeros_like(frames[-1])
                    padded = frames + [pad] * (self.batch_size - actual)
                payload = _prep_batch(self.ctx, padded)
                self.q.put((idxs, frames if self.keep_frames else None,
                            payload, actual))
        finally:
            self.q.put(None)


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
        # 可视化视频默认关闭（只产出 jsonl）；--detection-video 显式开启
        want_detection_video = bool(getattr(args, "detection_video", False)) \
            and not bool(getattr(args, "no_detection_video", False))
        out_video = None
        if want_detection_video:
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
            print("⏭️  跳过检测可视化视频 （默认只出 jsonl；要可视化请加 --detection-video）")

        total_counts = {c: 0 for c in CLASS_CONFIG}
        empty_frames = 0
        batch_size = max(1, args.batch_size)
        processed = 0
        start_time = datetime.now()
        last_log = start_time
        last_log_time = time.time()
        last_idx = 0
        ewma_fps = None

        if total_frames > 0:
            print(f"\n🚀 开始推理: {total_frames:,} 帧, batch={batch_size}, "
                  f"imgsz={ctx['imgsz']}, pad={ctx.get('pad_mode')}, "
                  f"half={ctx.get('want_half')}, "
                  f"后处理线程={max(0, int(args.post_workers))}, "
                  f"预取={max(1, int(args.prefetch_batches))}批")
        else:
            print(f"\n🚀 开始推理 (总帧数未知), batch={batch_size}")

        post_workers = max(0, int(args.post_workers))
        prefetch = max(1, int(args.prefetch_batches))
        # 流水线: 读帧线程 → 主线程 GPU 前向 → 后处理线程池 → 主线程按序落盘
        read_q = queue.Queue(maxsize=prefetch)
        reader = _BatchReader(cap, ctx, batch_size,
                              int(args.max_frames or 0), read_q,
                              keep_frames=want_detection_video)
        pool = (ThreadPoolExecutor(max_workers=post_workers,
                                   thread_name_prefix="rtmdet-post")
                if post_workers > 0 else None)
        pending = collections.deque()           # (fidx, Future) 按帧序
        max_pending = max(4, batch_size * (post_workers if pool else 1) * 2)

        log_f = open(log_path, "w", encoding="utf-8")

        def _write_payload(fidx, payload):
            nonlocal processed, empty_frames
            log_f.write(payload["line"])
            if out_video is not None and payload.get("out_frame") is not None:
                out_video.write(payload["out_frame"])
            for cid, cnum in payload["counts"].items():
                total_counts[cid] += cnum
            if not any(v > 0 for v in payload["counts"].values()):
                empty_frames += 1
            processed += 1

        def _submit_results(results, meta):
            """把一批推理结果按帧投给后处理线程池（保持帧序）。"""
            _seq, idxs, frames_keep, actual = meta
            if actual != len(results):
                results = results[:actual]
            for k in range(actual):
                fidx = idxs[k]
                pack = results[k]
                fraw = frames_keep[k] if frames_keep is not None else None
                if pool is not None:
                    fut = pool.submit(_post_frame_safe, ctx, pack, fraw, fidx,
                                      fps, out_w, out_h)
                else:
                    fut = _Immediate(_post_frame_safe(ctx, pack, fraw, fidx,
                                                      fps, out_w, out_h))
                pending.append((fidx, fut))

        reader.start()
        forwarder = None
        if bool(getattr(args, "overlap", False)):
            fwd_in = queue.Queue(maxsize=2)
            fwd_out = queue.Queue(maxsize=2)
            forwarder = _Forwarder(ctx, fwd_in, fwd_out)
            forwarder.start()
        outstanding = None          # (seq, idxs, frames_keep, actual)
        fwd_seq = 0
        try:
            while True:
                item = read_q.get()
                if item is None:
                    break
                idxs, frames_keep, payload, actual = item
                if forwarder is not None:
                    fwd_in.put((fwd_seq, payload))
                    if outstanding is not None:
                        _out = fwd_out.get()
                        if _out is None:
                            raise RuntimeError("前向线程意外退出")
                        seq, res, err = _out
                        if err is not None:
                            raise err
                        _submit_results(res, outstanding)
                    outstanding = (fwd_seq, idxs, frames_keep, actual)
                    fwd_seq += 1
                else:
                    results = _forward_packs(ctx, payload)
                    _submit_results(results, (0, idxs, frames_keep, actual))

                # 非阻塞地按序落盘：GPU 可以立刻开始下一批前向
                while pending and pending[0][1].done():
                    fidx, fut = pending.popleft()
                    _write_payload(fidx, fut.result())
                # 背压：后处理落后太多时阻塞等待最老的一帧，避免 pending 无限增长
                while len(pending) > max_pending:
                    fidx, fut = pending.popleft()
                    _write_payload(fidx, fut.result())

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

            # 收尾：把剩余结果全部按序落盘
            if forwarder is not None and outstanding is not None:
                _out = fwd_out.get()
                if _out is not None:
                    seq, res, err = _out
                    if err is not None:
                        raise err
                    _submit_results(res, outstanding)
                outstanding = None
            while pending:
                fidx, fut = pending.popleft()
                _write_payload(fidx, fut.result())
        finally:
            if forwarder is not None:
                try:
                    fwd_in.put(None)
                except Exception:
                    pass
                forwarder.join(timeout=10)
            if pool is not None:
                pool.shutdown(wait=True)
            try:
                log_f.flush()
                log_f.close()
            except Exception:
                pass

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
        # 本脚本只做逐帧推理：明确给出下一步（剪辑/渲染）的命令，避免以为流程断了
        print("\nℹ️ 本脚本只做逐帧推理，**不剪辑、不渲染特效**。要高光成片请接着跑（可直接复制）：")
        print(f"   conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `")
        print(f"       --video \"{video_path}\" --skip-inference `")
        print(f"       --raw-detections \"{log_path}\" --work-dir \"{out_dir}\"")
        print("   （或者不加 --skip-inference 直接让流水线重跑推理 + 渲染）")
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


_ONNX_SUFFIXES = {".onnx"}
_TORCH_SUFFIXES = {".pth", ".pt", ".ckpt"}


def _resolve_backend(args):
    """按 `--model` 后缀自动选后端：.onnx → onnx，.pth/.pt/.ckpt → torch。

    显式 `--backend torch|onnx` 优先（与后缀冲突时以显式为准并告警）。
    选 onnx 时顺手把 `--onnx-model` 指向 `--model`，这样只给一个 `--model x.onnx`
    就够，不用再记 `--backend onnx --onnx-model ...`。
    """
    explicit = str(getattr(args, "backend", "auto") or "auto").lower()
    model_path = str(getattr(args, "model", "") or "")
    suffix = Path(model_path).suffix.lower() if model_path else ""
    onnx_model = getattr(args, "onnx_model", None)

    if suffix in _ONNX_SUFFIXES:
        auto = "onnx"
        if onnx_model and os.path.abspath(onnx_model) != os.path.abspath(model_path):
            print(f"ℹ️ --model 是 ONNX 文件，已忽略 --onnx-model（{onnx_model}）")
        args.onnx_model = model_path
    elif suffix in _TORCH_SUFFIXES:
        auto = "onnx" if onnx_model else "torch"
    elif onnx_model:
        auto = "onnx"
    else:
        auto = "torch"

    backend = auto if explicit == "auto" else explicit
    if explicit != "auto" and explicit != auto:
        print(f"⚠️ --backend {explicit} 与 --model 后缀（{suffix or '无'}）不一致，按 --backend 执行")
    if backend == "torch" and suffix in _ONNX_SUFFIXES:
        raise SystemExit(f"❌ --backend torch 无法加载 ONNX 文件（{Path(model_path).name}）；"
                         f"去掉 --backend（默认按后缀自动选）或改用 --backend onnx")
    if backend == "onnx" and not getattr(args, "onnx_model", None) and suffix in _ONNX_SUFFIXES:
        args.onnx_model = model_path
    print(f"🧭 推理后端: {backend}（"
          + ("--backend 指定" if explicit != "auto" else f"按 --model 后缀 {suffix or '无'} 自动选择")
          + "）")
    return backend


def main():
    args = parse_args()
    args.backend = _resolve_backend(args)

    if str(args.backend) == "onnx":
        # ONNX 后端不需要 torch/cuda；device 只用于日志
        device = "cpu" if not str(args.device).isdigit() else f"cuda:{args.device}"
    else:
        _require_torch()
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
    print(f"🏓 PingPong Video Inference [RTMDet-Ins / {args.backend}] "
          f"[Platform: {platform.system()}]")
    print("=" * 60)
    if str(args.backend) == "torch" and device != "cpu":
        try:
            dev_idx = int(args.device) if args.device.isdigit() else 0
            print(f"GPU: {torch.cuda.get_device_name(dev_idx)}")
        except Exception:
            pass

    t0 = time.time()
    if str(args.backend) == "onnx":
        if args.half:
            print("ℹ️ --half 对 onnx 后端无效（导出模型已是 fp16 权重）")
        base = _load_onnx(None, args, device)
        if args.classes:
            class_names = [s.strip() for s in args.classes.split(",") if s.strip()]
        else:
            class_names = list(_DEFAULT_CLASS_NAMES)
        ctx = build_context(None, class_names, base["imgsz"], False, device, args)
        ctx.update(base)
    else:
        model, class_names, imgsz, want_half = load_rtmdet_model(args, device)
        ctx = build_context(model, class_names, imgsz, want_half, device, args)
        ctx["backend"] = "torch"
    print(f"[BENCHMARK] model_loaded time={time.time() - t0:.1f}s")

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
        print("\n" + "=" * 70)
        print("💡 以上只是逐帧推理。要高光剪辑/特效渲染，两种方式：")
        print("   ① 逐个视频执行上面打印的 run_pipeline_rtmdet.py 命令（--skip-inference，复用已有 jsonl）")
        print("   ② 一条命令重跑（推理 + 渲染一条龙，支持目录）：")
        print(f"      conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py "
              f"--video \"{args.video}\" --model \"{args.model}\"")
        print("=" * 70)
    else:
        if not args.video:
            print("❌ 需指定 --video (视频文件或目录) / --video-list-file")
            _exit(1)
        ok, _ = process_one_video(args.video, args, ctx)
        _exit(0 if ok else 1)


if __name__ == "__main__":
    main()
