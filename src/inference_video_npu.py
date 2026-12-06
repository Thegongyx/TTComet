#!/usr/bin/env python3
"""
PingPong Video Inference — ONNX Runtime (NPU 优先) 版
=====================================================
与 `src/inference_video.py` 输出**完全一致**的 `raw_detections.jsonl`, 但把推理后端
从 torch/ultralytics 换成 onnxruntime, 目的是能吃到 AMD XDNA NPU (VitisAI EP):

    {"frame", "timestamp", "counts", "ball_pos",
     "detections": [{"class", "confidence", "bbox", "polygon"}]}

EP 优先级 (--ep auto 时依次尝试, 失败自动降级):
    1. VitisAIExecutionProvider  → AMD XDNA NPU (需要 AMD Ryzen AI 软件栈 + INT8 量化模型)
    2. DmlExecutionProvider      → 集显 / 独显 (onnxruntime-directml, fp16 最快)
    3. CUDAExecutionProvider     → NVIDIA GPU
    4. CPUExecutionProvider      → 兜底

用法:
    # 先看环境: 有没有 NPU EP / vaip_config / 模型 dtype
    python src/inference_video_npu.py --probe

    # 跑一整个视频 (EP 自动选择)
    python src/inference_video_npu.py --video Videos/match.mp4

    # 强制走 NPU; 只想先验证速度可加 --max-frames 200 --no-detection-video
    python src/inference_video_npu.py --video Videos/match.mp4 `
        --ep npu --model models/n960n_fp16_nonms.onnx `
        --max-frames 200 --no-detection-video

NPU 注意事项 (重要):
  - VitisAI EP 只吃 **INT8 (新版也支持 BF16) 的静态 shape 模型**, 现成的 fp16 导出
    (`models/*_fp16_nonms.onnx`) 在 NPU 上多半整图回退 CPU 或直接建 session 失败。
    要真跑 NPU, 得先用 INT8 量化模型 (见 `src/quantize_onnx_int8.py`)。
  - NPU 侧 batch 固定 1, 本脚本本来就是逐帧 (batch=1) 推理。
  - 首次建 session 会把计算图编译成 NPU 微码 (约 25~40 s), 编译结果缓存到
    `tmp/npu_cache/` (--npu-cache-dir 可改, --no-npu-cache 可关)。
  - 模型是「稠密输出」(导出时没带 --nms), NMS 在本脚本里用 numpy 做,
    这样才能按类别设不同 conf 阈值。

================================================================================
NPU 实测结论 (2026-12-06, Ryzen AI Max / gfx1151 / XDNA2 "aie2p_4x8")
================================================================================
结论先说: **NPU 能跑, 结果正确, 但在这台 APU 上比 iGPU(DirectML) 慢 2~4 倍**。
NPU 适合"把 GPU 让出来 / 低功耗", 不适合当吞吐主力。

速度 (m960n, 帧/秒, 越高越好):
    DML fp16 (bench)            47.4
    DML fp32 @960                23.0
    NPU int8 @640 (s8)           11.9    ← NPU 最佳, 精度几乎无损
    CPU int8 @640                 8.3
    CPU fp32 @640                 7.3
    NPU int8 @960 (s8)            5.4
    CPU int8 @960                 4.6
    CPU fp32 @960                 3.3
    NPU n960n@640 (s8)           39.9    ← 但 racket 只 4/16, 不可用

为什么 NPU 慢 (实测分区统计, 不是"没接管"):
    [Vitis AI EP] No. of Operators : CPU 147 · NPU 1322   ← 90% 算子在 NPU
    Total device subgraph 3, DPU subgraph 1
    PDI Swap times: 216                                   ← 每帧重配置 AIE 阵列 216 次
  瓶颈是 **PDI swap**(overlay 装不下整网权重), 与算力无关。模型越大 swap 越多:
  n960n(2.4M) 39.9 帧/秒 vs m960n(26M) 11.9 帧/秒。

可用配方 (由 `src/quantize_onnx_int8.py` 生成):
    --recipe npu --activation-type int8 --format qdq --rewrite-split
  产物: `models/m960n_int8_npu_s8.onnx`(960) / `models/m960n_int8_npu_640_s8.onnx`(640)。
  精度对拍 (CPU, 16 帧): 640 版几乎无损 (检出 103→103, 球 16/16, 球桌框差 0.6 px);
  960 版球 7/8, 球桌框差 1.6 px。端到端 NPU vs CPU 同类检出完全一致。

踩过的坑 (照抄结论, 别重走):
  1. Windows ML 的 EP 注册路径 (windowsml[with-ort] + ort.register_execution_provider_library)
     是**死的**: EP 会出现在 available_providers, 但一个节点都不接管, 日志固定报
     `Init provider bridge failed`。只能用 AMD 公开索引的 `onnxruntime-vitisai`。
  2. 那套 AMD 轮子**要求 numpy 1.x** (本机 numpy 2.2.6 → `ImportError: import numpy failed`),
     所以 NPU 必须跑在独立环境里, 不能和 yolo26 (numpy 2.x) 混。缺依赖时本脚本仍可
     在 CPU/DML 下工作, `--probe` 会打印真实可用 EP。
  3. **u8 激活的 QDQ 在 NPU 上数值错误**: table 0.96→0.00、player 0.96→0.53,
     而 ball/racket/net 正常。而且**只在 letterbox 输入下暴露**——把 1080p 直接
     拉伸成 960×960 反而看起来正常, 非常容易误判。改用 **s8(int8) 激活**才对。
  4. 对称 u8 激活会让 NPU 输出全 0。
  5. `--format qoperator`(QLinearConv) 结果"正确"是因为 **EP 根本不接管**
     (session 0.7 s 无编译, 速度=CPU), 不是修好了。
  6. 全图量化会把 output0 里 box(像素 0~962) 和 score(0~1) 共用一个 INT8 scale,
     score 全被舍成 0 → 必须让 head (`/model.23/`) 整体留 fp32 (`--recipe npu`)。
  7. 多输出 `Split` 会让 Vitis AI 编译器**进程级 abort**(`Check failed: outputs.size() == 1`),
     必须 `--rewrite-split` 换成 `Slice` (数值 Δ=0.0)。
  8. Quark XINT8(2 的幂对称) 精度太差 (球 0/8 命中); `--quark-nhwc` 还会因节点改名前缀
     失配把 head 也量化掉 (score 归零)。
  9. NPU 编译缓存开关不影响数值 (已 A/B 验证); 缓存只是省编译时间。

环境重建 (若以后要再跑 NPU; 本次已验证后已按用户要求删除):
    python -m venv .venv-vitisai
    .venv-vitisai\\Scripts\\python -m pip install "numpy==1.26.4" opencv-python-headless==4.10.0.84
    .venv-vitisai\\Scripts\\python -m pip install --no-deps ^
        --index-url https://pypi.amd.com/simple --extra-index-url https://pypi.org/simple onnxruntime-vitisai
    # 再装 voe / 依赖 (pip 会从 AMD 索引解析): voe 1.7.0 等
    .venv-vitisai\\Scripts\\python src\\inference_video_npu.py --probe

与 ultralytics 版的差异 (只影响可视化, 不影响 jsonl):
  - 逐帧推理 (batch=1), 不做多线程预处理/后处理流水线 —— NPU 上是顺序执行,
    多线程只会增加同步开销; DML/CPU 上比 v8 版慢一些, 这是有意的取舍。
  - 可视化视频里的 mask 叠加按 polygon 外的语义一致 (table/net 半透明色块)。
"""

import os
import sys
import json
import time
import glob
import shutil
import argparse
import platform
import statistics
import subprocess
from datetime import datetime
from dataclasses import dataclass, field

import cv2
import numpy as np

# 限制 OpenCV 线程数, 与 v8 版保持一致 (避免和 onnxruntime 抢核)
try:
    cv2.setNumThreads(2)
except Exception:
    pass

try:
    import onnxruntime as ort
except ImportError:
    print("❌ 缺少 onnxruntime。请在 yolo26 环境装一个: "
          "pip install onnxruntime (CPU) / onnxruntime-directml (DML) / "
          "Ryzen AI 安装包自带的 onnxruntime (VitisAI NPU)")
    raise

_IS_WINDOWS = (platform.system() == "Windows")
_SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if _IS_WINDOWS else 0

# ==================== 类别配置 (与 inference_video.py 对齐) ====================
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
POLYGON_NEEDED = {"table", "net"}

# 模型 onnx 元数据缺失时的兜底类别表 (与 webui/app/onnx_engine.py 一致)
DEFAULT_CLASS_NAMES = {
    0: "乒乓球", 1: "其他比赛球", 2: "球员", 3: "球拍", 4: "球桌", 5: "球网",
}

# ==================== EP 名称 ====================
EP_NPU = "VitisAIExecutionProvider"
EP_DML = "DmlExecutionProvider"
EP_CUDA = "CUDAExecutionProvider"
EP_CPU = "CPUExecutionProvider"
EP_KIND_TO_ORT = {"npu": EP_NPU, "dml": EP_DML, "cuda": EP_CUDA, "cpu": EP_CPU}
EP_KIND_LABEL = {"npu": "NPU (XDNA/VitisAI)", "dml": "GPU (DirectML)",
                 "cuda": "GPU (CUDA)", "cpu": "CPU"}


# ==================== CLI ====================
def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _default_model():
    """根目录 models/ 下的 ONNX; 找不到就退到 webui/models/。"""
    root = _repo_root()
    for p in (os.path.join(root, "models", "m960n_fp16_nonms.onnx"),
              os.path.join(root, "webui", "models", "m960n_fp16_nonms.onnx")):
        if os.path.exists(p):
            return p
    return os.path.join(root, "models", "m960n_fp16_nonms.onnx")


def _default_video():
    if _IS_WINDOWS:
        return os.path.join(os.path.expanduser("~"), "Videos", "VID_20260429_220054.mp4")
    return "/home/gongy/Videos/VID_20260429_220054.mp4"


def parse_args():
    p = argparse.ArgumentParser(
        description="PingPong Video Inference — ONNX Runtime / NPU (VitisAI) 优先",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="--ep auto 依次尝试 NPU → DirectML → CUDA → CPU, 用 --probe 先看环境。")
    p.add_argument("--video", "-v", type=str, default=_default_video())
    p.add_argument("--model", "-m", type=str, default=_default_model(),
                   help="ONNX 模型路径 (默认 models/m960n_fp16_nonms.onnx); "
                        "要走 NPU 请指向 INT8 量化后的 onnx")
    p.add_argument("--output", "-o", type=str, default=os.path.join(".", "inference_output"),
                   help="输出目录, 默认 ./inference_output")

    # ---- 执行设备 ----
    p.add_argument("--ep", type=str, default="auto",
                   choices=["auto", "npu", "dml", "cuda", "cpu"],
                   help="推理后端: auto(默认, NPU→DML→CUDA→CPU 依次降级) / npu / dml / cuda / cpu")
    p.add_argument("--vaip-config", type=str, default=None,
                   help="VitisAI EP 的 vaip_config.json 路径 (默认自动在 Ryzen AI 安装目录里找)")
    p.add_argument("--npu-cache-dir", type=str, default=os.path.join("tmp", "npu_cache"),
                   help="NPU 编译产物缓存目录, 默认 tmp/npu_cache")
    p.add_argument("--no-npu-cache", action="store_true", help="关闭 NPU 编译缓存 (会每次重新编译)")
    p.add_argument("--no-winml", action="store_true",
                   help="不用 Windows ML 的 EP catalog 注册 NPU EP (只认 ORT 自带 providers)")
    p.add_argument("--probe", action="store_true", help="只打印环境探测结果后退出")

    # ---- 检测参数 (与 inference_video.py 对齐) ----
    p.add_argument("--conf", type=float, default=0.30, help="未知类别/兜底阈值")
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--conf-ball", type=float, default=0.10)
    p.add_argument("--conf-player", type=float, default=None)
    p.add_argument("--conf-racket", type=float, default=None)
    p.add_argument("--conf-table", type=float, default=None)
    p.add_argument("--conf-net", type=float, default=None)
    p.add_argument("--imgsz", type=int, default=0,
                   help="0 = 用模型里的静态尺寸 (推荐); 指定值仅在当前模型是动态 shape 时生效")
    p.add_argument("--no-polygon", action="store_true", help="不输出 table/net 的 polygon")

    # ---- 输出/可视化 ----
    p.add_argument("--no-detection-video", action="store_true",
                   help="不生成 pingpong_detection.mp4 (只出 raw_detections.jsonl)")
    p.add_argument("--out-width", type=int, default=640)
    p.add_argument("--writer-backend", type=str, default="ffmpeg",
                   choices=["ffmpeg", "opencv"])
    p.add_argument("--encoder", type=str, default="auto",
                   choices=["auto", "libx264", "h264_amf", "hevc_amf", "av1_amf"])
    p.add_argument("--amf-quality", type=str, default="quality",
                   choices=["speed", "balanced", "quality"])
    p.add_argument("--amf-qp", type=int, default=20)

    # ---- VFR→CFR (与 inference_video.py 同一套判定/转换) ----
    p.add_argument("--remove-cfr", action="store_true", help="转换完的 video_cfr.mp4 用后删除")
    p.add_argument("--cfr-highlights", type=float, default=10.0)
    p.add_argument("--cfr-contrast", type=float, default=10.0)
    p.add_argument("--cfr-saturation", type=float, default=6.0)

    # ---- 调试 ----
    p.add_argument("--max-frames", type=int, default=0, help="只跑前 N 帧 (0=全片), 用于测速")
    return p.parse_args()


# ==================== VFR -> CFR (与 inference_video.py 保持同一口径) ====================
_VFR_GAP_BIG_RATIO = 1.6
_VFR_GAP_SMALL_RATIO = 0.6
_VFR_MIN_GAPS = 8


def is_variable_frame_rate(video_path):
    """新老两套判定都为 CFR 才判 CFR (任一判 VFR 即转)。"""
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
                                check=True, timeout=30, creationflags=_SUBPROC_FLAGS)
        r_fps = avg_fps = None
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
    """全片 packet pts 排序后统计帧间隔: 单点离群或分段漂移 → VFR。"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "packet=pts_time", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=120, creationflags=_SUBPROC_FLAGS)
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
            capture_output=True, text=True, timeout=15, creationflags=_SUBPROC_FLAGS)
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
    print(f"  Converting VFR to CFR @ {target_fps} fps "
          f"(audio: {'yes' if has_audio else 'no'}) ...")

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

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-fflags", "+genpts",
        "-i", video_path,
        "-vf", vf_chain,
        "-vsync", "cfr",
        "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-video_track_timescale", "90000",
    ]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-async", "1"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", output_path]
    subprocess.run(cmd, check=True, timeout=3600, creationflags=_SUBPROC_FLAGS)
    return output_path


# ==================== ffmpeg 可视化视频写入器 ====================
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
    has = {k: (k in out) for k in ("h264_amf", "hevc_amf", "av1_amf")}
    if prefer in has and has[prefer]:
        enc = prefer
    elif has["h264_amf"]:
        enc = "h264_amf"
    elif has["hevc_amf"]:
        enc = "hevc_amf"
    elif has["av1_amf"]:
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
                enc_args = [
                    "-c:v", enc, "-usage", "transcoding", "-quality", amf_quality,
                    "-rc", "cqp", "-qp_i", str(qp), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-video_track_timescale", "90000",
                    out_path,
                ]
            else:
                enc_args = [
                    "-c:v", enc, "-usage", "transcoding", "-quality", amf_quality,
                    "-rc", "cqp", "-qp_i", str(qp), "-qp_p", str(min(51, qp + 2)),
                    "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-video_track_timescale", "90000", out_path,
                ]
            cmd = input_args + enc_args
        else:
            cmd = input_args + [
                "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "0",
                "-movflags", "+faststart", "-video_track_timescale", "90000",
                out_path,
            ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=0,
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
            self.proc.wait(timeout=300)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


# ==================== 环境探测 (NPU / EP / vaip_config) ====================
def _npu_device_names():
    """列 WMI 里的 NPU 设备名 (只在 --probe 时调用, 有子进程开销)。"""
    if not _IS_WINDOWS:
        return []
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_PnPEntity | "
             "Where-Object { $_.Name -match 'NPU|Neural|XDNA' }).Name"],
            capture_output=True, text=True, timeout=25,
            creationflags=_SUBPROC_FLAGS)
        return [x.strip() for x in (r.stdout or "").splitlines() if x.strip()]
    except Exception:
        return []


def _winml_ep_catalog(ensure_ready=False):
    """列出 Windows ML 的 EP catalog (VitisAI 等), 返回 [(name, state, path)]。

    state: 0=Ready, 1=NotReady, 2=NotPresent (EpReadyState)
    ensure_ready=True 时会触发按需安装/下载 (可能需要联网, 首次较慢)。
    """
    try:
        from windowsml import EpCatalog
    except ImportError:
        return None, "未安装 windowsml 包 (pip install windowsml)"
    rows = []
    try:
        with EpCatalog() as cat:
            for ep in cat.find_all_providers():
                name = ep.name
                state = int(ep.ready_state)
                if ensure_ready and state != 0 and "vitis" in name.lower():
                    try:
                        ep.ensure_ready()
                        state = int(ep.ready_state)
                    except Exception as e:
                        rows.append((name, f"ensure_ready 失败: {e}", None))
                        continue
                try:
                    path = ep.library_path if state == 0 else None
                except Exception:
                    path = None
                rows.append((name, state, path))
    except Exception as e:
        return None, f"EpCatalog 失败: {type(e).__name__}: {e}"
    return rows, None


def register_winml_npu_ep(ensure_ready=True, log=print):
    """用 Windows ML 的 EP catalog 把 AMD VitisAI (NPU) EP 注册进当前 ORT 进程。

    ⚠️ 实测结论：**这条路径在本机是死的**（保留代码仅作参考）。
    注册后 `get_available_providers()` 里确实会出现 VitisAIExecutionProvider，
    但 EP 一个节点都不接管（连 3 KB 的极简 INT8 卷积模型也是 0），每次 import
    onnxruntime 都会报 `Init provider bridge failed`；预加载
    `Microsoft.Windows.AI.MachineLearning.dll`、`set_provider_selection_policy(PREFER_NPU)`
    都无效（policy 只能选到 DML）。
    真正可用的是 AMD 公开索引的 `onnxruntime-vitisai`（EP 直接编进 ORT），
    那种情况下 `available_providers` 一开始就包含 VitisAI，不会走到这里。
    """
    if EP_NPU in ort.get_available_providers():
        return EP_NPU, "已内置"
    rows, err = _winml_ep_catalog(ensure_ready=ensure_ready)
    if rows is None:
        return None, err
    hits = [r for r in rows if "vitis" in str(r[0]).lower()]
    if not hits:
        return None, f"WinML EP catalog 里没有 VitisAI (现有: {[r[0] for r in rows]})"
    name, state, path = hits[0]
    if state != 0 or not path:
        return None, f"{name} 未就绪 (state={state})"
    try:
        ort.register_execution_provider_library(name, path)
    except Exception as e:
        return None, f"register_execution_provider_library 失败: {type(e).__name__}: {e}"
    if name not in ort.get_available_providers():
        return None, f"注册后 available_providers 里仍没有 {name}"
    log(f"🔗 已通过 Windows ML 注册 NPU EP: {name} ← {path}")
    return name, path


def _find_vaip_config(explicit=None):
    """在 Ryzen AI 安装目录里找 vaip_config.json。"""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    for var in ("RYZEN_AI_INSTALLATION_PATH", "RYZENAI_INSTALLATION_PATH",
                "VAIP_CONFIG", "XLNX_VART_FIRMWARE"):
        p = os.environ.get(var)
        if not p:
            continue
        if os.path.isfile(p) and p.lower().endswith(".json"):
            return p
        for cand in glob.glob(os.path.join(p, "**", "vaip_config.json"), recursive=True):
            return cand
    roots = [os.environ.get(k) for k in
             ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA")]
    for root in [r for r in roots if r]:
        for d in ("RyzenAI*", "AMD" + os.sep + "*Ryzen*"):
            for base in glob.glob(os.path.join(root, d)):
                for cand in glob.glob(os.path.join(base, "**", "vaip_config.json"),
                                      recursive=True):
                    return cand
    return None


def _available_ep_kinds():
    avail = ort.get_available_providers()
    kinds = [k for k, ep in EP_KIND_TO_ORT.items() if ep in avail]
    return kinds, avail


def _model_looks_quantized(model_path):
    """粗判模型是否做过量化 (有 QDQ / vai 融合算子)。判断不了时返回 None。

    VitisAI EP 吃的是 INT8 模型, 但量化模型的 I/O 通常仍是 float32 (图内
    QuantizeLinear 起头), 所以不能只看 input type。
    """
    try:
        import onnx
    except ImportError:
        return None
    try:
        m = onnx.load(model_path, load_external_data=False)
    except Exception:
        return None
    ops = {n.op_type for n in m.graph.node}
    q_ops = {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
             "QLinearConv", "QLinearMatMul"}
    if ops & q_ops:
        return True
    # vai_q_onnx 会把算子融合成自定义域算子 (ai.onnx.contrib / com.amd.*)
    for n in m.graph.node:
        dom = n.domain or ""
        if dom and "amd" in dom.lower() or dom in ("ai.onnx.contrib",):
            return True
    return False


def _resolve_ep_order(requested):
    """返回候选 EP kind 顺序 (未安装的直接跳过)。"""
    kinds, avail = _available_ep_kinds()
    if requested == "cpu":
        return ["cpu"], avail
    if requested == "auto":
        order = [k for k in ("npu", "dml", "cuda", "cpu") if k in kinds]
    else:
        # 显式指定: 先试它, 失败再按 auto 的顺序降级
        order = [requested] + [k for k in ("npu", "dml", "cuda", "cpu")
                               if k in kinds and k != requested]
    if "cpu" not in order:
        order.append("cpu")
    return order, avail


# ==================== 检测器 ====================
@dataclass
class DetectorConfig:
    imgsz: int = 0                       # 0 = 用模型静态尺寸
    iou: float = 0.45
    max_det: int = 300
    conf_ball: float | None = 0.10
    conf_player: float | None = None
    conf_racket: float | None = None
    conf_table: float | None = None
    conf_net: float | None = None
    conf_default: float = 0.30
    default_conf: dict = field(default_factory=lambda: {
        "pingpangball": 0.25, "otherball": 0.40, "player": 0.40,
        "racket": 0.30, "table": 0.30, "net": 0.30,
    })
    want_polygon: bool = True
    polygon_thr: float = 0.5
    ep: str = "auto"
    vaip_config: str | None = None
    npu_cache_dir: str = os.path.join("tmp", "npu_cache")
    npu_cache: bool = True
    winml: bool = True                   # 允许用 Windows ML 的 EP catalog 注册 NPU EP


class OnnxDetector:
    """YOLO26-seg 的 onnxruntime 实现 (NPU/DML/CUDA/CPU), 输出与 v8 版同 schema。"""

    def __init__(self, model_path: str, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX 模型不存在: {model_path}")

        self.sess = None
        self.ep_kind = None
        self.ep_source = "builtin"   # builtin | winml
        self.providers_used = []
        self.notes = []           # 降级/告警, 由 main 打印
        self.quantized = _model_looks_quantized(model_path)

        # 没装 Ryzen AI 栈时, 走 Windows ML 的 EP catalog 把 NPU EP 注进 ORT
        if self.cfg.winml and EP_NPU not in ort.get_available_providers() \
           and self.cfg.ep in ("auto", "npu"):
            name, detail = register_winml_npu_ep(ensure_ready=True, log=lambda *_: None)
            if name:
                self.notes.append(f"NPU EP 由 Windows ML 注册: {EP_NPU}")
                self.ep_source = "winml"
            else:
                self.notes.append(f"Windows ML 没提供 NPU EP: {detail}")

        self._create_session()

        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_type = inp.type                       # 例: 'tensor(float16)'
        self.input_dtype = (np.float16 if "float16" in self.input_type
                            else np.uint8 if "uint8" in self.input_type
                            else np.float32)
        self.input_dynamic = any(not isinstance(d, int) for d in inp.shape)
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        if len(shape) != 4:
            raise ValueError(f"模型输入不是 4 维: {inp.shape}")
        # 布局: [1,3,H,W]=NCHW, [1,H,W,3]=NHWC (Quark 转成 NPU 原生布局时会出现)
        self.layout = "nhwc" if shape[3] == 3 and shape[1] != 3 else "nchw"
        if self.layout == "nhwc" and shape[3] != 3:
            raise ValueError(f"无法判断输入布局: {inp.shape}")
        self.batch = shape[0]
        if self.batch != 1:
            raise ValueError(f"模型 batch={self.batch}, 本脚本只支持 batch=1 "
                             f"(请用 --batch 1 重新导出)")
        self.imgsz = int(shape[1] if self.layout == "nhwc" else shape[2])
        if self.cfg.imgsz and self.cfg.imgsz != self.imgsz:
            if self.input_dynamic:
                self.imgsz = int(self.cfg.imgsz)
            else:
                self.notes.append(
                    f"--imgsz {self.cfg.imgsz} 被忽略: 模型是静态 {self.imgsz}")
        self.cfg.imgsz = self.imgsz

        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.raw_names = self._load_class_names()
        self.logic_names = {}
        for cid, name in self.raw_names.items():
            key = str(name).lower().strip()
            self.logic_names[cid] = _ALIAS_LOOKUP.get(key, (name, None))[0]
        self._thr_table = self._threshold_table()
        self.proto_index = self._find_proto_output()

        # NPU 相关提示
        if self.ep_kind == "npu":
            if self.quantized is False:
                self.notes.append(
                    "当前 onnx 里没有量化算子: VitisAI EP 只支持 INT8 量化模型, "
                    "本次整图回退 CPU, 速度会比 DirectML 慢很多。"
                    "请用 AMD Quark / Vitis AI Quantizer 量化成 INT8 再跑。")
            elif EP_NPU not in self.providers_used:
                self.notes.append(
                    "VitisAI EP 已注册但没有接管任何节点 (实际仍在 CPU 上跑): "
                    "可能是算子不被支持, 或模型量化方式不被接受")
            if self.input_dynamic:
                self.notes.append("模型输入是动态 shape, VitisAI EP 通常要求静态 shape。")

    # ---------------- session ----------------
    def _provider_attempts(self, kind, avail):
        """返回 [(providers, provider_options, 说明)]。"""
        if kind == "npu":
            cfg_file = _find_vaip_config(self.cfg.vaip_config)
            if not cfg_file and self.ep_source != "winml":
                self.notes.append(
                    "未找到 vaip_config.json (Ryzen AI 软件栈安装目录), "
                    "可用 --vaip-config 指定")
            opts = []
            if cfg_file:
                opts.append(("config_file", cfg_file))
            # Windows ML 的 EP 自己管编译缓存, 传这些选项可能不被识别
            if self.cfg.npu_cache and self.ep_source != "winml":
                os.makedirs(self.cfg.npu_cache_dir, exist_ok=True)
                opts += [("cache_key", os.path.splitext(
                    os.path.basename(self.model_path))[0]),
                    ("cache_dir", os.path.abspath(self.cfg.npu_cache_dir)),
                    ("enable_cache", "1")]
            attempts = []
            if opts:
                attempts.append(([EP_NPU, EP_CPU],
                                 [dict(opts), {}],
                                 "VitisAI + 缓存/配置"))
            attempts.append(([EP_NPU, EP_CPU], [{}, {}], "VitisAI 仅默认选项"))
            return attempts
        if kind == "dml":
            return [([EP_DML, EP_CPU], [{}, {}], "DirectML")]
        if kind == "cuda":
            return [([EP_CUDA, EP_CPU], [{}, {}], "CUDA")]
        return [([EP_CPU], [{}], "CPU")]

    def _create_session(self):
        order, avail = _resolve_ep_order(self.cfg.ep)
        # auto 模式下, NPU EP 只在「模型是量化模型」时才优先:
        # VitisAI 只接管量化子图, 非量化模型会整图回退 CPU (比 DirectML 慢很多)
        # 补充(实测): 量化模型也必须用 s8(int8) 激活的 QDQ; u8 激活在 NPU 上数值错误,
        # 见文件头 "NPU 实测结论" 第 3/4 条。量化配方: quantize_onnx_int8.py
        #   --recipe npu --activation-type int8 --format qdq --rewrite-split
        if self.cfg.ep == "auto" and "npu" in order and self.quantized is False:
            order = [k for k in order if k != "npu"]
            self.notes.append(
                "auto: NPU EP 可用, 但模型不是 INT8 量化模型 → 本次不走 NPU"
                "(VitisAI 只接管量化子图, 非量化模型会整图回退 CPU); "
                "要上 NPU 请用 AMD Quark 量化成 INT8")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3

        errors = []
        for kind in order:
            if EP_KIND_TO_ORT[kind] not in avail:
                errors.append((kind, f"{EP_KIND_LABEL[kind]}: 未安装 "
                                     f"({EP_KIND_TO_ORT[kind]} 不在 available_providers)"))
                continue
            for providers, popts, desc in self._provider_attempts(kind, avail):
                t0 = time.perf_counter()
                try:
                    self.sess = ort.InferenceSession(
                        self.model_path, so, providers=providers,
                        provider_options=popts)
                    self.ep_kind = kind
                    self.providers_used = self.sess.get_providers()
                    self.load_ms = (time.perf_counter() - t0) * 1000
                    if kind != self.cfg.ep and self.cfg.ep != "auto":
                        reasons = [m for k, m in errors if k == self.cfg.ep]
                        self.notes.append(
                            f"--ep {self.cfg.ep} 不可用 ({'; '.join(reasons[:2]) or '未安装'}), "
                            f"已降级到 {EP_KIND_LABEL[kind]}")
                    elif kind != order[0]:
                        reasons = [m for k, m in errors if k == order[0]]
                        self.notes.append(
                            f"首选 {EP_KIND_LABEL[order[0]]} 不可用 "
                            f"({'; '.join(reasons[:2]) or '未安装'}), "
                            f"已降级到 {EP_KIND_LABEL[kind]}")
                    return
                except Exception as e:
                    msg = str(e).strip().splitlines()[0][:300] if str(e) else repr(e)
                    errors.append((kind, f"{EP_KIND_LABEL[kind]} ({desc}): {msg}"))
                    continue
        detail = "\n  - ".join(m for _k, m in errors) if errors else "(无可用 EP)"
        raise RuntimeError("创建 onnxruntime session 全部失败:\n  - " + detail)

    # ---------------- 类别 ----------------
    def _load_class_names(self):
        try:
            meta = self.sess.get_modelmeta().custom_metadata_map or {}
            raw = meta.get("names")
            if raw:
                import ast
                d = ast.literal_eval(raw)
                return {int(k): str(v) for k, v in d.items()}
        except Exception:
            pass
        return dict(DEFAULT_CLASS_NAMES)

    def _threshold_table(self):
        explicit = {
            "pingpangball": self.cfg.conf_ball,
            "player": self.cfg.conf_player,
            "racket": self.cfg.conf_racket,
            "table": self.cfg.conf_table,
            "net": self.cfg.conf_net,
        }
        table = {}
        for cid, logic in self.logic_names.items():
            t = explicit.get(logic)
            if t is None:
                t = self.cfg.default_conf.get(logic, self.cfg.conf_default)
            table[int(cid)] = float(t)
        return table

    def _find_proto_output(self):
        """找 mask proto 输出 (4 维那个); 找不到返回 None。"""
        for i, o in enumerate(self.sess.get_outputs()):
            shape = o.shape
            if len(shape) == 4:
                return i
        return None

    # ---------------- 预处理 ----------------
    def preprocess(self, frame):
        """letterbox 到 (imgsz, imgsz) → NCHW 或 NHWC blob。

        ⚠️ 必须保持 letterbox（保持比例 + 114 填充），不要图省事直接拉伸成方形：
        NPU 上 u8 激活的 QDQ 模型在拉伸输入下"看起来正常"，只有 letterbox 输入
        才暴露数值错误（table 0.96→0.00、player 0.96→0.53）。用 letterbox 才能
        和 `inference_video.py` / webui 的口径一致，也是唯一可靠的验收方式。
        """
        h, w = frame.shape[:2]
        size = self.imgsz
        scale = min(size / h, size / w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        if nw == size and nh == size:
            canvas = frame
            pad_x = pad_y = 0
        else:
            canvas = np.full((size, size, 3), 114, dtype=np.uint8)
            pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
            canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
                frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        if self.layout == "nhwc":
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            if self.input_dtype == np.uint8:
                blob = rgb[None, ...].astype(np.uint8)
            else:
                blob = (rgb.astype(np.float32) / 255.0)[None, ...]
                if self.input_dtype == np.float16:
                    blob = blob.astype(np.float16)
            return blob, scale, pad_x, pad_y

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (size, size),
                                     swapRB=True, crop=False, ddepth=cv2.CV_32F)
        if self.input_dtype == np.float16:
            blob = blob.astype(np.float16)
        elif self.input_dtype == np.uint8:
            # 极端情况: 模型直接吃 uint8 输入 (少见, 通常是 float + 图内量化)
            blob = np.clip(blob * 255.0, 0, 255).astype(np.uint8)
        return blob, scale, pad_x, pad_y

    # ---------------- 推理 ----------------
    def infer(self, tensor):
        outs = self.sess.run(self.out_names, {self.input_name: tensor})
        return outs

    # ---------------- 后处理 ----------------
    @staticmethod
    def _nms(boxes, scores, iou_thr):
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
            order = rest[iou <= iou_thr]
        return keep

    def _mask_to_polygon(self, coef, proto_flat, proto_hw, box,
                         scale, pad_x, pad_y, frame_w, frame_h):
        """mask 系数 + proto → 轮廓 (letterbox 空间 → 原图坐标)。"""
        mh, mw = proto_hw
        z = coef.astype(np.float32) @ proto_flat
        m = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        m = m.reshape(mh, mw)

        size = self.imgsz
        sx, sy = mw / size, mh / size
        x1 = int(max(0, np.floor(box[0]) - 1))
        y1 = int(max(0, np.floor(box[1]) - 1))
        x2 = int(min(size, np.ceil(box[2]) + 1))
        y2 = int(min(size, np.ceil(box[3]) + 1))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            return None
        px1 = int(max(0, np.floor(x1 * sx)))
        py1 = int(max(0, np.floor(y1 * sy)))
        px2 = int(min(mw, np.ceil(x2 * sx)))
        py2 = int(min(mh, np.ceil(y2 * sy)))
        if px2 - px1 < 2 or py2 - py1 < 2:
            return None

        crop = cv2.resize(m[py1:py2, px1:px2], (bw, bh),
                          interpolation=cv2.INTER_LINEAR)
        binary = (crop > self.cfg.polygon_thr).astype(np.uint8)
        contours = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return None
        # proto 只有 240×240, 球台远端细边容易断块; 面积达标的块全部拼接
        areas = [cv2.contourArea(c) for c in contours]
        amax = max(areas) if areas else 0.0
        thr_area = max(4.0, amax * 0.05)
        pieces = [c.reshape(-1, 2) for c, a in zip(contours, areas)
                  if a >= thr_area and len(c) >= 3]
        if not pieces:
            return None
        pts = np.concatenate(pieces).astype(np.float64)
        pts[:, 0] += x1
        pts[:, 1] += y1
        pts[:, 0] = (pts[:, 0] - pad_x) / scale
        pts[:, 1] = (pts[:, 1] - pad_y) / scale
        pts[:, 0] = np.clip(pts[:, 0], 0, frame_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, frame_h - 1)
        return np.round(pts, 1).tolist()

    def postprocess(self, outs, frame_shape, scale, pad_x, pad_y):
        """返回 (detections, counts, ball_pos)。"""
        t0 = time.perf_counter()
        frame_h, frame_w = frame_shape[:2]
        pred = np.asarray(outs[0])
        if pred.ndim == 3:
            pred = pred[0]
        pred = pred.astype(np.float32, copy=False)
        boxes_lb = pred[:, :4]
        conf = pred[:, 4]
        cls_ids = pred[:, 5].astype(np.int32)
        coefs = pred[:, 6:]

        # 1) 按类别阈值筛选
        conf64 = conf.astype(np.float64)
        thr = np.full(len(pred), np.inf, dtype=np.float64)
        for cid, t in self._thr_table.items():
            thr[cls_ids == cid] = t
        keep_idx = np.nonzero((conf64 > 0) & (conf64 >= thr))[0].tolist()

        # 2) 逐类别 NMS
        by_cls = {}
        for i in keep_idx:
            by_cls.setdefault(int(cls_ids[i]), []).append(i)
        kept = []
        for _c, idxs in by_cls.items():
            idxs_arr = np.asarray(idxs)
            sel = self._nms(boxes_lb[idxs_arr], conf[idxs_arr], self.cfg.iou)
            kept.extend(int(idxs_arr[s]) for s in sel)
        kept.sort(key=lambda i: -float(conf[i]))
        kept = kept[:self.cfg.max_det]

        # 3) proto 只在需要 polygon 且有 table/net 时才转 float32 (省 7.4MB/帧)
        need_poly = (self.cfg.want_polygon
                     and self.proto_index is not None
                     and any(self.logic_names.get(int(cls_ids[i])) in POLYGON_NEEDED
                             for i in kept))
        proto_flat = None
        proto_hw = (0, 0)
        if need_poly:
            proto = np.asarray(outs[self.proto_index])
            if proto.ndim == 4:
                proto = proto[0]
            proto_flat = proto.astype(np.float32).reshape(proto.shape[0], -1)
            proto_hw = (proto.shape[1], proto.shape[2])

        detections = []
        counts = {}
        best_ball = None
        for i in kept:
            cid = int(cls_ids[i])
            logic = self.logic_names[cid]
            counts[logic] = counts.get(logic, 0) + 1
            b = boxes_lb[i]
            x1 = float(np.clip((b[0] - pad_x) / scale, 0, frame_w - 1))
            y1 = float(np.clip((b[1] - pad_y) / scale, 0, frame_h - 1))
            x2 = float(np.clip((b[2] - pad_x) / scale, 0, frame_w - 1))
            y2 = float(np.clip((b[3] - pad_y) / scale, 0, frame_h - 1))

            polygon = None
            if proto_flat is not None and logic in POLYGON_NEEDED:
                polygon = self._mask_to_polygon(
                    coefs[i], proto_flat, proto_hw, b,
                    scale, pad_x, pad_y, frame_w, frame_h)

            det = {
                "class": logic,
                "confidence": round(float(conf[i]), 3),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "polygon": polygon,
            }
            detections.append(det)
            if logic == BALL_LOGIC_NAME:
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                if best_ball is None or det["confidence"] > best_ball[0]:
                    best_ball = (det["confidence"], (cx, cy))

        self._t_post = (time.perf_counter() - t0) * 1000
        return detections, counts, (best_ball[1] if best_ball else None)

    # ---------------- 一帧 ----------------
    def detect(self, frame, frame_idx=0, fps=30.0):
        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = self.preprocess(frame)
        t1 = time.perf_counter()
        outs = self.infer(tensor)
        t2 = time.perf_counter()
        detections, counts, ball_pos = self.postprocess(
            outs, frame.shape, scale, pad_x, pad_y)
        t3 = time.perf_counter()

        # 类别计数补齐 (与 ultralytics 版同序: 按 class_id)
        all_counts = {self.logic_names[cid]: counts.get(self.logic_names[cid], 0)
                      for cid in sorted(self.logic_names)}
        rec = {
            "frame": frame_idx,
            "timestamp": round(frame_idx / fps, 2) if fps else 0.0,
            "counts": all_counts,
            "ball_pos": [round(ball_pos[0], 1), round(ball_pos[1], 1)] if ball_pos else None,
            "detections": detections,
        }
        timing = {"pre_ms": (t1 - t0) * 1000,
                  "infer_ms": (t2 - t1) * 1000,
                  "post_ms": (t3 - t2) * 1000}
        return rec, timing


# 逻辑名 -> (逻辑名, 无) 的别名表 (与 CLASS_CONFIG_TEMPLATE 同步)
_ALIAS_LOOKUP = {}
for _logic, _cfg in CLASS_CONFIG_TEMPLATE.items():
    for _a in _cfg["aliases"]:
        _ALIAS_LOOKUP[_a.lower()] = (_logic, None)


def _draw_detections(frame, detections, colors):
    for det in detections:
        b = det["bbox"]
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        color = colors.get(det["class"], (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{det['class']} {det['confidence']:.2f}",
                    (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def _draw_polygon_fill(frame, polygon, color, alpha=0.3):
    if not polygon or len(polygon) < 3:
        return
    pts = np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)


# ==================== 视频流程 ====================
def process_video(video_path, args, det: OnnxDetector, output_dir=None):
    out_dir = output_dir or args.output
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n📹 Video: {video_path}")
    if is_variable_frame_rate(video_path):
        print("⚠️ Variable Frame Rate (VFR) detected!")
        cfr_path = os.path.join(out_dir, "video_cfr.mp4")
        video_input = convert_vfr_to_cfr(
            video_path, cfr_path,
            highlights_pct=args.cfr_highlights,
            contrast_pct=args.cfr_contrast,
            saturation_pct=args.cfr_saturation)
    else:
        print("✅ Constant Frame Rate (CFR) confirmed.")
        video_input = video_path

    cap = cv2.VideoCapture(video_input)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = args.max_frames if args.max_frames > 0 else None
    if limit:
        total_frames = min(total_frames, limit) if total_frames > 0 else limit

    out_w = args.out_width
    out_h = max(2, int(round(height * out_w / width)))
    if out_h % 2:
        out_h += 1
    sx, sy = out_w / width, out_h / height

    want_video = not args.no_detection_video
    video_out_path = os.path.join(out_dir, "pingpong_detection.mp4")
    writer = None
    if want_video:
        if args.writer_backend == "ffmpeg" and shutil.which("ffmpeg"):
            writer = FFmpegWriter(video_out_path, out_w, out_h, fps,
                                  prefer=args.encoder, amf_quality=args.amf_quality,
                                  amf_qp=args.amf_qp)
            print(f"🎬 FFmpeg pipe writer ({writer.encoder or 'libx264'}) "
                  f"@ {out_w}x{out_h} fps={fps}")
        else:
            writer = cv2.VideoWriter(video_out_path,
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (out_w, out_h))
            print(f"🎬 OpenCV writer @ {out_w}x{out_h} fps={fps}")
    else:
        print("🎬 已跳过检测可视化视频: 只产出 raw_detections.jsonl")

    raw_log_path = os.path.join(out_dir, "raw_detections.jsonl")
    log_f = open(raw_log_path, "w", encoding="utf-8")

    colors_by_logic = {logic: CLASS_CONFIG_TEMPLATE.get(logic, {})
                       .get("color", (128, 128, 128))
                       for logic in det.logic_names.values()}
    cid_by_logic = {logic: cid for cid, logic in det.logic_names.items()}
    total_counts = {cid: 0 for cid in det.logic_names}

    print(f"\n🚀 开始推理: {total_frames:,} 帧, imgsz={det.imgsz}, "
          f"EP={EP_KIND_LABEL[det.ep_kind]}, "
          f"dtype={np.dtype(det.input_dtype).name}, "
          f"polygon={'开' if det.cfg.want_polygon else '关'}")

    start = time.time()
    last_log = start
    last_idx = 0
    idx = 0
    infer_ms_sum = 0.0
    try:
        while True:
            if limit is not None and idx >= limit:
                break
            ok, frame = cap.read()
            if not ok:
                break
            rec, timing = det.detect(frame, frame_idx=idx, fps=fps)
            log_f.write(json.dumps(rec) + "\n")
            infer_ms_sum += timing["infer_ms"]

            for d in rec["detections"]:
                cid = cid_by_logic.get(d["class"])
                if cid is not None:
                    total_counts[cid] += 1

            if writer is not None:
                small = cv2.resize(frame, (out_w, out_h))
                for d in rec["detections"]:
                    if d["class"] in POLYGON_NEEDED and d["polygon"]:
                        _draw_polygon_fill(
                            small,
                            [[p[0] * sx, p[1] * sy] for p in d["polygon"]],
                            colors_by_logic[d["class"]],
                            alpha=0.3 if d["class"] == "table" else 0.4)
                scaled = [{**d, "bbox": [d["bbox"][0] * sx, d["bbox"][1] * sy,
                                         d["bbox"][2] * sx, d["bbox"][3] * sy]}
                          for d in rec["detections"]]
                _draw_detections(small, scaled, colors_by_logic)
                writer.write(small)

            idx += 1
            now = time.time()
            if now - last_log >= 2.0 and idx > 0:
                inst = (idx - last_idx) / max(now - last_log, 1e-6)
                avg_infer = infer_ms_sum / max(idx, 1)
                if total_frames > 0:
                    pct = idx / total_frames * 100
                    eta = (total_frames - idx) / max(inst, 1e-6)
                    bar_n = 30
                    filled = int(bar_n * idx / max(total_frames, 1))
                    bar = "█" * filled + "░" * (bar_n - filled)
                    print(f"  [{bar}] {pct:5.1f}%  帧 {idx:,}/{total_frames:,}  "
                          f"{inst:.1f} fps | ETA {eta:.0f}s  "
                          f"| infer {1000.0 / max(avg_infer, 1e-6):.1f} fps", flush=True)
                else:
                    print(f"  帧 {idx:,}  {inst:.1f} fps  "
                          f"| infer {1000.0 / max(avg_infer, 1e-6):.1f} fps", flush=True)
                last_log, last_idx = now, idx
    finally:
        try:
            log_f.close()
        except Exception:
            pass
        cap.release()
        if writer is not None:
            writer.release()

    if video_input != video_path and args.remove_cfr and os.path.exists(video_input):
        try:
            os.remove(video_input)
        except Exception:
            pass

    elapsed = time.time() - start
    avg_fps = idx / max(elapsed, 1e-6)
    avg_infer = infer_ms_sum / max(idx, 1)
    print(f"\n⏱️  Total: {elapsed:.1f}s | Avg: {avg_fps:.2f} fps "
          f"({idx:,} frames) | infer {1000.0 / max(avg_infer, 1e-6):.1f} fps "
          f"({avg_infer:.0f} ms/帧)")
    print(f"🔍 检测统计: 总检测数={sum(total_counts.values())}")
    for cid, c in total_counts.items():
        if c > 0:
            print(f"    {det.logic_names[cid]}: {c}")
    print(f"📄 raw_detections.jsonl: {raw_log_path}")
    if writer is not None:
        print(f"🎬 pingpong_detection.mp4: {video_out_path}")
    return True, raw_log_path


# ==================== 主流程 ====================
def _print_probe(args):
    print("=" * 64)
    print("🏓 PingPong ONNX 推理环境探测")
    print("=" * 64)
    print(f"platform      : {platform.system()} {platform.release()}")
    print(f"python        : {sys.version.split()[0]}  ({sys.executable})")
    print(f"onnxruntime   : {ort.__version__}")
    print(f"available EP  : {ort.get_available_providers()}  (注册前)")
    npu_devs = _npu_device_names()
    print(f"NPU device    : {npu_devs if npu_devs else '未检测到 (NPU 驱动/硬件?)'}")
    vaip = _find_vaip_config(args.vaip_config)
    print(f"vaip_config   : {vaip if vaip else '未找到 (Ryzen AI 软件栈未安装?)'}")

    # Windows ML 的 EP catalog (Win11 自带/按需下载的 NPU EP)
    rows, err = _winml_ep_catalog(ensure_ready=True)
    if rows is None:
        print(f"Windows ML EP : 不可用 ({err})")
    else:
        state_name = {0: "Ready", 1: "NotReady", 2: "NotPresent"}
        print("Windows ML EP :")
        for name, state, path in rows:
            st = state_name.get(state, state) if isinstance(state, int) else state
            print(f"  - {name:<28} {st}")
            if path:
                print(f"      {path}")
    if EP_NPU not in ort.get_available_providers() and not args.no_winml:
        name, detail = register_winml_npu_ep(ensure_ready=True)
        print(f"NPU EP 注册    : {name or '失败'} "
              f"{('← ' + detail) if name else '| ' + str(detail)}")
    print(f"available EP  : {ort.get_available_providers()}")
    kinds, avail = _available_ep_kinds()
    print(f"ep 可选       : {kinds}")
    order, _ = _resolve_ep_order(args.ep)
    print(f"--ep {args.ep:<5} 实际顺序: {' → '.join(EP_KIND_LABEL[k] for k in order)}")

    print(f"\n模型          : {args.model}")
    if not os.path.exists(args.model):
        print("  ❌ 不存在")
        return 1
    try:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        # 探测只用 CPU 建一次 session, 避免触发 NPU 编译
        sess = ort.InferenceSession(args.model, so, providers=[EP_CPU])
        inp = sess.get_inputs()[0]
        print(f"  输入        : {inp.name} {inp.type} {inp.shape}")
        for o in sess.get_outputs():
            print(f"  输出        : {o.name} {o.type} {o.shape}")
        meta = sess.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            print(f"  names       : {meta['names']}")
        if "args" in meta:
            print(f"  export args : {meta['args']}")
        q = _model_looks_quantized(args.model)
        print(f"  量化算子    : {q}  (True=有 INT8/QDQ, False=没有, None=判断不了)")
        if "float16" in inp.type:
            print("  ⚠️ 当前是 fp16 模型: DML 上最快, 但 NPU (VitisAI) 需要 INT8 量化模型")
    except Exception as e:
        print(f"  ❌ 读取模型失败: {e}")
        return 1
    print("\n提示: 要走 NPU, 先装 AMD Ryzen AI 软件栈 (提供 VitisAIExecutionProvider), "
          "再用 Quark/Vitis AI Quantizer 把 onnx 量化成 INT8。")
    return 0


def main():
    args = parse_args()
    if args.probe:
        sys.exit(_print_probe(args))

    if not os.path.exists(args.model):
        print(f"❌ 模型不存在: {args.model}")
        print("   可先用 src/export_onnx.py 导出, 或从 webui/models/ 复制到 models/")
        sys.exit(1)

    cfg = DetectorConfig(
        imgsz=args.imgsz, iou=args.iou, max_det=args.max_det,
        conf_ball=args.conf_ball, conf_player=args.conf_player,
        conf_racket=args.conf_racket, conf_table=args.conf_table,
        conf_net=args.conf_net, conf_default=args.conf,
        want_polygon=not args.no_polygon, ep=args.ep,
        vaip_config=args.vaip_config, npu_cache_dir=args.npu_cache_dir,
        npu_cache=not args.no_npu_cache, winml=not args.no_winml,
    )

    t0 = time.time()
    print("=" * 64)
    print(f"🏓 PingPong ONNX Inference (NPU 优先) [{platform.system()}]")
    print("=" * 64)
    det = OnnxDetector(args.model, cfg)
    print(f"✅ session ready in {det.load_ms:.0f} ms | "
          f"EP={EP_KIND_LABEL[det.ep_kind]} | providers={det.providers_used}")
    print(f"   模型: {os.path.basename(args.model)} | 输入 {det.input_type} "
          f"{det.imgsz}x{det.imgsz} [{det.layout}] | "
          f"类别: {', '.join(f'{c}:{n}' for c, n in sorted(det.logic_names.items()))}")
    for note in det.notes:
        print(f"⚠️ {note}")
    print(f"[BENCHMARK] model_loaded time={time.time() - t0:.1f}s")

    ok, _ = process_video(args.video, args, det)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
