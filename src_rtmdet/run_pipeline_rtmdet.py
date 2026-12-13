#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pipeline_rtmdet.py — 一键流水线: RTMDet-Ins 推理 → 高光特效剪辑
==========================================================================
把 src_rtmdet/inference_video_rtmdet.py（RTMDet-Ins tiny / s 推理）与
src_rtmdet/pingpong_highlight_rtmdet.py（高光特效，RTMDet 专用分支：阈值按
runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_960x544_e300_all22_v3/EVAL_REPORT.md 的
"最佳阈值 − 0.07" 设定；算法逻辑与 src/pingpong_highlight.py 一致）
串成一条命令，行为与 src/run_pipeline.py 对齐：

    Step 1  RTMDet-Ins 推理  → <work_dir>/raw_detections.jsonl (+ video_cfr.mp4)
    Step 2  可选去水印       → <work_dir>/video_clean.mp4   (必须在渲染特效之前)
    Step 3  高光特效剪辑     → <output>/<视频名>_highlight.mp4
    Step 4  可选去人声       → 成片后只处理音频（默认关闭）

默认输出:
    ./inference_output/pipeline_<视频名>/
    ├── <视频名>_highlight.mp4    ← 最终高光视频
    ├── raw_detections.jsonl      ← 检测日志（与 YOLO 版同 schema）
    └── video_cfr.mp4             ← VFR 视频转 CFR 的中间文件（--clean 可清理）

用法示例（conda 环境 rtmdet）:
    # 单个视频（--model 不传时默认用 s 版的 best_class_0_map50.pth）
    conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `
        --video Videos/match.mp4

    # 指定 tiny 模型 + 快测 300 帧
    conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `
        --model runs_rtmdet/rtmdet_ins_tiny_p2box_p3mask_e300/weights/best_class_0_map50.pth `
        --video Videos/match.mp4 --max-frames 300

    # 批量处理目录
    conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `
        --video Videos/ --output-dir inference_output/batch_rtmdet

    # 已有 JSONL，跳过推理只做高光
    conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `
        --video Videos/match.mp4 --skip-inference `
        --raw-detections inference_output/pipeline_match/raw_detections.jsonl

    # 高光脚本的新参数无需改本文件即可透传（未识别参数原样给 pingpong_highlight.py）
    conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py `
        --video match.mp4 --fx-level max --highlight-top-n 5
"""

import os
import sys
import time
import argparse
import subprocess
import platform
from pathlib import Path

_IS_WINDOWS = platform.system() == "Windows"
_SUBPROC_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if _IS_WINDOWS else 0

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
INFERENCE_SCRIPT = Path(__file__).resolve().parent / "inference_video_rtmdet.py"
# RTMDet 专用高光分支：继承 src/pingpong_highlight.py，只把检测置信度口径换成
# EVAL_REPORT 的"最佳阈值 − 0.07"（见该文件头部说明）
HIGHLIGHT_SCRIPT = Path(__file__).resolve().parent / "pingpong_highlight_rtmdet.py"
WATERMARK_SCRIPT = _SRC_DIR / "remove_watermark.py"
NARRATION_SCRIPT = _SRC_DIR / "remove_narration.py"

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv",
                     ".wmv", ".m4v", ".mpg", ".mpeg", ".ts", ".3gp"}


def _default_model():
    """默认模型: runs_rtmdet 下 s 版球 box mAP50 最优权重（其次 tiny 版）。"""
    for name in ("rtmdet_ins_s_p2box_p3mask_e300",
                 "rtmdet_ins_tiny_p2box_p3mask_e300"):
        p = _PROJECT_ROOT / "runs_rtmdet" / name / "weights" / "best_class_0_map50.pth"
        if p.is_file():
            return str(p)
    return str(_PROJECT_ROOT / "runs_rtmdet" / "rtmdet_ins_s_p2box_p3mask_e300"
               / "weights" / "best_class_0_map50.pth")


def _resolve_backend(args):
    """按 `--model` 后缀决定推理后端：.onnx → onnx，.pth/.pt/.ckpt → torch。

    显式 `--backend torch|onnx` 优先（与后缀冲突时以显式为准并告警）。
    """
    explicit = str(getattr(args, "backend", "auto") or "auto").lower()
    suffix = Path(str(getattr(args, "model", "") or "")).suffix.lower()
    auto = "onnx" if suffix == ".onnx" else "torch"
    backend = auto if explicit == "auto" else explicit
    if explicit != "auto" and explicit != auto:
        print(f"⚠️ --backend {explicit} 与 --model 后缀（{suffix or '无'}）不一致，按 --backend 执行")
    if backend == "onnx" and suffix != ".onnx":
        print("ℹ️ onnx 后端：--model 不是 .onnx，推理脚本会用默认导出模型"
              "（mobile/android/app/src/main/assets/rtmdet_tiny_960x544_fp16.onnx）")
    return backend


def get_python_cmd(conda_env=None):
    if conda_env:
        return ["conda", "run", "--live-stream", "-n", conda_env, "python", "-u"]
    return [sys.executable, "-u"]


def run_step(cmd, step_name, note=None):
    print(f"\n{'=' * 60}\n  {step_name}\n{'=' * 60}")
    print(f"  → {' '.join(cmd)}")
    if note:
        print(f"  ⏳ {note}")
    print()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, bufsize=1, encoding="utf-8",
                                errors="replace", creationflags=_SUBPROC_FLAGS)
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
        mins = (time.time() - t0) / 60.0
        if proc.returncode != 0:
            print(f"\n  ❌ {step_name} 失败 (exit code {proc.returncode})")
            return False
        print(f"\n  ✅ {step_name} 完成  ⏱️ 耗时: {mins:.1f} min")
        return True
    except KeyboardInterrupt:
        if proc:
            proc.kill()
        mins = (time.time() - t0) / 60.0
        print(f"\n  ⚠️ 用户中断  ⏱️ 已耗时: {mins:.1f} min")
        raise
    except Exception as e:
        if proc:
            proc.kill()
        mins = (time.time() - t0) / 60.0
        print(f"\n  ❌ {step_name} 异常: {e}  ⏱️ 已耗时: {mins:.1f} min")
        return False


def find_video_files(directory):
    vids = []
    try:
        for entry in sorted(os.scandir(str(directory)), key=lambda e: e.name.lower()):
            if entry.is_file(follow_symlinks=False) and \
                    Path(entry.name).suffix.lower() in _VIDEO_EXTENSIONS:
                vids.append(entry.path)
    except OSError as e:
        print(f"❌ 无法读取目录: {directory}: {e}")
    return vids


def _module_available(python_cmd, module):
    """用目标解释器探测模块是否可导入（兼容 --conda-env）"""
    try:
        proc = subprocess.run(python_cmd + ["-c", f"import {module}"],
                              capture_output=True, timeout=120,
                              creationflags=_SUBPROC_FLAGS)
        return proc.returncode == 0
    except Exception:
        return False


def _probe_has_audio(path):
    """ffprobe 判断视频是否有音频流; 探测失败时保守返回 True。"""
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
            creationflags=_SUBPROC_FLAGS)
        return proc.returncode == 0 and "audio" in (proc.stdout or "")
    except Exception:
        return True


def _build_infer_cmd(args, python_cmd, video_path, work_dir):
    """组装 RTMDet-Ins 推理命令（单视频模式）。"""
    cmd = python_cmd + [str(INFERENCE_SCRIPT),
                        "--video", str(video_path),
                        "--output", str(work_dir),
                        "--model", args.model]
    if args.model_config:
        cmd += ["--config", args.model_config]
    if args.size:
        cmd += ["--size", args.size]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if getattr(args, "backend", None):
        cmd += ["--backend", args.backend]
    if getattr(args, "onnx_model", None):
        cmd += ["--onnx-model", args.onnx_model]
    if getattr(args, "ort_provider", None):
        cmd += ["--ort-provider", args.ort_provider]
    if getattr(args, "post_workers", None) is not None:
        cmd += ["--post-workers", str(args.post_workers)]
    if getattr(args, "prefetch_batches", None) is not None:
        cmd += ["--prefetch-batches", str(args.prefetch_batches)]
    if args.imgsz is not None:
        cmd += ["--imgsz", str(args.imgsz)]
    if getattr(args, "pad_mode", None):
        cmd += ["--pad-mode", args.pad_mode]
    if args.device is not None:
        cmd += ["--device", str(args.device)]
    if args.half:
        cmd += ["--half"]
    if args.no_warmup:
        cmd += ["--no-warmup"]
    if args.score_thr is not None:
        cmd += ["--score-thr", str(args.score_thr)]
    if args.conf is not None:
        cmd += ["--conf", str(args.conf)]
    if args.iou is not None:
        cmd += ["--iou", str(args.iou)]
    if args.max_det is not None:
        cmd += ["--max-det", str(args.max_det)]
    if args.conf_ball is not None:
        cmd += ["--conf-ball", str(args.conf_ball)]
    if args.conf_player is not None:
        cmd += ["--conf-player", str(args.conf_player)]
    if args.conf_racket is not None:
        cmd += ["--conf-racket", str(args.conf_racket)]
    if args.conf_table is not None:
        cmd += ["--conf-table", str(args.conf_table)]
    if args.conf_net is not None:
        cmd += ["--conf-net", str(args.conf_net)]
    if args.out_width is not None:
        cmd += ["--out-width", str(args.out_width)]
    if args.encoder is not None:
        cmd += ["--encoder", args.encoder]
    if args.poly_approx is not None:
        cmd += ["--poly-approx", str(args.poly_approx)]
    if args.no_polygon:
        cmd += ["--no-polygon"]
    if args.remove_cfr:
        cmd += ["--remove-cfr"]
    if args.writer_backend is not None:
        cmd += ["--writer-backend", args.writer_backend]
    if args.amf_quality is not None:
        cmd += ["--amf-quality", args.amf_quality]
    if args.amf_qp is not None:
        cmd += ["--amf-qp", str(args.amf_qp)]
    if args.log_flush_interval is not None:
        cmd += ["--log-flush-interval", str(args.log_flush_interval)]
    if args.empty_cache_every is not None:
        cmd += ["--empty-cache-every", str(args.empty_cache_every)]
    if args.max_frames:
        cmd += ["--max-frames", str(args.max_frames)]
    # 高光步骤只用 video_cfr.mp4，用不到 pingpong_detection.mp4 → 默认跳过（省编码开销）
    if args.keep_detection_video:
        cmd += ["--detection-video"]
    return cmd


def _build_batch_infer_cmd(args, python_cmd, list_file):
    """组装批处理推理命令（--video-list-file，模型只加载一次）。"""
    cmd = python_cmd + [str(INFERENCE_SCRIPT),
                        "--video-list-file", list_file,
                        "--output", "inference_output",
                        "--model", args.model]
    if args.model_config:
        cmd += ["--config", args.model_config]
    if args.size:
        cmd += ["--size", args.size]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if getattr(args, "backend", None):
        cmd += ["--backend", args.backend]
    if getattr(args, "onnx_model", None):
        cmd += ["--onnx-model", args.onnx_model]
    if getattr(args, "ort_provider", None):
        cmd += ["--ort-provider", args.ort_provider]
    if getattr(args, "post_workers", None) is not None:
        cmd += ["--post-workers", str(args.post_workers)]
    if getattr(args, "prefetch_batches", None) is not None:
        cmd += ["--prefetch-batches", str(args.prefetch_batches)]
    if args.imgsz is not None:
        cmd += ["--imgsz", str(args.imgsz)]
    if getattr(args, "pad_mode", None):
        cmd += ["--pad-mode", args.pad_mode]
    if args.device is not None:
        cmd += ["--device", str(args.device)]
    if args.half:
        cmd += ["--half"]
    if args.no_warmup:
        cmd += ["--no-warmup"]
    if args.score_thr is not None:
        cmd += ["--score-thr", str(args.score_thr)]
    if args.conf is not None:
        cmd += ["--conf", str(args.conf)]
    if args.iou is not None:
        cmd += ["--iou", str(args.iou)]
    if args.max_det is not None:
        cmd += ["--max-det", str(args.max_det)]
    if args.conf_ball is not None:
        cmd += ["--conf-ball", str(args.conf_ball)]
    if args.conf_player is not None:
        cmd += ["--conf-player", str(args.conf_player)]
    if args.conf_racket is not None:
        cmd += ["--conf-racket", str(args.conf_racket)]
    if args.conf_table is not None:
        cmd += ["--conf-table", str(args.conf_table)]
    if args.conf_net is not None:
        cmd += ["--conf-net", str(args.conf_net)]
    if args.out_width is not None:
        cmd += ["--out-width", str(args.out_width)]
    if args.encoder is not None:
        cmd += ["--encoder", args.encoder]
    if args.poly_approx is not None:
        cmd += ["--poly-approx", str(args.poly_approx)]
    if args.no_polygon:
        cmd += ["--no-polygon"]
    if args.remove_cfr:
        cmd += ["--remove-cfr"]
    if args.writer_backend is not None:
        cmd += ["--writer-backend", args.writer_backend]
    if args.amf_quality is not None:
        cmd += ["--amf-quality", args.amf_quality]
    if args.amf_qp is not None:
        cmd += ["--amf-qp", str(args.amf_qp)]
    if args.log_flush_interval is not None:
        cmd += ["--log-flush-interval", str(args.log_flush_interval)]
    if args.empty_cache_every is not None:
        cmd += ["--empty-cache-every", str(args.empty_cache_every)]
    if args.max_frames:
        cmd += ["--max-frames", str(args.max_frames)]
    if args.keep_detection_video:
        cmd += ["--detection-video"]
    return cmd


def _postprocess_narration(args, python_cmd, output_abs, work_dir, step_no,
                           step_total, batch_tag=""):
    """高光成片之后的去人声（音频后处理，不影响画面特效）。默认关闭。"""
    if not getattr(args, "remove_narration", False):
        return True
    if getattr(args, "no_audio", False):
        print("  ℹ️ --no-audio 已开启, 跳过去人声")
        return True
    if not _probe_has_audio(output_abs):
        print("  ℹ️ 当前视频没有音频流, 跳过去人声")
        return True

    tmp_narr = os.path.join(work_dir, "post_narration.mp4")
    try:
        n_cmd = python_cmd + [
            str(NARRATION_SCRIPT), "--video", output_abs, "--output", tmp_narr,
            "--method", args.narration_method,
            "--volume-gain", str(args.narration_volume_gain),
        ]
        if args.narration_method == "demucs":
            n_cmd += ["--model", args.narration_model,
                      "--device", args.narration_device,
                      "--residual", str(args.narration_residual)]
        elif args.narration_method == "demucs-onnx":
            n_cmd += ["--model", args.narration_model,
                      "--device", args.narration_device,
                      "--onnx-precision", args.narration_onnx_precision,
                      "--residual", str(args.narration_residual)]
            if args.narration_onnx_cache_dir:
                n_cmd += ["--onnx-cache-dir", args.narration_onnx_cache_dir]
        if not run_step(n_cmd, f"Step {step_no}/{step_total}: 去人声 (remove_narration.py)"):
            return False
        if not os.path.exists(tmp_narr):
            print(f"  ❌ 去人声未生成输出: {tmp_narr}")
            return False
        os.replace(tmp_narr, output_abs)
        print(f"  ✅ 去人声完成{batch_tag}: {output_abs}")
        return True
    finally:
        if os.path.exists(tmp_narr):
            try:
                os.remove(tmp_narr)
            except Exception:
                pass


def _process_one_video(args, python_cmd, has_ffmpeg, video_index=None, video_total=None):
    """对单个视频执行完整流水线（推理 → 可选去水印 → 高光 → 可选去人声）。"""
    video_path = Path(args.video)
    batch_tag = f" [{video_index}/{video_total}]" if video_index else ""
    post_steps = (int(bool(getattr(args, "remove_watermark", False)))
                  + int(bool(getattr(args, "remove_narration", False))))
    total_steps = 2 + post_steps

    # === 默认 output ===
    if args.output is None:
        default_dir = os.path.join(os.getcwd(), "inference_output", f"pipeline_{video_path.stem}")
        output_path = os.path.join(default_dir, f"{video_path.stem}_highlight{video_path.suffix}")
    else:
        output_path = args.output

    # === 参数校验 ===
    if not video_path.exists():
        print(f"❌{batch_tag} 视频不存在: {video_path}")
        return False

    raw_detections_input = args.raw_detections
    if args.skip_inference:
        if not raw_detections_input:
            auto_jsonl = os.path.join(
                args.work_dir or os.path.join(os.getcwd(), "inference_output",
                                              f"pipeline_{video_path.stem}"),
                "raw_detections.jsonl")
            if os.path.exists(auto_jsonl):
                raw_detections_input = auto_jsonl
            else:
                print(f"❌{batch_tag} --skip-inference 需要同时指定 --raw-detections, "
                      f"且未在默认位置找到 ({auto_jsonl})")
                return False
    if raw_detections_input and not os.path.exists(raw_detections_input):
        print(f"❌{batch_tag} 检测日志不存在: {raw_detections_input}")
        return False

    # === 工作目录 ===
    work_dir = args.work_dir or os.path.join(
        os.getcwd(), "inference_output", f"pipeline_{video_path.stem}")
    os.makedirs(work_dir, exist_ok=True)

    output_abs = os.path.abspath(output_path)
    output_dir = os.path.dirname(output_abs)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(f"🏓  PingPong Pipeline (RTMDet-Ins){batch_tag}: 推理 → 高光")
    print("=" * 60)
    print(f"  输入视频:    {video_path}")
    print(f"  输出高光:    {output_abs}")
    print(f"  工作目录:    {work_dir}")
    print(f"  模型:        {args.model}")
    print(f"  推理后端:    {args.backend}"
          + ("（按 --model 后缀自动选择）" if str(getattr(args, 'backend_explicit', 'auto')) == 'auto' else ""))
    print(f"  Python:      {'conda ' + args.conda_env if args.conda_env else sys.executable}")
    print(f"  ffmpeg:      {'✅ 可用' if has_ffmpeg else '⚠️ 未检测到 (部分功能受限)'}")
    print(f"  推理:        {'⏭️ 跳过' if args.skip_inference else '✅ 执行'}")
    print(f"  高光剪辑:    ✅ 执行")

    # ================================================================
    #  Step 1: RTMDet-Ins 推理
    # ================================================================
    if args.skip_inference:
        raw_detections = raw_detections_input
        print(f"\n  ⏭️  跳过推理, 使用已有 JSONL: {raw_detections}")
    else:
        raw_detections = os.path.join(work_dir, "raw_detections.jsonl")
        infer_cmd = _build_infer_cmd(args, python_cmd, video_path, work_dir)
        if not run_step(infer_cmd,
                        f"Step 1/{total_steps}: RTMDet-Ins 推理 (inference_video_rtmdet.py)",
                        note="首次运行需要加载 mmdet + MIOpen 编译 kernel, 约 30-60 秒, 请耐心等待..."):
            print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
            return False
        if not os.path.exists(raw_detections):
            print(f"\n❌{batch_tag} 推理完成但未生成检测日志: {raw_detections}")
            return False

    # ================================================================
    #  Step 2: 可选去水印（必须在渲染特效之前）
    # ================================================================
    cfr_video = os.path.join(work_dir, "video_cfr.mp4")
    if os.path.exists(cfr_video):
        highlight_video = cfr_video
        print(f"\n  ℹ️  高光剪辑使用 CFR 视频: {cfr_video}")
    else:
        highlight_video = str(video_path)

    step_no = 2
    if getattr(args, "remove_watermark", False):
        clean_video = os.path.join(work_dir, "video_clean.mp4")
        wm_cmd = python_cmd + [
            str(WATERMARK_SCRIPT), "--video", highlight_video,
            "--output", clean_video,
            "--preset", args.watermark_preset,
            "--method", args.watermark_method,
        ]
        for region in (getattr(args, "watermark_region", None) or []):
            wm_cmd += ["--region", str(region)]
        if getattr(args, "watermark_detect", False):
            wm_cmd += ["--detect", "--detect-apply"]
        if not run_step(wm_cmd,
                        f"Step {step_no}/{total_steps}: 去水印 (remove_watermark.py)",
                        note="在源视频上去水印, 之后才渲染特效（不会抹掉迷你球台等 HUD）"):
            print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
            return False
        if not os.path.exists(clean_video):
            print(f"\n❌{batch_tag} 去水印未生成输出: {clean_video}")
            return False
        highlight_video = clean_video
        step_no += 1

    # ================================================================
    #  Step: 高光特效剪辑（RTMDet 专用分支 src_rtmdet/pingpong_highlight_rtmdet.py）
    # ================================================================
    hl_cmd = python_cmd + [str(HIGHLIGHT_SCRIPT),
                           "--video", highlight_video,
                           "--raw-detections", raw_detections,
                           "--output", output_abs]

    if args.output_height is not None:
        hl_cmd += ["--output-height", str(args.output_height)]
    if args.encoder is not None:
        hl_cmd += ["--encoder", args.encoder]
    if args.no_audio:
        hl_cmd += ["--no-audio"]
    if not args.cut:
        hl_cmd += ["--no-cut"]
    if args.debug:
        hl_cmd += ["--debug"]
    if getattr(args, "min_rally_seconds", None) is not None:
        hl_cmd += ["--min-rally-seconds", str(args.min_rally_seconds)]
    if args.min_rally_frames is not None:
        hl_cmd += ["--min-rally-frames", str(args.min_rally_frames)]
    if args.rally_start is not None:
        hl_cmd += ["--rally-start", args.rally_start]
    if args.min_static_ball_count is not None:
        hl_cmd += ["--min-static-ball-count", str(args.min_static_ball_count)]
    if args.ball_conf is not None:
        hl_cmd += ["--ball-conf", str(args.ball_conf)]
    if args.table_conf is not None:
        hl_cmd += ["--table-conf", str(args.table_conf)]
    if args.pre_buffer is not None:
        hl_cmd += ["--pre-buffer", str(args.pre_buffer)]
    if args.post_buffer is not None:
        hl_cmd += ["--post-buffer", str(args.post_buffer)]
    if args.merge_gap is not None:
        hl_cmd += ["--merge-gap", str(args.merge_gap)]
    if args.corridor_margin is not None:
        hl_cmd += ["--corridor-margin", str(args.corridor_margin)]
    if args.corridor_extend is not None:
        hl_cmd += ["--corridor-extend", str(args.corridor_extend)]
    if args.max_jump_ratio is not None:
        hl_cmd += ["--max-jump-ratio", str(args.max_jump_ratio)]
    if args.out_of_table_timeout is not None:
        hl_cmd += ["--out-of-table-timeout", str(args.out_of_table_timeout)]
    if args.no_bounce_timeout is not None:
        hl_cmd += ["--no-bounce-timeout", str(args.no_bounce_timeout)]
    if args.rally_lost_timeout is not None:
        hl_cmd += ["--rally-lost-timeout", str(args.rally_lost_timeout)]
    if args.table_edge_tol is not None:
        hl_cmd += ["--table-edge-tol", str(args.table_edge_tol)]
    if args.end_confirm_window is not None:
        hl_cmd += ["--end-confirm-window", str(args.end_confirm_window)]
    if args.fault_confirm_window is not None:
        hl_cmd += ["--fault-confirm-window", str(args.fault_confirm_window)]
    if args.near_player_timeout is not None:
        hl_cmd += ["--near-player-timeout", str(args.near_player_timeout)]
    if args.near_player_held_ratio is not None:
        hl_cmd += ["--near-player-held-ratio", str(args.near_player_held_ratio)]
    if args.fx_level is not None:
        hl_cmd += ["--fx-level", args.fx_level]
    if args.trail_sec is not None:
        hl_cmd += ["--trail-sec", str(args.trail_sec)]
    if args.prepend_fx is not None:
        hl_cmd += ["--prepend-fx", args.prepend_fx]
    if args.main_fx is not None:
        hl_cmd += ["--main-fx", args.main_fx]
    if args.hit_impact_all:
        hl_cmd += ["--hit-impact-all"]

    # 其余未识别参数原样透传给高光脚本（pingpong_highlight.py 新增参数无需改本文件）
    extra_hl_args = list(getattr(args, "extra_hl_args", None) or [])
    if extra_hl_args:
        print(f"  ℹ️  透传给高光脚本: {' '.join(extra_hl_args)}")
        hl_cmd += extra_hl_args

    if not run_step(hl_cmd, f"Step {step_no}/{total_steps}: 高光特效剪辑 (pingpong_highlight_rtmdet.py)"):
        print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
        return False
    step_no += 1

    if not os.path.exists(output_abs):
        print(f"\n❌{batch_tag} 剪辑完成但未生成输出: {output_abs}")
        return False

    # ================================================================
    #  可选后处理: 去人声（只处理音频）, 默认关闭
    # ================================================================
    if not _postprocess_narration(args, python_cmd, output_abs, work_dir,
                                  step_no, total_steps, batch_tag):
        print(f"\n❌{batch_tag} 去人声失败, 高光成片已保留: {output_abs}")
        return False

    # ================================================================
    #  清理
    # ================================================================
    if args.clean and not args.skip_inference:
        for fname in ("pingpong_detection.mp4", "video_cfr.mp4", "video_clean.mp4"):
            fp = os.path.join(work_dir, fname)
            if os.path.exists(fp):
                try:
                    os.remove(fp)
                    print(f"  🧹 已清理: {fp}")
                except Exception:
                    pass

    # ================================================================
    #  汇总
    # ================================================================
    size_mb = os.path.getsize(output_abs) / (1024 * 1024)
    print(f"\n{'=' * 60}")
    print(f"🎉  流水线完成{batch_tag}!")
    print(f"{'=' * 60}")
    print(f"  📄 检测日志: {raw_detections}")
    print(f"  🎬 高光视频: {output_abs} ({size_mb:.1f} MB)")
    if not args.clean:
        print(f"  💡 中间文件保留在: {work_dir}/")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="一键流水线: RTMDet-Ins 推理 + 高光特效剪辑",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py --video Videos/match.mp4
  conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py --video Videos/
  conda run -n rtmdet python src_rtmdet/run_pipeline_rtmdet.py --video match.mp4 --skip-inference --raw-detections log.jsonl
        """,
    )
    # ---- 输入输出 ----
    parser.add_argument("--video", "-v", required=True,
                        help="输入视频路径, 或包含多个视频的目录")
    parser.add_argument("--output", "-o", default=None,
                        help="输出高光视频路径 (默认 inference_output/pipeline_<视频名>/<视频名>_highlight.mp4)")
    parser.add_argument("--output-dir", default=None, help="批量模式输出目录")

    # ---- 模型 ----
    parser.add_argument("--model", "-m", default=_default_model(),
                        help="模型文件: .pth/.pt → torch 后端; .onnx → ONNX Runtime 后端"
                             "（按后缀自动选）。默认=runs_rtmdet 下 s 版 best_class_0_map50.pth")
    parser.add_argument("--model-config", default=None,
                        help="训练配置 py (默认在 checkpoint 同目录/上一级自动找 *_pingpong_cfg.py)")
    parser.add_argument("--size", default=None, choices=["tiny", "s"],
                        help="模型规格 (默认从 checkpoint 路径自动识别)")

    # ---- 推理参数 ----
    parser.add_argument("--batch-size", type=int, default=None, help="推理批大小 (默认 8)")
    parser.add_argument("--post-workers", type=int, default=None,
                        help="推理后处理线程数 (推理脚本默认 2; 0=串行)")
    parser.add_argument("--prefetch-batches", type=int, default=None,
                        help="推理读帧预取批数 (推理脚本默认 4)")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="推理长边分辨率 (默认沿用训练配置, 通常 960)")
    parser.add_argument("--pad-mode", default="content", choices=["square", "content"],
                        help="输入画布: content=只补到 32 倍数 (如 960×544, 默认, 省约 43%% 算力); "
                             "square=imgsz×imgsz (与训练验证口径完全一致)")
    parser.add_argument("--device", default=None, help="0 / cuda:0 / cpu")
    parser.add_argument("--half", action="store_true", help="FP16 autocast 推理")
    parser.add_argument("--no-warmup", action="store_true", help="跳过推理前的预热")
    parser.add_argument("--score-thr", type=float, default=None,
                        help="检测头 score_thr (默认沿用训练配置 0.05)")
    parser.add_argument("--conf", type=float, default=None,
                        help="全局基础置信度阈值 (默认 0.30)")
    parser.add_argument("--iou", type=float, default=None, help="NMS IoU 阈值 (默认沿用训练配置 0.6)")
    parser.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto",
                        help="推理后端（默认 auto=按 --model 后缀自动选: "
                             ".pth/.pt → torch, .onnx → ONNX Runtime）")
    parser.add_argument("--onnx-model", default=None,
                        help="ONNX 模型路径（默认自动找 mobile/android/app/src/main/assets/"
                             "rtmdet_tiny_960x544_fp16.onnx）")
    parser.add_argument("--ort-provider", default="auto", choices=["auto", "dml", "cuda", "cpu"],
                        help="[onnx] ONNX Runtime 执行后端，auto=DML→CUDA→CPU")
    parser.add_argument("--max-det", type=int, default=None, help="每帧最大检测数 (默认沿用训练配置 100)")
    parser.add_argument("--conf-ball", type=float, default=None,
                        help="乒乓球置信度阈值 (推理脚本默认 0.10)")
    parser.add_argument("--conf-player", type=float, default=None)
    parser.add_argument("--conf-racket", type=float, default=None)
    parser.add_argument("--conf-table", type=float, default=None)
    parser.add_argument("--conf-net", type=float, default=None)
    parser.add_argument("--out-width", type=int, default=None,
                        help="检测可视化视频宽度 (默认 640; 默认不生成该视频)")
    parser.add_argument("--poly-approx", type=float, default=None,
                        help="mask→polygon 简化强度 (默认 0.002)")
    parser.add_argument("--no-polygon", action="store_true", help="不输出 polygon")
    parser.add_argument("--remove-cfr", action="store_true", help="推理后删除 CFR 中间视频")
    parser.add_argument("--writer-backend", default=None, choices=["ffmpeg", "opencv"])
    parser.add_argument("--amf-quality", default=None, choices=["speed", "balanced", "quality"])
    parser.add_argument("--amf-qp", type=int, default=None)
    parser.add_argument("--log-flush-interval", type=float, default=None)
    parser.add_argument("--empty-cache-every", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="只处理前 N 帧 (0=全部, 快速测试用)")
    parser.add_argument("--keep-detection-video", action="store_true",
                        help="保留 pingpong_detection.mp4 可视化视频 (默认跳过以省时间)")

    # ---- 高光参数 ----
    parser.add_argument("--output-height", type=int, default=None)
    parser.add_argument("--encoder", default=None,
                        choices=["auto", "libx264", "h264_amf", "hevc_amf"],
                        help="高光成片的编码器")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--cut", action=argparse.BooleanOptionalAction, default=True,
                        help="是否按回合剪辑 (默认开启; --no-cut 输出全片特效)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--min-rally-seconds", type=float, default=None)
    parser.add_argument("--min-rally-frames", type=int, default=None)
    parser.add_argument("--rally-start", choices=["bounce", "auto"], default=None)
    parser.add_argument("--min-static-ball-count", type=int, default=None)
    parser.add_argument("--ball-conf", type=float, default=None,
                        help="高光脚本的球置信度下限 (默认 0.47 = RTMDet 最佳阈值 0.54 - 0.07)")
    parser.add_argument("--table-conf", type=float, default=None,
                        help="高光脚本的球桌置信度下限 (默认 0.49 = RTMDet 最佳阈值 0.56 - 0.07)")
    parser.add_argument("--pre-buffer", type=float, default=None)
    parser.add_argument("--post-buffer", type=float, default=None)
    parser.add_argument("--merge-gap", type=float, default=None)
    parser.add_argument("--corridor-margin", type=float, default=None)
    parser.add_argument("--corridor-extend", type=float, default=None)
    parser.add_argument("--max-jump-ratio", type=float, default=None)
    parser.add_argument("--out-of-table-timeout", type=float, default=None)
    parser.add_argument("--no-bounce-timeout", type=float, default=None)
    parser.add_argument("--rally-lost-timeout", type=float, default=None)
    parser.add_argument("--table-edge-tol", type=float, default=None)
    parser.add_argument("--end-confirm-window", type=float, default=None)
    parser.add_argument("--fault-confirm-window", type=float, default=None)
    parser.add_argument("--near-player-timeout", type=float, default=None)
    parser.add_argument("--near-player-held-ratio", type=float, default=None)
    parser.add_argument("--fx-level", choices=["minimal", "normal", "max"], default=None)
    parser.add_argument("--trail-sec", type=float, default=None)
    parser.add_argument("--prepend-fx", default=None)
    parser.add_argument("--main-fx", default=None)
    parser.add_argument("--hit-impact-all", action="store_true")

    # ---- 后处理（默认关闭）----
    parser.add_argument("--remove-watermark", action="store_true",
                        help="推理后、渲染特效前去静态水印 (remove_watermark.py)")
    parser.add_argument("--watermark-preset", default="overlay",
                        choices=["logo", "overlay", "all", "none"])
    parser.add_argument("--watermark-method", default="delogo", choices=["delogo", "inpaint"])
    parser.add_argument("--watermark-region", action="append", default=None, metavar="X,Y,W,H")
    parser.add_argument("--watermark-detect", action="store_true")
    parser.add_argument("--remove-narration", action="store_true",
                        help="高光成片后去掉人声 (remove_narration.py)")
    parser.add_argument("--narration-method", default="demucs-onnx",
                        choices=["demucs", "demucs-onnx", "center", "mute"])
    parser.add_argument("--narration-volume-gain", type=float, default=2.0)
    parser.add_argument("--narration-model", default="htdemucs")
    parser.add_argument("--narration-device", default="auto")
    parser.add_argument("--narration-residual", type=float, default=0.0)
    parser.add_argument("--narration-onnx-precision", default="fp16weights")
    parser.add_argument("--narration-onnx-cache-dir", default=None)

    # ---- 流水线控制 ----
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--clean", action="store_true",
                        help="流水线完成后清理中间文件 (pingpong_detection.mp4 / video_cfr.mp4 / video_clean.mp4)")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--raw-detections", "-r", default=None)
    parser.add_argument("--conda-env", default="rtmdet",
                        help="运行子脚本的 conda 环境 (默认 rtmdet; 传 '' 用当前解释器)")

    args, unknown = parser.parse_known_args()
    # 未识别的参数留给 pingpong_highlight.py（流水线只关心自己的参数）
    args.extra_hl_args = unknown
    # 后端：默认按 --model 后缀自动选（.onnx → onnx，.pth/.pt → torch）
    args.backend_explicit = str(getattr(args, "backend", "auto") or "auto").lower()
    args.backend = _resolve_backend(args)

    # === 检查必要脚本 ===
    required_scripts = [(INFERENCE_SCRIPT, "inference_video_rtmdet.py"),
                        (HIGHLIGHT_SCRIPT, "pingpong_highlight_rtmdet.py")]
    if args.remove_watermark:
        required_scripts.append((WATERMARK_SCRIPT, "remove_watermark.py"))
    if args.remove_narration:
        required_scripts.append((NARRATION_SCRIPT, "remove_narration.py"))
    for script, name in required_scripts:
        if not script.exists():
            print(f"❌ 找不到 {name}: {script}")
            sys.exit(1)

    python_cmd = get_python_cmd(args.conda_env or None)

    # === 去人声后端可用性检查（demucs-onnx 是可选的轻量后端）===
    if args.remove_narration and args.narration_method == "demucs-onnx":
        if not _module_available(python_cmd, "demucs_onnx"):
            print("⚠️  当前 Python 环境未安装 demucs-onnx")
            if _module_available(python_cmd, "demucs"):
                print("   已自动改用 torch 版 demucs（质量一致，速度更快）")
                args.narration_method = "demucs"
            else:
                print("   请先 pip install demucs-onnx，或改用 --narration-method center / mute")
                sys.exit(1)

    # === ffmpeg 检测 ===
    has_ffmpeg = True
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True,
                       creationflags=_SUBPROC_FLAGS, timeout=5)
    except Exception:
        has_ffmpeg = False

    video_input = Path(args.video)

    if video_input.is_dir():
        # ================================================================
        #  批量模式: 扫描目录中所有视频, 串行处理
        # ================================================================
        videos = find_video_files(video_input)
        if not videos:
            print(f"❌ 目录中未找到视频文件 (支持格式: {', '.join(sorted(_VIDEO_EXTENSIONS))})")
            print(f"   目录: {video_input}")
            sys.exit(1)

        print("=" * 70)
        print(f"📂 批量模式: 在目录中找到 {len(videos)} 个视频文件, 将串行处理")
        print("=" * 70)
        for i, vp in enumerate(videos, 1):
            print(f"  [{i}] {Path(vp).name}")
        print()

        os.makedirs("tmp", exist_ok=True)
        list_file = os.path.join("tmp", "video_list.txt")
        with open(list_file, "w", encoding="utf-8") as f:
            for vp in videos:
                f.write(vp + "\n")

        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)

        original_raw_detections = args.raw_detections

        if args.skip_inference:
            print(f"\n  ⏭️  跳过批量推理 (--skip-inference), 直接对已有 JSONL 的视频做高光剪辑")
        else:
            batch_infer_cmd = _build_batch_infer_cmd(args, python_cmd, list_file)
            if not run_step(batch_infer_cmd,
                            "Step 1/2: RTMDet-Ins 推理 (批处理 via --video-list-file)",
                            note=f"模型仅加载一次, 共 {len(videos)} 个视频..."):
                print("⚠️ 批量推理部分失败, 将基于已有 jsonl 继续处理...")

        succeeded = 0
        failed_videos = []
        t_batch_start = time.time()

        for i, vp in enumerate(videos, 1):
            video_name = Path(vp).name
            print(f"\n{'#' * 70}")
            print(f"#  [{i}/{len(videos)}] 高光处理: {video_name}")
            print(f"{'#' * 70}")

            args.video = str(vp)
            args.raw_detections = original_raw_detections
            video_p = Path(vp)
            if args.output_dir:
                args.output = os.path.join(args.output_dir,
                                           f"{video_p.stem}_highlight{video_p.suffix}")
            else:
                args.output = None
            args.skip_inference = True

            work_dir = os.path.join(os.getcwd(), "inference_output", f"pipeline_{video_p.stem}")
            raw_detections_path = os.path.join(work_dir, "raw_detections.jsonl")
            if os.path.exists(raw_detections_path):
                try:
                    if _process_one_video(args, python_cmd, has_ffmpeg,
                                          video_index=i, video_total=len(videos)):
                        succeeded += 1
                    else:
                        failed_videos.append(video_name)
                        print(f"\n  ⚠️  [{i}/{len(videos)}] {video_name} 处理失败, 继续下一个...")
                except KeyboardInterrupt:
                    elapsed_min = (time.time() - t_batch_start) / 60.0
                    print(f"\n\n⚠️ 用户中断! 已处理 {i - 1}/{len(videos)} 个视频, "
                          f"成功 {succeeded} 个, ⏱️ 已耗时: {elapsed_min:.1f} min")
                    sys.exit(1)
            else:
                print(f"⚠️ 跳过高光: {raw_detections_path} 不存在")
                failed_videos.append(video_name)

        elapsed_min = (time.time() - t_batch_start) / 60.0
        print(f"\n{'=' * 70}")
        print(f"📊 批量处理完成!")
        print(f"{'=' * 70}")
        print(f"  总计: {len(videos)} 个视频")
        print(f"  成功: {succeeded} 个")
        print(f"  失败: {len(failed_videos)} 个")
        print(f"  总耗时: {elapsed_min:.1f} min")
        if failed_videos:
            print(f"\n  失败视频列表:")
            for name in failed_videos:
                print(f"    ❌ {name}")
        if args.output_dir:
            print(f"\n  输出目录: {args.output_dir}")
        print()
        sys.exit(0 if len(failed_videos) == 0 else 1)

    else:
        # ================================================================
        #  单视频模式
        # ================================================================
        if args.output is None:
            video_path = Path(args.video)
            default_dir = os.path.join(os.getcwd(), "inference_output",
                                       f"pipeline_{video_path.stem}")
            args.output = os.path.join(default_dir,
                                       f"{video_path.stem}_highlight{video_path.suffix}")
        if not _process_one_video(args, python_cmd, has_ffmpeg):
            sys.exit(1)


if __name__ == "__main__":
    main()
