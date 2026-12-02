#!/usr/bin/env python3
"""
run_pipeline.py — 一键流水线: YOLO 推理 → 高光特效剪辑

将 inference_video.py (YOLO 推理) 和 pingpong_highlight.py (特效高光)
串联为一条命令, 最少只需指定输入视频和输出名称。

流程:
    Step 1: YOLO 逐帧推理, 生成 raw_detections.jsonl
    Step 2: (可选, --remove-watermark) 在源视频上去水印, 之后才渲染特效
    Step 3: 球轨迹分析 + 回合检测 + 彗尾/粒子/迷你球台特效 → 高光集锦
    Step 4: (可选, --remove-narration) 只处理成片的音频, 去人声

    去水印必须在渲染特效之前: 否则默认区域会把迷你球台 / 雷达等 HUD 一起抹掉。

默认输出:
    所有文件放在 ./inference_output/pipeline_<视频名>/
    ├── <视频名>_highlight.mp4    ← 最终高光视频
    ├── raw_detections.jsonl      ← YOLO 检测日志
    └── ... (中间文件默认保留)

用法:
    python run_pipeline.py --video <输入视频>        # 单个视频
    python run_pipeline.py --video <视频目录>        # 批量处理目录中所有视频

示例:
    # 最简单: 只指定视频
    python run_pipeline.py --video match.mp4

    # 批量处理目录中所有视频 (串行)
    python run_pipeline.py --video ./videos/

    # 指定模型和参数
    python run_pipeline.py --video match.mp4 --model best.pt --batch-size 8 --imgsz 1280

    # 已有 JSONL, 跳过推理直接做高光
    python run_pipeline.py --video match.mp4 --skip-inference --raw-detections existing_log.jsonl

    # 批量跳过推理 (目录中每个视频均已有 inference_output/pipeline_<名>/raw_detections.jsonl)
    python run_pipeline.py --video ./videos/ --skip-inference

    # 运行后清理中间文件
    python run_pipeline.py --video match.mp4 --clean

    # 使用 conda 环境
    python run_pipeline.py --video match.mp4 --conda-env yolo26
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

SCRIPT_DIR = Path(__file__).resolve().parent
INFERENCE_SCRIPT = SCRIPT_DIR / "inference_video.py"
HIGHLIGHT_SCRIPT = SCRIPT_DIR / "pingpong_highlight.py"
WATERMARK_SCRIPT = SCRIPT_DIR / "remove_watermark.py"
NARRATION_SCRIPT = SCRIPT_DIR / "remove_narration.py"

_VIDEO_EXTENSIONS = {
    '.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv',
    '.wmv', '.m4v', '.mpg', '.mpeg', '.ts', '.3gp',
}


def get_python_cmd(conda_env=None):
    """返回运行 Python 的命令前缀列表。
    -u: 强制无缓冲 stdout/stderr (Windows 子进程关键)
    --live-stream: conda 下实时输出"""
    if conda_env:
        return ["conda", "run", "--live-stream", "-n", conda_env, "python", "-u"]
    return [sys.executable, "-u"]


def run_step(cmd, step_name, note=None):
    """运行一个子进程步骤, 管道逐行读取实时输出到终端。返回 bool 成功与否。"""
    print(f"\n{'=' * 60}")
    print(f"  {step_name}")
    print(f"{'=' * 60}")
    print(f"  → {' '.join(cmd)}")
    if note:
        print(f"  ⏳ {note}")
    print()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t_start = time.time()
    proc = None
    try:
        # Popen + PIPE: 彻底绕过 Windows 控制台 stdout 继承问题, 逐行实时打印
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROC_FLAGS,
        )

        for line in proc.stdout:  # type: ignore[union-attr] — PIPE 保证 stdout 非 None
            print(line, end="", flush=True)

        proc.wait()
        elapsed_min = (time.time() - t_start) / 60.0

        if proc.returncode != 0:
            print(f"\n  ❌ {step_name} 失败 (exit code {proc.returncode})")
            return False
        print(f"\n  ✅ {step_name} 完成  ⏱️ 耗时: {elapsed_min:.1f} min")
        return True

    except KeyboardInterrupt:
        if proc:
            proc.kill()
        elapsed_min = (time.time() - t_start) / 60.0
        print(f"\n  ⚠️ 用户中断  ⏱️ 已耗时: {elapsed_min:.1f} min")
        raise
    except Exception as e:
        if proc:
            proc.kill()
        elapsed_min = (time.time() - t_start) / 60.0
        print(f"\n  ❌ {step_name} 异常: {e}  ⏱️ 已耗时: {elapsed_min:.1f} min")
        return False


def find_video_files(directory):
    """在目录中查找所有视频文件（仅当前层级，不递归），按文件名排序。

    Args:
        directory: 目录路径 (str 或 Path)

    Returns:
        list[str]: 视频文件的绝对路径列表
    """
    videos = []
    try:
        for entry in sorted(os.scandir(str(directory)), key=lambda e: e.name.lower()):
            if (entry.is_file(follow_symlinks=False)
                    and Path(entry.name).suffix.lower() in _VIDEO_EXTENSIONS):
                videos.append(entry.path)
    except OSError as e:
        print(f"❌ 无法读取目录: {directory}: {e}")
    return videos


def _module_available(python_cmd, module):
    """用目标解释器探测模块是否可导入（兼容 --conda-env）"""
    try:
        proc = subprocess.run(
            python_cmd + ["-c", f"import {module}"],
            capture_output=True, timeout=60, creationflags=_SUBPROC_FLAGS)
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
    """对单个视频执行完整流水线 (推理 → 高光剪辑 → 可选去水印/去人声)。

    使用 args.video 作为输入视频路径。args.output 若为 None 则自动生成默认路径。
    不会调用 sys.exit，而是返回 bool 表示成功与否。

    Args:
        args: argparse.Namespace (video/output/work_dir/skip_inference 等所有参数)
        python_cmd: Python 命令前缀列表
        has_ffmpeg: ffmpeg 是否可用
        video_index: 批量模式下的当前索引 (1-based)，用于日志显示
        video_total: 批量模式下的视频总数

    Returns:
        bool: 流水线是否成功完成
    """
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

    # 确定 raw_detections 路径 (使用局部变量避免修改 args 影响后续视频)
    raw_detections_input = args.raw_detections

    if args.skip_inference:
        if not raw_detections_input:
            # 尝试自动查找 work-dir 下的 JSONL
            auto_jsonl = os.path.join(
                args.work_dir or os.path.join(os.getcwd(), "inference_output", f"pipeline_{video_path.stem}"),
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

    if args.skip_inference and not raw_detections_input:
        print(f"❌{batch_tag} --skip-inference 需要同时指定 --raw-detections")
        return False

    # === 工作目录 ===
    if args.work_dir:
        work_dir = args.work_dir
    else:
        work_dir = os.path.join(os.getcwd(), "inference_output", f"pipeline_{video_path.stem}")
    os.makedirs(work_dir, exist_ok=True)

    # === 确保输出目录存在 ===
    output_abs = os.path.abspath(output_path)
    output_dir = os.path.dirname(output_abs)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # === 打印信息 ===
    print("=" * 60)
    print(f"🏓  PingPong Pipeline{batch_tag}: 推理 → 高光")
    print("=" * 60)
    print(f"  输入视频:    {video_path}")
    print(f"  输出高光:    {output_abs}")
    print(f"  工作目录:    {work_dir}")
    print(f"  Python:      {'conda ' + args.conda_env if args.conda_env else sys.executable}")
    print(f"  ffmpeg:      {'✅ 可用' if has_ffmpeg else '⚠️ 未检测到 (部分功能受限)'}")
    print(f"  推理:        {'⏭️ 跳过' if args.skip_inference else '✅ 执行'}")
    print(f"  高光剪辑:    ✅ 执行")

    # ================================================================
    #  Step 1: YOLO 推理
    # ================================================================
    if args.skip_inference:
        raw_detections = raw_detections_input
        print(f"\n  ⏭️  跳过推理, 使用已有 JSONL: {raw_detections}")
    else:
        # 推理的输出是 work_dir/raw_detections.jsonl
        raw_detections = os.path.join(work_dir, "raw_detections.jsonl")

        infer_cmd = python_cmd + [str(INFERENCE_SCRIPT),
                                   "--video", str(video_path),
                                   "--output", work_dir]

        # 可选推理参数
        if args.model:
            infer_cmd += ["--model", args.model]
        if args.batch_size is not None:
            infer_cmd += ["--batch-size", str(args.batch_size)]
        if args.imgsz is not None:
            infer_cmd += ["--imgsz", str(args.imgsz)]
        if args.device is not None:
            infer_cmd += ["--device", args.device]
        if args.half:
            infer_cmd += ["--half"]
        infer_cmd += ["--end2end"] if args.end2end else ["--no-end2end"]
        if args.conf is not None:
            infer_cmd += ["--conf", str(args.conf)]
        if args.out_width is not None:
            infer_cmd += ["--out-width", str(args.out_width)]
        if args.encoder is not None:
            infer_cmd += ["--encoder", args.encoder]
        if args.remove_cfr:
            infer_cmd += ["--remove-cfr"]
        if args.iou is not None:
            infer_cmd += ["--iou", str(args.iou)]
        if args.conf_ball is not None:
            infer_cmd += ["--conf-ball", str(args.conf_ball)]
        if args.conf_player is not None:
            infer_cmd += ["--conf-player", str(args.conf_player)]
        if args.conf_racket is not None:
            infer_cmd += ["--conf-racket", str(args.conf_racket)]
        if args.conf_table is not None:
            infer_cmd += ["--conf-table", str(args.conf_table)]
        if args.conf_net is not None:
            infer_cmd += ["--conf-net", str(args.conf_net)]
        if args.log_flush_interval is not None:
            infer_cmd += ["--log-flush-interval", str(args.log_flush_interval)]
        if args.writer_backend is not None:
            infer_cmd += ["--writer-backend", args.writer_backend]
        if args.no_polygon:
            infer_cmd += ["--no-polygon"]
        if args.empty_cache_every is not None:
            infer_cmd += ["--empty-cache-every", str(args.empty_cache_every)]
        if args.conf_margin is not None:
            infer_cmd += ["--conf-margin", str(args.conf_margin)]
        if args.amf_quality is not None:
            infer_cmd += ["--amf-quality", args.amf_quality]
        if args.amf_qp is not None:
            infer_cmd += ["--amf-qp", str(args.amf_qp)]
        # 高光步骤只用 video_cfr.mp4, 用不到 pingpong_detection.mp4 → 默认跳过, 省 resize/叠加/画框/编码
        if not args.keep_detection_video:
            infer_cmd += ["--no-detection-video"]

        if not run_step(infer_cmd,
                         f"Step 1/{total_steps}: YOLO 推理 (inference_video.py)",
                         note="首次加载模型约需 30-60 秒 (import torch + ultralytics), 请耐心等待..."):
            print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
            return False

        if not os.path.exists(raw_detections):
            print(f"\n❌{batch_tag} 推理完成但未生成检测日志: {raw_detections}")
            return False

    # ================================================================
    #  Step 2: 可选去水印（必须在渲染特效之前）
    # ================================================================
    # 优先使用 CFR 转换后的视频 (时间戳与 JSONL 对齐), 不存在则用原始视频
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
                        note="在源视频上去水印，之后才渲染特效（不会抹掉迷你球台等 HUD）"):
            print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
            return False
        if not os.path.exists(clean_video):
            print(f"\n❌{batch_tag} 去水印未生成输出: {clean_video}")
            return False
        highlight_video = clean_video
        step_no += 1

    # ================================================================
    #  Step: 高光特效剪辑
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

    # 其余未识别参数原样透传给高光脚本, 这样 pingpong_highlight.py 新增参数
    # 不用改本文件也能直接用（拼错参数会由高光脚本报错）
    extra_hl_args = list(getattr(args, "extra_hl_args", None) or [])
    if extra_hl_args:
        print(f"  ℹ️  透传给高光脚本: {' '.join(extra_hl_args)}")
        hl_cmd += extra_hl_args

    if not run_step(hl_cmd, f"Step {step_no}/{total_steps}: 高光特效剪辑 (pingpong_highlight.py)"):
        print(f"\n❌{batch_tag} 流水线终止, 中间文件保留在: {work_dir}")
        return False
    step_no += 1

    if not os.path.exists(output_abs):
        print(f"\n❌{batch_tag} 剪辑完成但未生成输出: {output_abs}")
        return False

    # ================================================================
    #  可选后处理: 去人声 (只处理音频), 默认关闭
    # ================================================================
    if not _postprocess_narration(args, python_cmd, output_abs, work_dir,
                                  step_no, total_steps, batch_tag):
        print(f"\n❌{batch_tag} 去人声失败, 高光成片已保留: {output_abs}")
        return False

    # ================================================================
    #  清理
    # ================================================================
    if args.clean and not args.skip_inference:
        for fname in ["pingpong_detection.mp4", "video_cfr.mp4", "video_clean.mp4"]:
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
        description="一键流水线: YOLO 推理 + 高光特效剪辑",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run_pipeline.py --video match.mp4
  python run_pipeline.py --video ./videos/          # 批量处理目录中所有视频
  python run_pipeline.py --video match.mp4 --model best.pt --batch-size 8
  python run_pipeline.py --video match.mp4 --skip-inference --raw-detections log.jsonl
  python run_pipeline.py --video ./videos/ --skip-inference   # 批量跳过推理, 直接做高光
        """,
    )

    # === 必需参数 ===
    parser.add_argument("--video", "-v", required=True,
                        help="输入视频路径, 或包含多个视频的目录路径 (目录模式下串行处理所有视频)")
    parser.add_argument("--output", "-o", default=None,
                        help="输出高光视频路径。单视频模式默认: "
                             "inference_output/pipeline_<视频名>/<视频名>_highlight.<后缀>; "
                             "目录模式默认: 每个视频使用各自的默认路径")
    parser.add_argument("--output-dir", default=None,
                        help="批量模式下输出目录, 每个视频输出为 "
                             "<output-dir>/<视频名>_highlight.<后缀> (仅目录模式生效)")

    # === 推理参数 (传给 inference_video.py) ===
    parser.add_argument("--model", "-m", default=None,
                        help="YOLO 模型路径 (默认使用脚本内置默认值)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="推理批大小 (默认 4)")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="推理分辨率 (默认 960)")
    parser.add_argument("--device", default=None,
                        help="推理设备 (默认 0=GPU)")
    parser.add_argument("--half", action="store_true",
                        help="启用 FP16 推理加速")
    try:
        parser.add_argument("--end2end", action=argparse.BooleanOptionalAction, default=True,
                            help="推理走 NMS-free 头 (等价 nms=False), 默认开启, 与训练期评估口径一致; "
                                 "--no-end2end 回退到外部 NMS")
    except AttributeError:
        parser.add_argument("--end2end", dest="end2end", action="store_true")
        parser.add_argument("--no-end2end", dest="end2end", action="store_false")
        parser.set_defaults(end2end=True)
    parser.add_argument("--conf", type=float, default=None,
                        help="检测置信度阈值 (默认 0.30)")
    parser.add_argument("--iou", type=float, default=None,
                        help="NMS IoU 阈值 (默认 0.45)")
    parser.add_argument("--conf-ball", type=float, default=0.10,
                        help="乒乓球独立置信度阈值 (默认 0.10)")
    parser.add_argument("--conf-player", type=float, default=None,
                        help="球员独立置信度阈值")
    parser.add_argument("--conf-racket", type=float, default=None,
                        help="球拍独立置信度阈值")
    parser.add_argument("--conf-table", type=float, default=None,
                        help="球台独立置信度阈值")
    parser.add_argument("--conf-net", type=float, default=None,
                        help="球网独立置信度阈值")
    parser.add_argument("--out-width", type=int, default=None,
                        help="推理阶段输出的检测视频宽度 (默认 640)")
    parser.add_argument("--remove-cfr", action="store_true",
                        help="VFR→CFR 转换后删除中间文件")
    parser.add_argument("--log-flush-interval", type=float, default=None,
                        help="日志自动刷盘间隔秒数 (默认 0.5)")
    parser.add_argument("--writer-backend", default=None,
                        choices=["ffmpeg", "opencv"],
                        help="视频写入后端 (默认 ffmpeg)")
    parser.add_argument("--no-polygon", action="store_true",
                        help="跳过 polygon 输出")
    parser.add_argument("--empty-cache-every", type=int, default=None,
                        help="每 N 批清一次 GPU 缓存 (默认 200)")
    parser.add_argument("--conf-margin", type=float, default=None,
                        help="传给模型的 conf 裕量 (默认 0.05)")
    parser.add_argument("--amf-quality", default=None,
                        choices=["speed", "balanced", "quality"],
                        help="AMF -quality 参数 (默认 quality)")
    parser.add_argument("--amf-qp", type=int, default=None,
                        help="AMF CQP 量化参数 (默认 24)")
    parser.add_argument("--keep-detection-video", action="store_true",
                        help="保留推理阶段的检测可视化视频 pingpong_detection.mp4。"
                             "默认跳过 (高光步骤只用 video_cfr.mp4, 用不到它; 跳过可省掉 "
                             "resize/mask叠加/画框/编码, 明显提速)")

    # === 高光参数 (传给 pingpong_highlight.py) ===
    parser.add_argument("--output-height", type=int, default=None,
                        help="高光视频输出高度 (默认与输入视频一致)")
    parser.add_argument("--encoder", default=None,
                        help="高光视频编码器 (auto/libx264/h264_amf/hevc_amf)")
    parser.add_argument("--no-audio", action="store_true",
                        help="高光视频不保留原声")
    parser.add_argument("--cut", action=argparse.BooleanOptionalAction, default=True,
                        help="是否按回合剪辑（默认开启）。--no-cut 时整段视频加特效，"
                             "不裁掉捡球/短回合片段")
    parser.add_argument("--debug", action="store_true",
                        help="输出调试信息 (球台几何/落点坐标等)")
    parser.add_argument("--min-rally-seconds", type=float, default=None,
                        help="有效回合最小秒数 (传给 pingpong_highlight.py, 默认 1.5s)")
    parser.add_argument("--min-rally-frames", type=int, default=None,
                        help="[兼容旧命令] 有效回合最小帧数; 指定后优先于 --min-rally-seconds")
    parser.add_argument("--rally-start", choices=["bounce", "auto"], default=None,
                        help="回合起点判定: auto=落点不足时用「过网+活跃球」兜底开回合(默认); "
                             "bounce=仅两半台落点(旧行为)")
    parser.add_argument("--min-static-ball-count", type=int, default=None,
                        help="静止球过滤最少检测数 (默认 10)")
    parser.add_argument("--ball-conf", type=float, default=None,
                        help="高光阶段球检测置信度下限 (pingpong_highlight.py 的 --ball-conf, "
                             "默认 0.50)。注意: --conf-ball 是推理阶段的阈值, 二者不同")
    parser.add_argument("--pre-buffer", type=float, default=None,
                        help="每个回合前缓冲秒数 (默认 0.5)")
    parser.add_argument("--post-buffer", type=float, default=None,
                        help="每个回合后缓冲秒数 (默认 1.5)")
    parser.add_argument("--merge-gap", type=float, default=None,
                        help="相邻回合合并间隔秒数 (默认 2.0)")
    parser.add_argument("--corridor-margin", type=float, default=None,
                        help="长边走廊横向容差 (近端短边宽度比例, 默认 0.5)")
    parser.add_argument("--corridor-extend", type=float, default=None,
                        help="走廊纵向延伸倍数 (球台长度的倍数, 默认 1.2)")
    parser.add_argument("--max-jump-ratio", type=float, default=None,
                        help="轨迹追踪最大跳变比例 (相对图像对角线, 默认 0.05)")
    parser.add_argument("--out-of-table-timeout", type=float, default=None,
                        help="球持续出走廊该秒数则回合结束 (默认 3.0, 放高球可调大)")
    parser.add_argument("--no-bounce-timeout", type=float, default=None,
                        help="回合内球台连续该秒数无新落点则回合结束 (默认 3.0)")
    parser.add_argument("--rally-lost-timeout", type=float, default=None,
                        help="球连续丢失该秒数则以 ball_lost 结束回合 (默认 1.5)")
    parser.add_argument("--table-edge-tol", type=float, default=None,
                        help="球台四边等距带容差 px (默认 30, 排查用)")
    parser.add_argument("--fx-level", choices=["minimal", "normal", "max"], default=None,
                        help="特效强度 (默认 normal)")
    parser.add_argument("--trail-sec", type=float, default=None,
                        help="球残影停留时长秒数 (默认 0.3, <=0 关闭)")
    parser.add_argument("--prepend-fx", default=None,
                        help="黑幕前精彩集锦特效配置 (默认 all=全部特效(含 score 比分); "
                             "可填 legacy/none 或逗号分隔列表)")
    parser.add_argument("--main-fx", default=None,
                        help="黑幕后全局剪辑特效配置 (默认 trail,dust,mini_table,score,mini_radar,rally_counter; "
                             "可填 legacy/all/none 或逗号分隔列表; 去掉 score 即隐藏迷你球台比分)")
    parser.add_argument("--hit-impact-all", action="store_true",
                        help="调试: 正片也全渲染 hit_impact (精彩集锦默认已全渲染)")

    # === 后处理 (默认关闭; 高光成片之后执行) ===
    parser.add_argument("--remove-watermark", action="store_true",
                        help="高光成片后去除静态水印 (默认关闭)")
    parser.add_argument("--watermark-preset", default="overlay",
                        choices=["logo", "overlay", "all", "none"],
                        help="水印预设: overlay=右上角+底部信息条(默认), logo=仅右上角, all=再加比分显示, none=配合 --region")
    parser.add_argument("--watermark-method", default="delogo",
                        choices=["delogo", "inpaint"],
                        help="去水印算法: delogo(快, 默认) / inpaint(慢, 边缘更自然)")
    parser.add_argument("--watermark-region", action="append", default=None, metavar="X,Y,W,H",
                        help="自定义水印区域, 可重复; 与 --preset none 配合使用")
    parser.add_argument("--watermark-detect", action="store_true",
                        help="自动检测静态水印位置并应用 (脚本的 --detect --detect-apply)")
    parser.add_argument("--remove-narration", action="store_true",
                        help="高光成片后去除人声 (默认关闭)")
    parser.add_argument("--narration-method", default="demucs",
                        choices=["demucs", "demucs-onnx", "center", "mute"],
                        help="去人声方式: demucs(默认, torch) / demucs-onnx / center / mute")
    parser.add_argument("--narration-volume-gain", type=float, default=2.0,
                        help="去人声后的音量增益 (默认 2.0 = +6dB)")
    parser.add_argument("--narration-model", default="htdemucs",
                        help="demucs 模型名 (默认 htdemucs)")
    parser.add_argument("--narration-device", default="auto",
                        choices=["auto", "cuda", "cpu", "dml"],
                        help="demucs / demucs-onnx 设备 (默认 auto; demucs-onnx 的 auto = CPU)")
    parser.add_argument("--narration-residual", type=float, default=0.0,
                        help="demucs 反向残留比例 (默认 0)")
    parser.add_argument("--narration-onnx-precision", default="fp16weights",
                        choices=["fp16weights", "fp32"],
                        help="demucs-onnx 权重精度 (默认 fp16weights, 下载更小)")
    parser.add_argument("--narration-onnx-cache-dir", default=None,
                        help="demucs-onnx 模型缓存目录 (默认 HuggingFace 缓存)")

    # === 流水线控制 ===
    parser.add_argument("--work-dir", default=None,
                        help="中间文件目录 (默认: inference_output/pipeline_<视频名>/)")
    parser.add_argument("--clean", action="store_true",
                        help="运行后清理中间检测视频 (默认保留)")
    parser.add_argument("--skip-inference", action="store_true",
                        help="跳过推理步骤, 直接用已有 JSONL 做高光剪辑 (单视频与批量模式均支持)")
    parser.add_argument("--raw-detections", "-r", default=None,
                        help="已有检测日志路径 (配合 --skip-inference 使用, 单视频模式)")
    parser.add_argument("--conda-env", default=None,
                        help="conda 环境名 (默认使用当前 Python 解释器)")

    args, unknown = parser.parse_known_args()
    # 未识别的参数留给 pingpong_highlight.py（流水线只关心自己的参数）
    args.extra_hl_args = unknown

    # === 检查必要脚本 (只需一次) ===
    required_scripts = [(INFERENCE_SCRIPT, "inference_video.py"),
                        (HIGHLIGHT_SCRIPT, "pingpong_highlight.py")]
    if args.remove_watermark:
        required_scripts.append((WATERMARK_SCRIPT, "remove_watermark.py"))
    if args.remove_narration:
        required_scripts.append((NARRATION_SCRIPT, "remove_narration.py"))
    for script, name in required_scripts:
        if not script.exists():
            print(f"❌ 找不到 {name}: {script}")
            sys.exit(1)

    python_cmd = get_python_cmd(args.conda_env)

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

    # === ffmpeg 检测 (只需一次) ===
    has_ffmpeg = True
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True,
                       creationflags=_SUBPROC_FLAGS, timeout=5)
    except Exception:
        has_ffmpeg = False

    # === 判断是目录还是文件 ===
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

        # Step A: 写入视频列表文件用于批量推理
        os.makedirs("tmp", exist_ok=True)
        with open("tmp/video_list.txt", "w", encoding="utf-8") as f:
            for vp in videos:
                f.write(vp + "\n")

        # 确定输出目录
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)

        # 保存原始 raw_detections (用于每个视频重置)
        original_raw_detections = args.raw_detections

        # Step B: 构建批量推理命令 (仅执行一次, 模型加载一次)
        batch_infer_cmd = python_cmd + [str(INFERENCE_SCRIPT),
            "--video-list-file", "tmp/video_list.txt",
            "--output", "inference_output"]

        # 批量推理参数 (同 _process_one_video 中的推理参数)
        if args.model:
            batch_infer_cmd += ["--model", args.model]
        if args.batch_size is not None:
            batch_infer_cmd += ["--batch-size", str(args.batch_size)]
        if args.imgsz is not None:
            batch_infer_cmd += ["--imgsz", str(args.imgsz)]
        if args.device is not None:
            batch_infer_cmd += ["--device", args.device]
        if args.half:
            batch_infer_cmd += ["--half"]
        batch_infer_cmd += ["--end2end"] if args.end2end else ["--no-end2end"]
        if args.conf is not None:
            batch_infer_cmd += ["--conf", str(args.conf)]
        if args.out_width is not None:
            batch_infer_cmd += ["--out-width", str(args.out_width)]
        if args.encoder is not None:
            batch_infer_cmd += ["--encoder", args.encoder]
        if args.remove_cfr:
            batch_infer_cmd += ["--remove-cfr"]
        if args.iou is not None:
            batch_infer_cmd += ["--iou", str(args.iou)]
        if args.conf_ball is not None:
            batch_infer_cmd += ["--conf-ball", str(args.conf_ball)]
        if args.conf_player is not None:
            batch_infer_cmd += ["--conf-player", str(args.conf_player)]
        if args.conf_racket is not None:
            batch_infer_cmd += ["--conf-racket", str(args.conf_racket)]
        if args.conf_table is not None:
            batch_infer_cmd += ["--conf-table", str(args.conf_table)]
        if args.conf_net is not None:
            batch_infer_cmd += ["--conf-net", str(args.conf_net)]
        if args.log_flush_interval is not None:
            batch_infer_cmd += ["--log-flush-interval", str(args.log_flush_interval)]
        if args.writer_backend is not None:
            batch_infer_cmd += ["--writer-backend", args.writer_backend]
        if args.no_polygon:
            batch_infer_cmd += ["--no-polygon"]
        if args.empty_cache_every is not None:
            batch_infer_cmd += ["--empty-cache-every", str(args.empty_cache_every)]
        if args.conf_margin is not None:
            batch_infer_cmd += ["--conf-margin", str(args.conf_margin)]
        if args.amf_quality is not None:
            batch_infer_cmd += ["--amf-quality", args.amf_quality]
        if args.amf_qp is not None:
            batch_infer_cmd += ["--amf-qp", str(args.amf_qp)]
        if not args.keep_detection_video:
            batch_infer_cmd += ["--no-detection-video"]

        # 执行批量推理 (--skip-inference 时跳过, 直接对已有 JSONL 的视频做高光)
        if args.skip_inference:
            infer_args_present = any([
                args.model, args.batch_size is not None, args.imgsz is not None,
                args.device, args.half, args.conf is not None, args.out_width is not None,
                args.remove_cfr, args.iou is not None, args.log_flush_interval is not None,
                args.writer_backend, args.no_polygon, args.empty_cache_every is not None,
                args.conf_margin is not None, args.amf_quality, args.amf_qp is not None,
                args.conf_player is not None, args.conf_racket is not None,
                args.conf_table is not None, args.conf_net is not None,
            ])
            if infer_args_present:
                print("  ℹ️  --skip-inference 已指定, 推理参数将被忽略")
            print(f"\n  ⏭️  跳过批量推理 (--skip-inference), 直接对已有 JSONL 的视频做高光剪辑")
        else:
            if not run_step(batch_infer_cmd,
                            "Step 1/2: YOLO 推理 (批处理 via --video-list-file)",
                            note=f"模型仅加载一次, 共 {len(videos)} 个视频..."):
                print("⚠️ 批量推理部分失败, 将基于已有 jsonl 继续处理...")

        succeeded = 0
        failed_videos = []
        t_batch_start = time.time()

        # Step C: 逐视频高光处理 (跳过推理, 已在批处理中完成)
        for i, vp in enumerate(videos, 1):
            video_name = Path(vp).name
            print(f"\n{'#' * 70}")
            print(f"#  [{i}/{len(videos)}] 高光处理: {video_name}")
            print(f"{'#' * 70}")

            # 为当前视频设置参数
            args.video = str(vp)
            args.raw_detections = original_raw_detections  # 重置

            # 计算输出路径
            video_p = Path(vp)
            if args.output_dir:
                args.output = os.path.join(args.output_dir, f"{video_p.stem}_highlight{video_p.suffix}")
            else:
                args.output = None  # 使用默认路径

            # 跳过推理 (已在批处理中完成)
            args.skip_inference = True

            # 检查 JSONL 是否存在
            stem = Path(vp).stem
            work_dir = os.path.join(os.getcwd(), "inference_output", f"pipeline_{stem}")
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

        # ================================================================
        #  批量汇总
        # ================================================================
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
        #  单视频模式 (原始行为)
        # ================================================================
        # 默认 output
        if args.output is None:
            video_path = Path(args.video)
            default_dir = os.path.join(os.getcwd(), "inference_output", f"pipeline_{video_path.stem}")
            args.output = os.path.join(default_dir, f"{video_path.stem}_highlight{video_path.suffix}")

        if not _process_one_video(args, python_cmd, has_ffmpeg):
            sys.exit(1)


if __name__ == "__main__":
    main()
