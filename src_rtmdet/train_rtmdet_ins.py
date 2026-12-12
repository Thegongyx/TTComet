#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTMDet-Ins-S 乒乓球检测 + 实例分割微调训练脚本（现代 PyTorch + AMD ROCm / CUDA 兼容）
====================================================================================
特点：
  1. 基于「mmdet + mmcv-lite + torchvision.ops 补丁」，无需编译 mmcv C++ 扩展，
     直接运行在现代 PyTorch (2.6 ~ 2.13+ / ROCm 10.1+ / CUDA) 上，不降级任何环境。
  2. 直接复用现有 YOLO 数据集 (data.yaml + images/ + labels/)，自动在 tmp/ 下转为
     COCO 实例分割 JSON，不复制原图。
  3. 针对运动小目标（乒乓球）+ 中小规模数据集防过拟合的调优配方：
     - 较高默认分辨率 imgsz=960（保留 P3 stride=8 小目标特征，CLI 可改 640/800/1280）
     - 缩小下采样缩放区间 scale=(0.5, 1.5)（防止官方默认 0.1 把小乒乓球缩没）
     - Stage 1 启用 CachedMosaic + 禁用 MixUp（MixUp 半透明混合会破坏小目标边界）
     - FilterAnnotations(min_gt_bbox_wh=(1, 1)) 防止增强后的小乒乓球被误过滤
     - Stage 2 最后 close_mosaic=20 轮关闭 Mosaic 切换干净全图 + 温和尺度精调收尾
     - 冻结 CSPNeXt 前 freeze_stages=1 层 + AdamW weight_decay=0.05 + ExpMomentumEMA + 早停
  4. 双指标模型保存（对齐 src/train_pingpong_v2.py）：
     - 优先保存乒乓球 Box mAP50 最高模型：runs_rtmdet/<name>/weights/best_class_0_map50.pth
     - 同步保存乒乓球 Box mAP50-95 最高与 Seg mAP50 最高模型

用法示例 (conda 环境 rtmdet):
  # 冒烟验证（1 个训练 batch + 1 个推理 batch）
  conda run -n rtmdet python src-rtmdet/train_rtmdet_ins.py `
      --data train_data/all22_split/data.yaml --dry-run

  # 正式微调训练（默认参数已针对乒乓球小目标与防过拟合调优）
  conda run -n rtmdet python src-rtmdet/train_rtmdet_ins.py `
      --data train_data/all22_split/data.yaml --name rtmdet_ins_s_v1
"""

import argparse
import os
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# AMD ROCm / MIOpen 环境变量 (必须在 import torch 之前设置!)
# ---------------------------------------------------------------------------
_IS_WINDOWS = platform.system() == "Windows"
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
os.environ.setdefault("MIOPEN_USER_DB_PATH", _DEF_MIOPEN_CACHE)
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", _DEF_MIOPEN_CACHE)
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "NONE")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_TMP_DIR = _PROJECT_ROOT / "tmp"
_TMP_DIR.mkdir(exist_ok=True)

if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# 在 import mmdet / mmengine 前应用 mmcv-lite 兼容补丁
from mmcv_compat import apply_mmcv_compat  # noqa: E402

apply_mmcv_compat(verbose=True)

import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.runner import Runner  # noqa: E402

from custom_hooks import (  # noqa: E402, F401
    PingPongBestCheckpointHook,
    PingPongCocoMetric,
    SmallObjDynamicSoftLabelAssigner,
    WeightedRTMDetInsSepBNHead,
)
from yolo_to_coco import prepare_coco_dataset  # noqa: E402

_MODEL_PRESETS = {
    "tiny": dict(
        deepen_factor=0.167,
        widen_factor=0.375,
        neck_in_channels_3=[96, 192, 384],
        neck_in_channels_4=[48, 96, 192, 384],
        feat_channels=96,
        url=(
            "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
            "rtmdet-ins_tiny_8xb32-300e_coco/"
            "rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth"
        ),
        filename="rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth",
    ),
    "s": dict(
        deepen_factor=0.33,
        widen_factor=0.5,
        neck_in_channels_3=[128, 256, 512],
        neck_in_channels_4=[64, 128, 256, 512],
        feat_channels=128,
        url=(
            "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
            "rtmdet-ins_s_8xb32-300e_coco/"
            "rtmdet-ins_s_8xb32-300e_coco_20221121_212604-fdc5d7ec.pth"
        ),
        filename="rtmdet-ins_s_8xb32-300e_coco_20221121_212604-fdc5d7ec.pth",
    ),
}


def _exit(code: int) -> None:
    """干净退出（Windows 下用 TerminateProcess 规避 ROCm/MIOpen DLL 卸载卡死）。"""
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
            k32.TerminateProcess(k32.GetCurrentProcess(), int(code))
        except Exception:
            pass
    os._exit(int(code))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="RTMDet-Ins-S 乒乓球检测+分割微调训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # 数据与输出
    ap.add_argument(
        "--data",
        type=str,
        default=str(_PROJECT_ROOT / "train_data" / "all22_split" / "data.yaml"),
        help="YOLO data.yaml 路径",
    )
    ap.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help=f"预训练权重路径（默认按 --size 自动下载至 {_PROJECT_ROOT / 'models'}）",
    )
    ap.add_argument(
        "--load-from",
        dest="load_from",
        type=str,
        default=None,
        help=(
            "热启动：直接按 state_dict 加载已训练权重并跳过 P2 迁移映射。"
            "适合用本脚本自己训练出的 P2-Box/P3-Mask checkpoint 继续微调；"
            "官方 3 层 COCO 权重请用 --pretrained。与 --resume 互斥。"
        ),
    )
    ap.add_argument("--name", type=str, default="rtmdet_ins_s_v1", help="实验名称")
    ap.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录（默认: runs_rtmdet/<name>）",
    )
    ap.add_argument(
        "--rebuild-coco",
        action="store_true",
        help="强制重新生成 COCO JSON 缓存",
    )

    # 训练超参
    ap.add_argument("--epochs", type=int, default=300, help="总训练轮数（默认 300）")
    ap.add_argument("--batch", type=int, default=8, help="单步 batch size（默认 8）")
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=2,
        help="梯度累积步数（默认 2，等效 batch = batch * grad_accum = 16）",
    )
    ap.add_argument(
        "--size",
        "--model-size",
        dest="size",
        choices=["tiny", "s"],
        default="s",
        help="模型规格: tiny (~5M) 或 s (~10M)，默认 s",
    )
    ap.add_argument(
        "--imgsz",
        type=str,
        default="960x544",
        help="训练/推理输入分辨率（默认 960x544；支持 WxH 如 960x544 或单值方形如 960，宽高均须为 32 的倍数）",
    )
    ap.add_argument(
        "--p2",
        action="store_true",
        help="启用 P2 (stride=4) 四层高分辨率检测与分割头 [4, 8, 16, 32]，960 分辨率下对极小乒乓球 0%% 丢球",
    )
    ap.add_argument(
        "--decoupled-mask",
        action="store_true",
        help="方案 2 解耦架构：配合 --p2 时 Box 分支走 P2~P5 [4,8,16,32]，Mask 分支仅接 P3~P5 [8,16,32]（更快且完整保留 3 层 COCO 掩码权重）",
    )
    ap.add_argument(
        "--mask-classes",
        type=str,
        default="",
        help="仅对指定类别计算 Mask 损失与推理 Mask 解码（逗号分隔类别名或 ID，如 '球桌,球网'；留空=全类别）",
    )
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 进程数（默认 4）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")

    # 优化器与正则化（防过拟合）
    ap.add_argument("--lr", type=float, default=5e-4, help="AdamW 初始学习率（默认 5e-4）")
    ap.add_argument("--weight-decay", type=float, default=0.005, help="权重衰减（默认 0.005）")
    ap.add_argument("--warmup-epochs", type=int, default=5, help="线性预热轮数（默认 5）")
    ap.add_argument(
        "--freeze-stages",
        type=int,
        default=-1,
        choices=[-1, 0, 1, 2, 3, 4],
        help="冻结 CSPNeXt 前 N 个 stage（-1=全部解冻包括stem，对齐YOLO；0=仅冻stem；默认 -1）",
    )

    # 小目标增强控制
    ap.add_argument("--scale-min", type=float, default=0.6, help="RandomResize 最小尺度（默认 0.6）")
    ap.add_argument("--scale-max", type=float, default=1.5, help="RandomResize 最大尺度（默认 1.5）")
    ap.add_argument(
        "--close-mosaic",
        type=int,
        default=30,
        help="最后 N 个 epoch 关闭 Mosaic 切换至干净全图微调（默认 30）",
    )
    try:
        bool_act = argparse.BooleanOptionalAction
        ap.add_argument("--mosaic", action=bool_act, default=True, help="Stage 1 是否启用 CachedMosaic")
        ap.add_argument("--mixup", action=bool_act, default=False, help="是否启用 CachedMixUp（小目标默认关闭）")
        ap.add_argument("--ema", action=bool_act, default=True, help="是否启用 ExpMomentumEMA（默认开启）")
        ap.add_argument("--amp", action=bool_act, default=True, help="是否启用 FP16 混合精度训练（默认开启）")
    except AttributeError:
        ap.add_argument("--mosaic", dest="mosaic", action="store_true", default=True)
        ap.add_argument("--no-mosaic", dest="mosaic", action="store_false")
        ap.add_argument("--mixup", dest="mixup", action="store_true", default=False)
        ap.add_argument("--ema", dest="ema", action="store_true", default=True)
        ap.add_argument("--no-ema", dest="ema", action="store_false")
        ap.add_argument("--amp", dest="amp", action="store_true", default=True)
        ap.add_argument("--no-amp", dest="amp", action="store_false")

    # 评估与早停
    ap.add_argument("--val-interval", type=int, default=2, help="Stage 1 验证间隔轮数（默认 2）")
    ap.add_argument("--patience", type=int, default=50, help="乒乓球 mAP50 早停耐心（按验证次数计，默认 50）")
    ap.add_argument(
        "--class-weight",
        type=float,
        default=5.0,
        help="目标类别（乒乓球）正样本 Cls/BBox/Mask 损失权重倍率（默认 5.0；1.0 关闭）",
    )
    ap.add_argument(
        "--best-class",
        type=int,
        default=-2,
        help="优先追踪最优的类别 ID（-2 自动识别'乒乓球'，-1 关闭）",
    )

    # 断点与冒烟
    ap.add_argument("--resume", type=str, default=None, help="断点续训的 checkpoint 路径")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="冒烟测试：跑通数据转换、权重加载、1 个训练 batch (forward+backward) 与 1 个验证推理 batch",
    )
    return ap.parse_args()


def ensure_pretrained_weights(pretrained_arg: str | None, model_size: str = "s") -> Path:
    """确认预训练权重存在，缺失时自动下载对应规格的官方 COCO RTMDet-Ins checkpoint。"""
    if pretrained_arg:
        p = Path(pretrained_arg).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"指定的预训练权重不存在: {p}")
        return p

    preset = _MODEL_PRESETS[model_size]
    dst = _PROJECT_ROOT / "models" / preset["filename"]
    url = preset["url"]
    if dst.is_file() and dst.stat().st_size > 10_000_000:
        print(f"✅ 复用本地预训练权重: {dst}")
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dl = dst.with_suffix(".pth.part")
    print(f"⬇️ 正在下载官方 RTMDet-Ins-{model_size.upper()} COCO 预训练权重...")
    print(f"   URL: {url}")
    print(f"   保存: {dst}")

    def _reporthook(block_num, block_size, total_size):
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = done * 100.0 / total_size
        if block_num % 100 == 0 or done >= total_size:
            print(f"\r   进度: {pct:5.1f}% ({done / 1024 / 1024:.1f}/{total_size / 1024 / 1024:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, str(tmp_dl), reporthook=_reporthook)
    print()
    shutil.move(str(tmp_dl), str(dst))
    print(f"✅ 下载完成: {dst}")
    return dst


def parse_imgsz(raw: str | int) -> tuple[int, int]:
    """解析输入分辨率，返回 (width, height)；支持 '960x544'/'960*544'/'960,544' 或单值方形 '960'。"""
    s = str(raw).strip()
    if not s:
        raise ValueError("--imgsz 不能为空（示例: 960x544 或 960）")
    normalized = s.lower().replace("×", "x").replace("*", "x").replace(",", "x")
    parts = [p.strip() for p in normalized.split("x")]
    if len(parts) == 1:
        try:
            w = h = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"--imgsz='{raw}' 格式无效（示例: 960x544 或 960）") from exc
    elif len(parts) == 2 and all(parts):
        try:
            w, h = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"--imgsz='{raw}' 格式无效（示例: 960x544 或 960）") from exc
    else:
        raise ValueError(f"--imgsz='{raw}' 格式无效，请使用 WxH（如 960x544）或单值（如 960）")

    if w <= 0 or h <= 0 or w % 32 != 0 or h % 32 != 0:
        raise ValueError(
            f"--imgsz={w}x{h} 的宽高必须为正整数且均为 32 的倍数（如 960x544 / 960 / 1280x736）"
        )
    return w, h


def parse_mask_class_ids(mask_classes_arg: str, class_names: list[str]) -> list[int] | None:
    """将 '--mask-classes' 字符串（如 '球桌,球网' 或 '4,5'）解析为类别 ID 列表。"""
    raw = (mask_classes_arg or "").strip()
    if not raw:
        return None
    ids = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        if tok.isdigit():
            cid = int(tok)
            if cid < 0 or cid >= len(class_names):
                raise ValueError(f"--mask-classes 类别 ID 越界: {cid} (总类别数={len(class_names)})")
            ids.append(cid)
        elif tok in class_names:
            ids.append(class_names.index(tok))
        else:
            raise ValueError(f"--mask-classes 未在 data.yaml names 中找到 '{tok}' (可选: {class_names})")
    # 去重保序
    return list(dict.fromkeys(ids)) if ids else None


def prepare_p2_pretrained_checkpoint(
    src_path: Path, dst_path: Path, decoupled_mask: bool = False
) -> Path:
    """
    将官方 3 层 [8, 16, 32] COCO 预训练权重映射到 P2 四层 [4, 8, 16, 32] 结构：
      - backbone.* / neck.reduce_layers.{0,1} / neck.top_down_blocks.{0,1} 原样保留
      - neck.downsamples.{0,1} / bottom_up_blocks.{0,1} / out_convs.{0,1,2} 平移为 .{1,2(,3)}
      - bbox_head.{cls_convs,reg_convs,rtm_reg}.{0,1,2} 平移为 .{1,2,3} 并克隆 .0 热启动 P2
      - 若 decoupled_mask=True（方案 2）：
          kernel_convs / rtm_kernel / mask_head (含 fusion_conv 384->128) **全部原样无损复制**，
          直接对齐 P3~P5 三层掩码头；
        否则（完整 P2）：
          kernel_convs / rtm_kernel 平移并用 P3 热启动 P2，fusion_conv (384->512) 前 128 通道置零。
    """
    ckpt = torch.load(str(src_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    new_sd = {}

    def _shift_idx(key: str, prefix: str, shift: int = 1) -> str | None:
        if not key.startswith(prefix):
            return None
        rest = key[len(prefix) :]
        dot = rest.find(".")
        if dot <= 0:
            return None
        idx_str = rest[:dot]
        if not idx_str.isdigit():
            return None
        return f"{prefix}{int(idx_str) + shift}{rest[dot:]}"

    box_shift_prefixes = (
        "bbox_head.cls_convs.",
        "bbox_head.reg_convs.",
        "bbox_head.rtm_reg.",
    )
    mask_shift_prefixes = (
        "bbox_head.kernel_convs.",
        "bbox_head.rtm_kernel.",
    )

    for k, v in sd.items():
        if k.startswith("bbox_head.rtm_cls."):
            # 80 类 COCO 分类输出跳过，交由模型按目标类别数初始化
            continue

        if k.startswith("backbone."):
            new_sd[k] = v.clone()
            continue

        if k.startswith("neck.reduce_layers.") or k.startswith("neck.top_down_blocks."):
            new_sd[k] = v.clone()
            continue

        mapped = (
            _shift_idx(k, "neck.downsamples.", 1)
            or _shift_idx(k, "neck.bottom_up_blocks.", 1)
            or _shift_idx(k, "neck.out_convs.", 1)
        )
        if mapped is not None:
            new_sd[mapped] = v.clone()
            continue

        shifted_done = False
        for hp in box_shift_prefixes:
            head_mapped = _shift_idx(k, hp, 1)
            if head_mapped is not None:
                new_sd[head_mapped] = v.clone()
                if k.startswith(f"{hp}0."):
                    new_sd[k] = v.clone()
                shifted_done = True
                break
        if shifted_done:
            continue

        if decoupled_mask:
            # 方案 2 解耦掩码头：kernel_convs / rtm_kernel / mask_head 均为 3 层 (P3~P5)，100% 原样继承
            if (
                k.startswith("bbox_head.kernel_convs.")
                or k.startswith("bbox_head.rtm_kernel.")
                or k.startswith("bbox_head.mask_head.")
            ):
                new_sd[k] = v.clone()
            continue

        for hp in mask_shift_prefixes:
            head_mapped = _shift_idx(k, hp, 1)
            if head_mapped is not None:
                new_sd[head_mapped] = v.clone()
                if k.startswith(f"{hp}0."):
                    new_sd[k] = v.clone()
                shifted_done = True
                break
        if shifted_done:
            continue

        if k == "bbox_head.mask_head.fusion_conv.weight":
            # 原 shape: (ch, ch*3, 1, 1) -> P2 四层 shape: (ch, ch*4, 1, 1)
            ch = v.shape[0]
            w_new = torch.zeros(
                (ch, v.shape[1] + ch, v.shape[2], v.shape[3]),
                dtype=v.dtype,
            )
            w_new[:, ch:, :, :] = v.clone()
            new_sd[k] = w_new
            continue

        if k.startswith("bbox_head.mask_head."):
            new_sd[k] = v.clone()
            continue

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": new_sd}, str(dst_path))
    mode_tag = "P2-Box/P3-Mask 解耦" if decoupled_mask else "P2 全四层"
    print(f"🧩 已生成 {mode_tag} 迁移预训练权重 ({len(new_sd)} tensors): {dst_path}")
    return dst_path


def build_rtmdet_ins_s_config(
    args: argparse.Namespace,
    coco_info: dict,
    work_dir: Path,
    pretrained_path: Path,
    track_class_id: int,
    mask_class_ids: list[int] | None = None,
    img_scale: tuple[int, int] | None = None,
) -> Config:
    """构建适配单卡现代 PyTorch + 小目标乒乓球的 RTMDet-Ins-S 完整 MMEngine Config。"""
    class_names = tuple(coco_info["class_names"])
    nc = len(class_names)
    if img_scale is None:
        img_scale = parse_imgsz(args.imgsz)
    img_w, img_h = img_scale
    img_scale = (img_w, img_h)
    close_mosaic = max(0, min(args.close_mosaic, max(0, args.epochs - 1)))
    stage2_start = max(1, args.epochs - close_mosaic)

    # 仅包含纯 Python/PyTorch 单卡兼容的 BN（把官方 SyncBN 替换为 BN）
    norm_cfg = dict(type="BN", requires_grad=True)

    # --- 数据流水线 ---
    backend_args = None
    train_pipeline_stage1 = [
        dict(type="LoadImageFromFile", backend_args=backend_args),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True, poly2mask=False),
    ]
    if args.mosaic:
        train_pipeline_stage1.append(
            dict(
                type="CachedMosaic",
                img_scale=img_scale,
                pad_val=114.0,
                max_cached_images=20,
                random_pop=False,
            )
        )
    train_pipeline_stage1.extend(
        [
            dict(
                type="RandomResize",
                scale=(img_w * 2, img_h * 2) if args.mosaic else img_scale,
                ratio_range=(args.scale_min, args.scale_max),
                keep_ratio=True,
            ),
            dict(
                type="RandomCrop",
                crop_size=img_scale,
                allow_negative_crop=True,
                recompute_bbox=True,
            ),
            dict(type="YOLOXHSVRandomAug"),
            dict(type="RandomFlip", prob=0.5, direction="horizontal"),
            dict(type="Pad", size=img_scale, pad_val=dict(img=(114, 114, 114))),
        ]
    )
    if args.mixup:
        train_pipeline_stage1.append(
            dict(
                type="CachedMixUp",
                img_scale=img_scale,
                ratio_range=(1.0, 1.0),
                max_cached_images=10,
                pad_val=(114, 114, 114),
            )
        )
    train_pipeline_stage1.extend(
        [
            dict(type="FilterAnnotations", min_gt_bbox_wh=(1, 1)),
            dict(type="PackDetInputs"),
        ]
    )

    # Stage 2：关闭 Mosaic，温和尺度微调，精细拟合小目标与掩码边界
    train_pipeline_stage2 = [
        dict(type="LoadImageFromFile", backend_args=backend_args),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True, poly2mask=False),
        dict(
            type="RandomResize",
            scale=img_scale,
            ratio_range=(max(0.75, args.scale_min), min(1.25, args.scale_max)),
            keep_ratio=True,
        ),
        dict(
            type="RandomCrop",
            crop_size=img_scale,
            allow_negative_crop=True,
            recompute_bbox=True,
        ),
        dict(type="YOLOXHSVRandomAug"),
        dict(type="RandomFlip", prob=0.5, direction="horizontal"),
        dict(type="Pad", size=img_scale, pad_val=dict(img=(114, 114, 114))),
        dict(type="FilterAnnotations", min_gt_bbox_wh=(1, 1)),
        dict(type="PackDetInputs"),
    ]

    val_pipeline = [
        dict(type="LoadImageFromFile", backend_args=backend_args),
        dict(type="Resize", scale=img_scale, keep_ratio=True),
        dict(type="Pad", size=img_scale, pad_val=dict(img=(114, 114, 114))),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(
            type="PackDetInputs",
            meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
        ),
    ]

    metainfo = dict(classes=class_names)

    # --- RTMDet-Ins-S 模型定义 ---
    model = dict(
        type="RTMDet",
        data_preprocessor=dict(
            type="DetDataPreprocessor",
            mean=[103.53, 116.28, 123.675],
            std=[57.375, 57.12, 58.395],
            bgr_to_rgb=False,
            batch_augments=None,
        ),
        backbone=dict(
            type="CSPNeXt",
            arch="P5",
            expand_ratio=0.5,
            deepen_factor=_MODEL_PRESETS[args.size]["deepen_factor"],
            widen_factor=_MODEL_PRESETS[args.size]["widen_factor"],
            out_indices=(1, 2, 3, 4) if args.p2 else (2, 3, 4),
            channel_attention=True,
            frozen_stages=args.freeze_stages,
            norm_eval=False,
            norm_cfg=norm_cfg,
            act_cfg=dict(type="SiLU", inplace=True),
        ),
        neck=dict(
            type="CSPNeXtPAFPN",
            in_channels=(
                _MODEL_PRESETS[args.size]["neck_in_channels_4"]
                if args.p2
                else _MODEL_PRESETS[args.size]["neck_in_channels_3"]
            ),
            out_channels=_MODEL_PRESETS[args.size]["feat_channels"],
            num_csp_blocks=1,
            expand_ratio=0.5,
            norm_cfg=norm_cfg,
            act_cfg=dict(type="SiLU", inplace=True),
        ),
        bbox_head=dict(
            type="WeightedRTMDetInsSepBNHead",
            focus_class_id=track_class_id if (track_class_id is not None and track_class_id >= 0) else -1,
            focus_class_weight=args.class_weight,
            mask_start_level=1 if (args.p2 and args.decoupled_mask) else 0,
            mask_class_ids=mask_class_ids,
            num_classes=nc,
            in_channels=_MODEL_PRESETS[args.size]["feat_channels"],
            stacked_convs=2,
            share_conv=True,
            pred_kernel_size=1,
            feat_channels=_MODEL_PRESETS[args.size]["feat_channels"],
            act_cfg=dict(type="SiLU", inplace=True),
            norm_cfg=norm_cfg,
            anchor_generator=dict(
                type="MlvlPointGenerator",
                offset=0,
                strides=[4, 8, 16, 32] if args.p2 else [8, 16, 32],
            ),
            bbox_coder=dict(type="DistancePointBBoxCoder"),
            loss_cls=dict(
                type="QualityFocalLoss",
                use_sigmoid=True,
                beta=2.0,
                loss_weight=1.0,
            ),
            loss_bbox=dict(type="GIoULoss", loss_weight=2.0),
            loss_mask=dict(
                type="DiceLoss",
                loss_weight=2.0,
                eps=5e-6,
                reduction="mean",
            ),
        ),
        train_cfg=dict(
            assigner=dict(
                type="SmallObjDynamicSoftLabelAssigner",
                topk=13,
                fallback_topk=4,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        test_cfg=dict(
            nms_pre=1000,
            min_bbox_size=0,
            score_thr=0.05,
            nms=dict(type="nms", iou_threshold=0.6),
            max_per_img=100,
            mask_thr_binary=0.5,
        ),
    )

    # --- DataLoader ---
    train_dataloader = dict(
        batch_size=args.batch,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
        sampler=dict(type="DefaultSampler", shuffle=True),
        dataset=dict(
            type="CocoDataset",
            metainfo=metainfo,
            data_root=str(coco_info["train_img_dir"]),
            ann_file=str(coco_info["train_json"]),
            data_prefix=dict(img=""),
            filter_cfg=dict(filter_empty_gt=True, min_size=1),
            pipeline=train_pipeline_stage1,
            backend_args=backend_args,
        ),
    )

    val_dataloader = dict(
        batch_size=max(1, min(args.batch, 8)),
        num_workers=max(1, min(args.workers, 2)),
        persistent_workers=args.workers > 0,
        drop_last=False,
        sampler=dict(type="DefaultSampler", shuffle=False),
        dataset=dict(
            type="CocoDataset",
            metainfo=metainfo,
            data_root=str(coco_info["val_img_dir"]),
            ann_file=str(coco_info["val_json"]),
            data_prefix=dict(img=""),
            test_mode=True,
            pipeline=val_pipeline,
            backend_args=backend_args,
        ),
    )

    val_evaluator = dict(
        type="PingPongCocoMetric",
        ann_file=str(coco_info["val_json"]),
        metric=["bbox", "segm"],
        format_only=False,
        classwise=True,
        backend_args=backend_args,
    )

    # --- 优化器与调度器 ---
    if args.amp:
        optim_wrapper = dict(
            type="AmpOptimWrapper",
            loss_scale="dynamic",
            accumulative_counts=max(1, args.grad_accum),
            optimizer=dict(type="AdamW", lr=args.lr, weight_decay=args.weight_decay),
            paramwise_cfg=dict(
                norm_decay_mult=0,
                bias_decay_mult=0,
                bypass_duplicate=True,
            ),
            clip_grad=dict(max_norm=35, norm_type=2),
        )
    else:
        optim_wrapper = dict(
            type="OptimWrapper",
            accumulative_counts=max(1, args.grad_accum),
            optimizer=dict(type="AdamW", lr=args.lr, weight_decay=args.weight_decay),
            paramwise_cfg=dict(
                norm_decay_mult=0,
                bias_decay_mult=0,
                bypass_duplicate=True,
            ),
            clip_grad=dict(max_norm=35, norm_type=2),
        )

    param_scheduler = [
        dict(
            type="LinearLR",
            start_factor=1e-4,
            by_epoch=True,
            begin=0,
            end=max(1, args.warmup_epochs),
            convert_to_iter_based=True,
        ),
        dict(
            type="CosineAnnealingLR",
            eta_min=args.lr * 0.05,
            begin=max(1, args.epochs // 2),
            end=args.epochs,
            T_max=max(1, args.epochs - max(1, args.epochs // 2)),
            by_epoch=True,
            convert_to_iter_based=True,
        ),
    ]

    # --- Hooks ---
    custom_hooks = [
        dict(
            type="PipelineSwitchHook",
            switch_epoch=stage2_start,
            switch_pipeline=train_pipeline_stage2,
        ),
    ]
    if args.ema:
        custom_hooks.append(
            dict(
                type="EMAHook",
                ema_type="ExpMomentumEMA",
                momentum=0.001,
                gamma=1000,
                update_buffers=True,
                priority=49,
            )
        )
    if track_class_id is not None and track_class_id >= 0:
        custom_hooks.append(
            dict(
                type="PingPongBestCheckpointHook",
                class_names=list(class_names),
                track_class_id=track_class_id,
                prefix="coco",
                patience=args.patience,
                stage2_start=stage2_start,
                mask_class_ids=mask_class_ids,
            )
        )

    default_hooks = dict(
        timer=dict(type="IterTimerHook"),
        logger=dict(type="LoggerHook", interval=20),
        param_scheduler=dict(type="ParamSchedulerHook"),
        checkpoint=dict(
            type="CheckpointHook",
            interval=max(5, args.val_interval),
            max_keep_ckpts=2,
            save_best="coco/bbox_mAP_50",
            rule="greater",
        ),
        sampler_seed=dict(type="DistSamplerSeedHook"),
    )

    cfg_dict = dict(
        default_scope="mmdet",
        work_dir=str(work_dir),
        load_from=str(pretrained_path),
        resume=bool(args.resume),
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=val_dataloader,
        val_evaluator=val_evaluator,
        test_evaluator=val_evaluator,
        train_cfg=dict(
            type="EpochBasedTrainLoop",
            max_epochs=args.epochs,
            val_interval=args.val_interval,
            dynamic_intervals=[(stage2_start, 1)],
        ),
        val_cfg=dict(type="ValLoop"),
        test_cfg=dict(type="TestLoop"),
        optim_wrapper=optim_wrapper,
        param_scheduler=param_scheduler,
        default_hooks=default_hooks,
        custom_hooks=custom_hooks,
        env_cfg=dict(
            cudnn_benchmark=False,
            mp_cfg=dict(mp_start_method="spawn" if _IS_WINDOWS else "fork", opencv_num_threads=0),
            dist_cfg=dict(backend="gloo" if _IS_WINDOWS else "nccl"),
        ),
        log_processor=dict(type="LogProcessor", window_size=20, by_epoch=True),
        log_level="INFO",
        randomness=dict(seed=args.seed, deterministic=False),
    )

    if args.resume:
        cfg_dict["load_from"] = args.resume

    return Config(cfg_dict)


def run_dry_smoke_test(runner: Runner) -> None:
    """
    冒烟验证：
      1. 从 train_dataloader 取 1 个真实 batch 走 forward + loss + backward
      2. 从 val_dataloader 取 1 个真实 batch 走 predict（触发 torchvision.ops.batched_nms + mask 解码）
    """
    print("\n" + "=" * 72)
    print("🧪 [--dry-run] 开始全链路冒烟测试 (1 train batch + 1 val predict)...")
    print("=" * 72)

    runner.call_hook("before_run")
    runner.load_or_resume()
    optim_wrapper = runner.build_optim_wrapper(runner.optim_wrapper)
    model = runner.model
    model.train()

    train_batch = next(iter(runner.train_dataloader))
    data_processed = model.data_preprocessor(train_batch, training=True)
    losses = model(**data_processed, mode="loss")

    loss_summary = {}
    total_loss = 0.0
    for k, v in losses.items():
        if isinstance(v, (list, tuple)):
            t = sum(x.mean() for x in v)
        else:
            t = v.mean()
        loss_summary[k] = float(t.detach().cpu())
        total_loss = total_loss + t

    if not torch.isfinite(total_loss):
        raise RuntimeError(f"冒烟测试 loss 非法 (NaN/Inf): {loss_summary}")

    optim_wrapper.update_params(total_loss)
    print(
        f"✅ [1/2] 训练前向+反向通过! inputs shape={tuple(data_processed['inputs'].shape)}, "
        f"total_loss={float(total_loss.detach().cpu()):.4f}"
    )
    for k, val in loss_summary.items():
        print(f"       {k}: {val:.4f}")

    model.eval()
    val_batch = next(iter(runner.val_dataloader))
    with torch.no_grad():
        val_processed = model.data_preprocessor(val_batch, training=False)
        preds = model(**val_processed, mode="predict")

    sample0 = preds[0]
    inst = sample0.pred_instances
    n_det = len(inst.bboxes) if hasattr(inst, "bboxes") else 0
    has_masks = hasattr(inst, "masks")
    mask_shape = tuple(inst.masks.shape) if has_masks else None
    non_empty_cls = []
    if has_masks and n_det > 0:
        non_empty_mask = inst.masks.flatten(1).any(dim=1)
        non_empty_cls = sorted(set(int(x) for x in inst.labels[non_empty_mask].tolist()))
    print(
        f"✅ [2/2] 推理+batched_nms+掩码解码通过! val inputs shape={tuple(val_processed['inputs'].shape)}, "
        f"检出数={n_det}, masks shape={mask_shape}, 非空掩码类别ID={non_empty_cls}"
    )
    print("=" * 72)
    print("🎉 冒烟测试全部通过！环境、数据集、预训练权重、检测与分割训练链路均正常。")
    print("=" * 72)


def main() -> None:
    args = parse_args()

    if args.resume and args.load_from:
        print("❌ --resume 与 --load-from 互斥：断点续训请用 --resume，热启动请用 --load-from")
        _exit(1)

    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.is_file():
        print(f"❌ 找不到 data.yaml: {data_yaml}")
        _exit(1)

    try:
        img_w, img_h = parse_imgsz(args.imgsz)
    except ValueError as e:
        print(f"❌ {e}")
        _exit(1)

    work_dir = (
        Path(args.output).resolve()
        if args.output
        else (_PROJECT_ROOT / "runs_rtmdet" / args.name).resolve()
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("🏓 RTMDet-Ins-S 乒乓球检测 + 分割微调训练")
    print("=" * 72)
    print(f"PyTorch     : {torch.__version__}")
    print(f"GPU 可用    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}     : {torch.cuda.get_device_name(i)}")

    # 1. YOLO -> COCO 转换（写入 tmp/）
    coco_cache_dir = _TMP_DIR / f"rtmdet_coco_{args.name}"
    coco_info = prepare_coco_dataset(
        data_yaml=data_yaml,
        cache_dir=coco_cache_dir,
        force_rebuild=args.rebuild_coco,
    )

    class_names = coco_info["class_names"]
    track_class_id = args.best_class
    if track_class_id == -2:
        track_class_id = coco_info["ball_class_id"]
        print(f"🎯 --best-class 自动识别: 乒乓球 = class {track_class_id} ({class_names[track_class_id]})")

    mask_class_ids = parse_mask_class_ids(args.mask_classes, class_names)
    if mask_class_ids is not None:
        mask_cls_desc = ", ".join(f"{cid}({class_names[cid]})" for cid in mask_class_ids)
        print(f"🎭 --mask-classes 仅对指定类别计算与解码掩码: [{mask_cls_desc}]")

    if args.decoupled_mask and not args.p2:
        print("⚠️  --decoupled-mask 仅在 --p2 模式下生效，当前自动忽略。")

    # 2. 下载/确认官方预训练权重（--p2 且非断点续训时自动映射为 P2 迁移权重）
    pretrained_path = ensure_pretrained_weights(args.pretrained, model_size=args.size)
    if args.p2 and not args.resume:
        ckpt_name = (
            f"rtmdet_ins_{args.size}_p2_decoupled_init.pth"
            if args.decoupled_mask
            else f"rtmdet_ins_{args.size}_p2_init.pth"
        )
        pretrained_path = prepare_p2_pretrained_checkpoint(
            pretrained_path,
            _TMP_DIR / ckpt_name,
            decoupled_mask=args.decoupled_mask,
        )

    # 2b. --load-from：直接用用户自己的 checkpoint 热启动（跳过上面的 P2 迁移映射）
    if args.load_from:
        lf = Path(args.load_from).expanduser()
        if not lf.is_file():
            print(f"❌ --load-from 指定的权重不存在: {lf}")
            _exit(1)
        pretrained_path = lf
        print(f"🔥 [--load-from] 直接热启动（跳过 P2 迁移映射）: {pretrained_path}")

    # 3. 构建配置与 Runner
    cfg = build_rtmdet_ins_s_config(
        args=args,
        coco_info=coco_info,
        work_dir=work_dir,
        pretrained_path=pretrained_path,
        track_class_id=track_class_id,
        mask_class_ids=mask_class_ids,
        img_scale=(img_w, img_h),
    )

    cfg_save_path = work_dir / f"rtmdet_ins_{args.size}_pingpong_cfg.py"
    cfg.dump(str(cfg_save_path))
    print(f"📝 完整训练配置已保存: {cfg_save_path}")
    eff_close = min(args.close_mosaic, max(0, args.epochs - 1))
    eff_mosaic_epochs = max(1, args.epochs - eff_close)
    print(
        f"⚙️  关键参数: size={args.size} | p2={args.p2} | decoupled_mask={bool(args.p2 and args.decoupled_mask)} | "
        f"mask_classes={mask_class_ids} | imgsz={img_w}x{img_h} | epochs={args.epochs} | "
        f"batch={args.batch}x{args.grad_accum} | lr={args.lr} | wd={args.weight_decay} | "
        f"class_weight={args.class_weight}x | patience={args.patience} | freeze_stages={args.freeze_stages} | "
        f"scale=({args.scale_min},{args.scale_max}) | mosaic={args.mosaic} (仅前{eff_mosaic_epochs}轮，后{eff_close}轮关闭) | "
        f"mixup={args.mixup} | ema={args.ema} | amp={args.amp}"
    )

    runner = Runner.from_cfg(cfg)
    n_params = sum(p.numel() for p in runner.model.parameters())
    print(f"📊 模型参数量 (rtmdet-ins_{args.size}): {n_params / 1e6:.2f}M ({n_params:,})")

    if args.dry_run:
        run_dry_smoke_test(runner)
        _exit(0)

    print("\n🚀 开始微调训练...")
    runner.train()
    _exit(0)


if __name__ == "__main__":
    main()
