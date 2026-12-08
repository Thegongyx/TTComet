#!/usr/bin/env python3
"""
D-FINE-seg 乒乓球微调训练脚本（整理归档版）
==============================================
核心特性：
1. [零复制数据视图] 自动读取 YOLO data.yaml，在项目 tmp/ 下创建硬链接图片视图与标准 COCO JSON
2. [AMD ROCm 防护] 在 import torch 之前配置 MIOpen FAST 模式与可扩展显存分配，禁用 multiscale_prob
3. [骨干低 LR 隔离] 修复 dfine-seg 默认仅对 l/x 开启 respect_backbone_lr 的问题，支持在 n/s/m 档
   安全使用 Muon（enc/dec 2D 矩阵）+ AdamW（保护 COCO 预训练 backbone）+ 同步修正 OneCycleLR 5 组 max_lr
4. [防过拟合 & 小目标增强]
   - 支持设置 Transformer (HybridEncoder & DFINETransformer) dropout（推理自动关闭）
   - 为常规路径与 Mosaic 路径同步补齐 HueSaturationValue 与光度增强（修复 Mosaic 跳过色彩增强的盲区）
   - 支持前期（Mosaic 开启期）启用乒乓球水平镜像软椭圆羽化 CopyBlend，关 Mosaic 期自动关闭
5. [类别加权与多目标留存]
   - 支持 --class-weight 对指定类别（默认自动识别 cls 0 乒乓球）做 VFL 损失加权
   - 实时计算单类乒乓球 COCO Box AP50 / AP50-95 / AR50，自动留存：
     model.pt / best_box.pt / best_ball_map50.pt / best_ball_ap.pt / last.pt
"""
import argparse
import glob
import io
import json
import math
import os
import random
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

# AMD ROCm / MIOpen 环境变量（须在 import torch 之前）
_miopen_cache = os.path.expanduser("~/.cache/miopen")
os.makedirs(_miopen_cache, exist_ok=True)
os.environ.setdefault("MIOPEN_USER_DB_PATH", _miopen_cache)
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", _miopen_cache)
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "NONE")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from faster_coco_eval import COCO, COCOeval_faster
from hydra.core.global_hydra import GlobalHydra
from loguru import logger
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import OneCycleLR

import dfine_seg
from dfine_seg.dl import train as train_mod
from dfine_seg.dl import validator as val_mod
from dfine_seg.model import configs as model_configs
from dfine_seg.model.arch.utils import box_cxcywh_to_xyxy, box_iou
from dfine_seg.model.dfine import build_optimizer
from dfine_seg.model.dfine_criterion import DFINECriterion

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TMP_ROOT = _PROJECT_ROOT / "tmp"


def parse_imgsz(raw: str):
    parts = [int(x.strip()) for x in str(raw).replace("x", ",").split(",") if x.strip()]
    if len(parts) == 1:
        return [parts[0], parts[0]]
    if len(parts) == 2:
        return [parts[0], parts[1]]
    raise ValueError(f"无效的 --imgsz 格式: {raw}，示例: 544,960 或 640")


def parse_args():
    parser = argparse.ArgumentParser(description="D-FINE-seg 乒乓球微调训练脚本")
    parser.add_argument("--data", type=str, required=True, help="YOLO data.yaml 路径（必需）")
    parser.add_argument(
        "--size", type=str, default="s", choices=["n", "s", "m", "l", "x"], help="模型规模（默认 s）"
    )
    parser.add_argument(
        "--task", type=str, default="segment", choices=["segment", "detect"], help="任务类型（默认 segment）"
    )
    parser.add_argument("--pretrained", type=str, default=None, help="预训练权重路径（默认用纯 COCO 官方命名）")
    parser.add_argument("--name", type=str, default="dfine_s_544x960", help="实验名称")
    parser.add_argument("--output", type=str, default=None, help="权重输出目录（默认 runs_dfine/<name>）")

    # 尺寸与训练时长
    parser.add_argument("--imgsz", type=str, default="544,960", help="输入分辨率 h,w（默认 544,960）")
    parser.add_argument("--epochs", type=int, default=300, help="总训练轮数（默认 300）")
    parser.add_argument("--batch", type=int, default=12, help="批大小（默认 12）")
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数（默认 1）")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 线程数（默认 4）")
    parser.add_argument("--early-stopping", type=int, default=0, help="早停轮数，0 表示跑满（默认 0）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--device", type=str, default="cuda", help="训练设备 cuda / cpu（默认 cuda）")

    # 优化器与正则化
    parser.add_argument("--lr", type=float, default=0.00025, help="基础学习率 base_lr（默认 0.00025）")
    parser.add_argument("--backbone-lr", type=float, default=0.00008, help="骨干学习率 backbone_lr（默认 0.00008）")
    parser.add_argument("--muon-lr-mult", type=float, default=8.0, help="Muon 组相对 base_lr 倍率（默认 8.0）")
    parser.add_argument("--weight-decay", type=float, default=0.0008, help="权重衰减（默认 0.0008）")
    parser.add_argument("--ema-momentum", type=float, default=0.9995, help="EMA 动量（默认 0.9995）")
    parser.add_argument("--dropout", type=float, default=0.1, help="Transformer Dropout（默认 0.1）")
    parser.add_argument(
        "--muon", action=argparse.BooleanOptionalAction, default=True, help="启用 Muon + 骨干低 LR 隔离（默认开）"
    )

    # 增强与小目标策略
    parser.add_argument("--mosaic-prob", type=float, default=0.50, help="Mosaic 概率（默认 0.50）")
    parser.add_argument("--no-mosaic-epochs", type=int, default=40, help="末尾关闭 Mosaic 轮数（默认 40）")
    parser.add_argument("--coarse-dropout", type=float, default=0.0, help="CoarseDropout 概率（小目标建议 0.0）")
    parser.add_argument("--ball-copy-prob", type=float, default=0.30, help="乒乓球水平镜像 CopyBlend 概率（默认 0.30）")
    parser.add_argument(
        "--hsv-mosaic", action=argparse.BooleanOptionalAction, default=True, help="补齐 HSV 与 Mosaic 光度增强（默认开）"
    )

    # 类别加权与目标追踪
    parser.add_argument("--track-class", type=int, default=0, help="实时追踪单类 AP50/AP 的类别 ID（默认 0=乒乓球）")
    parser.add_argument("--class-weight", type=float, default=5.0, help="追踪类别 VFL 损失权重（默认 5.0）")
    parser.add_argument(
        "--class-weights",
        type=str,
        default=None,
        help="手动指定完整类别权重逗号分隔列表，如 5.0,1.2,1.0,1.2,1.0,1.0（覆盖 --class-weight）",
    )
    parser.add_argument("--conf-thresh", type=float, default=0.45, help="验证 F1/混淆矩阵置信度阈值（默认 0.45）")
    return parser.parse_args()


def _hardlink_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _resolve_split_dir(base_dir: Path, raw_entry: str) -> Path:
    p = Path(raw_entry)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _resolve_label_dir(img_dir: Path) -> Path:
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return Path(str(img_dir).replace("images", "labels"))


def prepare_coco_view(data_yaml: Path, view_root: Path):
    """将 YOLO data.yaml 转换为 dfine-seg 所需的硬链接 + COCO JSON 视图（不复制原始图片）。"""
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(cfg.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        names = {int(k): str(v) for k, v in raw_names.items()}

    dst_img_dir = view_root / "images"
    dst_lbl_dir = view_root / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    categories = [{"id": k, "name": v} for k, v in sorted(names.items())]

    for split_key, out_name in (("train", "train"), ("val", "val")):
        rel = cfg.get(split_key)
        if not rel:
            raise ValueError(f"data.yaml 缺少 {split_key} 字段: {data_yaml}")
        src_img_dir = _resolve_split_dir(dataset_root, str(rel))
        src_lbl_dir = _resolve_label_dir(src_img_dir)

        img_paths = sorted(glob.glob(str(src_img_dir / "*")))
        images, annotations = [], []
        ann_id = 1
        for idx, ip_str in enumerate(img_paths, start=1):
            ip = Path(ip_str)
            if ip.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            _hardlink_or_copy(ip, dst_img_dir / ip.name)
            lp = src_lbl_dir / f"{ip.stem}.txt"
            if lp.exists():
                _hardlink_or_copy(lp, dst_lbl_dir / lp.name)

            im = cv2.imread(str(ip))
            if im is None:
                continue
            h, w = im.shape[:2]
            images.append({"id": idx, "file_name": ip.name, "width": w, "height": h})

            if lp.exists():
                with open(lp, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cls_id = int(float(parts[0]))
                        coords = [float(x) for x in parts[1:]]
                        if len(coords) == 4:
                            xc, yc, bw, bh = coords
                            x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
                            x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
                            poly = [x1, y1, x2, y1, x2, y2, x1, y2]
                        else:
                            pts = np.array(coords, dtype=np.float64).reshape(-1, 2)
                            pts[:, 0] = np.clip(pts[:, 0] * w, 0, w)
                            pts[:, 1] = np.clip(pts[:, 1] * h, 0, h)
                            x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                            x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                            poly = pts.reshape(-1).tolist()
                        bw_px, bh_px = max(1e-2, x2 - x1), max(1e-2, y2 - y1)
                        p_arr = np.array(poly, dtype=np.float64).reshape(-1, 2)
                        area = 0.5 * abs(
                            np.dot(p_arr[:, 0], np.roll(p_arr[:, 1], -1))
                            - np.dot(p_arr[:, 1], np.roll(p_arr[:, 0], -1))
                        )
                        if area < 1e-2:
                            area = bw_px * bh_px
                        annotations.append(
                            {
                                "id": ann_id,
                                "image_id": idx,
                                "category_id": cls_id,
                                "bbox": [round(x1, 2), round(y1, 2), round(bw_px, 2), round(bh_px, 2)],
                                "area": round(float(area), 2),
                                "segmentation": [[round(v, 2) for v in poly]],
                                "iscrowd": 0,
                            }
                        )
                        ann_id += 1

        coco = {"images": images, "annotations": annotations, "categories": categories}
        with open(view_root / f"{out_name}.json", "w", encoding="utf-8") as jf:
            json.dump(coco, jf, ensure_ascii=False)
        logger.info(f"[Dataset] {out_name}: {len(images)} imgs, {len(annotations)} anns -> {view_root / f'{out_name}.json'}")

    return names


def build_runtime_config(args, names: dict, data_view: Path, save_dir: Path, cfg_dir: Path):
    """基于 dfine_seg 内置 default.yaml 构造完整实验 config.yaml。"""
    default_yaml = Path(dfine_seg.__file__).parent / "config" / "default.yaml"
    cfg = OmegaConf.load(default_yaml)

    img_h, img_w = parse_imgsz(args.imgsz)
    cfg.project_name = "pingpong-dfine-seg"
    cfg.exp_name = args.name
    cfg.exp = args.name
    cfg.model_name = args.size
    cfg.task = args.task

    exp_tmp = _TMP_ROOT / f"dfine_run_{args.name}"
    cfg.train.root = str(exp_tmp).replace("\\", "/")
    cfg.train.pretrained_dataset = "coco"
    if args.pretrained:
        cfg.train.pretrained_model_path = str(Path(args.pretrained).resolve()).replace("\\", "/")
    else:
        prefix = "dfine_seg" if args.task == "segment" else "dfine"
        cfg.train.pretrained_model_path = f"{prefix}_{args.size}_coco.pt"

    cfg.train.imagenet_backbone = False
    cfg.train.coco_dataset = True
    cfg.train.data_path = str(data_view).replace("\\", "/")
    cfg.train.path_to_test_data = str(data_view / "images").replace("\\", "/")
    cfg.train.path_to_save = str(save_dir).replace("\\", "/")
    cfg.train.debug_img_path = str(exp_tmp / "debug_images").replace("\\", "/")
    cfg.train.eval_preds_path = str(exp_tmp / "eval_preds").replace("\\", "/")
    cfg.train.bench_img_path = str(exp_tmp / "bench_imgs").replace("\\", "/")
    cfg.train.infer_path = str(exp_tmp / "infer").replace("\\", "/")

    cfg.train.use_wandb = False
    cfg.train.device = args.device
    cfg.train.label_to_name = {int(k): str(v) for k, v in sorted(names.items())}
    cfg.train.rare_class_sampling = False
    cfg.train.decision_metrics = ["mAP_50_95", "mAP_50", "f1"]

    cfg.train.img_size = [img_h, img_w]
    cfg.train.keep_ratio = True
    cfg.train.to_visualize_eval = False
    cfg.train.debug_img_processing = False
    cfg.train.amp_enabled = True
    cfg.train.amp_dtype = "bfloat16"
    cfg.train.clip_max_norm = 0.1

    cfg.train.batch_size = args.batch
    cfg.train.b_accum_steps = args.grad_accum
    cfg.train.epochs = args.epochs
    cfg.train.early_stopping = args.early_stopping
    cfg.train.num_workers = args.workers
    cfg.train.mask_batch_size = 150
    cfg.train.conf_thresh = args.conf_thresh
    cfg.train.iou_thresh = 0.5
    cfg.train.use_ema = True
    cfg.train.ema_momentum = args.ema_momentum

    cfg.train.use_scheduler = True
    cfg.train.use_muon = bool(args.muon)
    cfg.train.aux_optimizer = "adamw"
    cfg.train.adan_lr_mult = 1.0
    cfg.train.base_lr = float(args.lr)
    cfg.train.backbone_lr = float(args.backbone_lr)
    cfg.train.cycler_pct_start = 0.05
    cfg.train.weight_decay = float(args.weight_decay)
    cfg.train.betas = [0.9, 0.999]
    cfg.train.label_smoothing = 0.0

    cfg.train.lrs[args.size].backbone_lr = float(args.backbone_lr)
    cfg.train.lrs[args.size].base_lr = float(args.lr)

    cfg.train.mosaic_augs.mosaic_prob = float(args.mosaic_prob)
    cfg.train.mosaic_augs.no_mosaic_epochs = int(args.no_mosaic_epochs)
    cfg.train.mosaic_augs.mosaic_scale = [0.80, 1.35]
    cfg.train.mosaic_augs.degrees = 0.0
    cfg.train.mosaic_augs.translate = 0.12
    cfg.train.mosaic_augs.shear = 0.0

    cfg.train.augs.rotation_degree = 4
    cfg.train.augs.rotation_p = 0.08
    cfg.train.augs.multiscale_prob = 0.0  # ROCm 严禁 > 0
    cfg.train.augs.left_right_flip = 0.5
    cfg.train.augs.up_down_flip = 0.0
    cfg.train.augs.to_gray = 0.03
    cfg.train.augs.blur = 0.04
    cfg.train.augs.gamma = 0.22
    cfg.train.augs.brightness = 0.25
    cfg.train.augs.noise = 0.02
    cfg.train.augs.coarse_dropout = float(args.coarse_dropout)
    cfg.train.seed = int(args.seed)

    cfg_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, cfg_dir / "config.yaml")
    return cfg


def _compute_single_class_box_coco(gt_list, pred_list, target_cls: int):
    images, gt_anns, dt_anns = [], [], []
    ann_id = 1
    for img_id, (g, p) in enumerate(zip(gt_list, pred_list)):
        images.append({"id": img_id})
        for lb, bx in zip(g["labels"].detach().cpu().numpy(), g["boxes"].detach().float().cpu().numpy()):
            if int(lb) != target_cls:
                continue
            x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            gt_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": target_cls,
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        p_labels = p.get("all_labels", p["labels"]).detach().cpu().numpy()
        p_boxes = p.get("all_boxes", p["boxes"]).detach().float().cpu().numpy()
        p_scores = p.get("all_scores", p["scores"]).detach().float().cpu().numpy()
        for lb, bx, sc in zip(p_labels, p_boxes, p_scores):
            if int(lb) != target_cls:
                continue
            x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            dt_anns.append({"image_id": img_id, "category_id": target_cls, "bbox": [x1, y1, w, h], "score": float(sc)})

    if not gt_anns or not dt_anns:
        return {"ap50": 0.0, "ap50_95": 0.0, "ar50": 0.0}

    with redirect_stdout(io.StringIO()):
        coco_gt = COCO({"images": images, "annotations": gt_anns, "categories": [{"id": target_cls, "name": f"cls_{target_cls}"}]})
        coco_dt = coco_gt.loadRes(dt_anns)
        ev = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
        ev.params.catIds = [target_cls]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    ap50_95 = max(0.0, float(ev.stats[0]))
    ap50 = max(0.0, float(ev.stats[1]))
    ar50_raw = float(ev.eval["recall"][0, 0, 0, 2])
    return {"ap50": ap50, "ap50_95": ap50_95, "ar50": max(0.0, ar50_raw) if ar50_raw >= 0 else 0.0}


def install_runtime_patches(args, num_classes: int):
    """在运行时为 dfine_seg 注入防过拟合、骨干 LR 隔离、加权 VFL、CopyBlend 与多权重留存。"""
    # 1. Transformer Dropout
    if args.dropout > 0:
        model_configs.models[args.size]["HybridEncoder"]["dropout"] = float(args.dropout)
        model_configs.models[args.size]["DFINETransformer"]["dropout"] = float(args.dropout)
        logger.info(f"[Patch] Transformer dropout={args.dropout} ({args.size})")

    # 2. VFL 类别权重
    if args.class_weights:
        class_weights = [float(x.strip()) for x in args.class_weights.split(",") if x.strip()]
    else:
        class_weights = [1.0] * num_classes
        if 0 <= args.track_class < num_classes:
            class_weights[args.track_class] = float(args.class_weight)

    def _weighted_loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        if values is None:
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
            ious = torch.diag(ious).detach()
        else:
            ious = values

        src_logits = outputs["pred_logits"]
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction="none")
        if loss.shape[-1] == len(class_weights):
            cw = torch.tensor(class_weights, device=loss.device, dtype=loss.dtype).view(1, 1, -1)
            loss = loss * cw
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_vfl": loss}

    DFINECriterion.loss_labels_vfl = _weighted_loss_labels_vfl
    logger.info(f"[Patch] Class-weighted VFL: {class_weights}")

    # 3. Muon + respect_backbone_lr=True
    def _training_optimizer_respect_bb(model, cfg):
        return build_optimizer(
            model,
            lr=cfg.train.base_lr,
            backbone_lr=cfg.train.backbone_lr,
            betas=cfg.train.betas,
            weight_decay=cfg.train.weight_decay,
            base_lr=cfg.train.base_lr,
            use_muon=cfg.train.get("use_muon", False),
            muon_lr=cfg.train.base_lr * float(args.muon_lr_mult),
            aux_optimizer=cfg.train.get("aux_optimizer", "adamw"),
            respect_backbone_lr=True,
            adan_betas=tuple(cfg.train.get("adan_betas", (0.98, 0.92, 0.99))),
        )

    train_mod.training_optimizer = _training_optimizer_respect_bb

    state = {"train_ds": None, "pasted": 0, "attempts": 0}
    orig_trainer_init = train_mod.Trainer.__init__

    def _patched_trainer_init(self, cfg):
        orig_trainer_init(self, cfg)
        if cfg.train.use_scheduler and cfg.train.get("use_muon", False):
            bb_peak = float(cfg.train.backbone_lr) * 2.0
            aux_peak = float(cfg.train.base_lr) * 2.0
            muon_peak = float(cfg.train.base_lr) * float(args.muon_lr_mult) * 2.0
            max_lr = [bb_peak, bb_peak, aux_peak, aux_peak, muon_peak]
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=max_lr,
                epochs=cfg.train.epochs,
                steps_per_epoch=len(self.train_loader) // self.b_accum_steps,
                pct_start=cfg.train.cycler_pct_start,
                cycle_momentum=False,
            )
            logger.info(f"[Patch] Fixed OneCycleLR w/ respect_backbone_lr=True -> peaks={max_lr}")

        train_ds = self.train_loader.dataset
        state["train_ds"] = train_ds
        if args.hsv_mosaic and hasattr(train_ds, "transform") and hasattr(train_ds, "mosaic_transform"):
            hsv = A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=35, val_shift_limit=30, p=0.50)
            train_ds.transform = A.Compose(
                [hsv] + list(train_ds.transform.transforms),
                bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels", "box_indices"]),
                mask_interpolation=train_ds.transform.mask_interpolation,
            )
            mosaic_photo = [
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=35, val_shift_limit=30, p=0.50),
                A.RandomBrightnessContrast(p=float(cfg.train.augs.brightness)),
                A.RandomGamma(p=float(cfg.train.augs.gamma)),
                A.Blur(p=float(cfg.train.augs.blur)),
                A.GaussNoise(p=float(cfg.train.augs.noise), std_range=(0.1, 0.2)),
                A.ToGray(p=float(cfg.train.augs.to_gray)),
            ]
            train_ds.mosaic_transform = A.Compose(
                mosaic_photo + list(train_ds.mosaic_transform.transforms),
                mask_interpolation=train_ds.mosaic_transform.mask_interpolation,
            )

    train_mod.Trainer.__init__ = _patched_trainer_init

    # 4. 乒乓球水平镜像 CopyBlend（仅 Mosaic 期开启）
    non_overlap = {0, 1, 2, 3}
    orig_forward = train_mod.training_forward

    def _apply_ball_copy(inputs, targets):
        B, _, H, W = inputs.shape
        device = inputs.device
        out_inputs, new_targets = None, None
        for b in range(B):
            if random.random() >= args.ball_copy_prob:
                continue
            t = targets[b]
            ball_idx = (t["labels"] == args.track_class).nonzero(as_tuple=False).flatten()
            if ball_idx.numel() == 0:
                continue
            state["attempts"] += 1
            bi = int(ball_idx[random.randrange(ball_idx.numel())].item())
            box = t["boxes"][bi].detach().float()
            cx_px, cy_px = float(box[0]) * W, float(box[1]) * H
            bw_px, bh_px = float(box[2]) * W, float(box[3]) * H
            if bw_px < 4.0 or bh_px < 4.0 or bw_px > 64.0 or bh_px > 64.0:
                continue
            pad = 2
            sx1, sy1 = max(0, int(math.floor(cx_px - bw_px / 2.0)) - pad), max(0, int(math.floor(cy_px - bh_px / 2.0)) - pad)
            sx2, sy2 = min(W, int(math.ceil(cx_px + bw_px / 2.0)) + pad), min(H, int(math.ceil(cy_px + bh_px / 2.0)) + pad)
            pw, ph = sx2 - sx1, sy2 - sy1
            if pw < 6 or ph < 6:
                continue
            ncx_px = (W - 1.0) - cx_px + random.uniform(-14.0, 14.0)
            ncy_px = cy_px + random.uniform(-10.0, 10.0)
            dx1, dy1 = int(round(ncx_px - pw / 2.0)), int(round(ncy_px - ph / 2.0))
            dx2, dy2 = dx1 + pw, dy1 + ph
            if dx1 < 2 or dy1 < 2 or dx2 > W - 2 or dy2 > H - 2:
                continue
            nbx1, nby1, nbx2, nby2 = ncx_px - bw_px / 2.0, ncy_px - bh_px / 2.0, ncx_px + bw_px / 2.0, ncy_px + bh_px / 2.0
            boxes_cpu = t["boxes"].detach().float().cpu().numpy()
            labels_cpu = t["labels"].detach().cpu().numpy()
            if any(
                int(labels_cpu[k]) in non_overlap
                and not (
                    nbx2 < (boxes_cpu[k][0] - boxes_cpu[k][2] / 2.0) * W - 4.0
                    or nbx1 > (boxes_cpu[k][0] + boxes_cpu[k][2] / 2.0) * W + 4.0
                    or nby2 < (boxes_cpu[k][1] - boxes_cpu[k][3] / 2.0) * H - 4.0
                    or nby1 > (boxes_cpu[k][1] + boxes_cpu[k][3] / 2.0) * H + 4.0
                )
                for k in range(len(labels_cpu))
            ):
                continue
            if out_inputs is None:
                out_inputs = inputs.clone()
                new_targets = [dict(x) for x in targets]
            patch = out_inputs[b, :, sy1:sy2, sx1:sx2].flip(-1)
            yy = torch.linspace(-1.0, 1.0, ph, device=device, dtype=out_inputs.dtype).view(ph, 1)
            xx = torch.linspace(-1.0, 1.0, pw, device=device, dtype=out_inputs.dtype).view(1, pw)
            alpha = (1.0 - ((torch.sqrt(xx * xx + yy * yy) - 0.72) / 0.28).clamp(0.0, 1.0)).unsqueeze(0)
            out_inputs[b, :, dy1:dy2, dx1:dx2] = alpha * patch + (1.0 - alpha) * out_inputs[b, :, dy1:dy2, dx1:dx2]
            nt = new_targets[b]
            nt["labels"] = torch.cat([nt["labels"], torch.tensor([args.track_class], dtype=nt["labels"].dtype, device=device)])
            nt["boxes"] = torch.cat(
                [nt["boxes"], torch.tensor([[ncx_px / W, ncy_px / H, bw_px / W, bh_px / H]], dtype=nt["boxes"].dtype, device=device)]
            )
            if "masks" in nt and nt["masks"] is not None and nt["masks"].dim() == 3:
                new_m = torch.zeros((1, H, W), dtype=nt["masks"].dtype, device=device)
                new_m[0, dy1:dy2, dx1:dx2] = nt["masks"][bi, sy1:sy2, sx1:sx2].flip(-1)
                nt["masks"] = torch.cat([nt["masks"], new_m], dim=0)
            state["pasted"] += 1
        return (out_inputs if out_inputs is not None else inputs), (new_targets if new_targets is not None else targets)

    def _patched_training_forward(model, loss_fn, teacher, inputs, targets, enabled, dtype):
        if args.ball_copy_prob > 0 and state["train_ds"] is not None and state["train_ds"].mosaic_prob > 0:
            inputs, targets = _apply_ball_copy(inputs, targets)
        return orig_forward(model, loss_fn, teacher, inputs, targets, enabled, dtype)

    train_mod.training_forward = _patched_training_forward

    # 5. 验证计算单类乒乓球 AP50/AP + 留存最优权重
    orig_compute = val_mod.Validator.compute_metrics

    def _patched_compute(self, extended=False, ignore_masks=False, cleanup=True):
        metrics = orig_compute(self, extended=extended, ignore_masks=ignore_masks, cleanup=cleanup)
        if self.compute_maps and self.gt and self.preds:
            res = _compute_single_class_box_coco(self.gt, self.preds, target_cls=args.track_class)
            metrics["ball_ap50"] = round(res["ap50"], 6)
            metrics["ball_ap50_95"] = round(res["ap50_95"], 6)
            metrics["ball_ar50"] = round(res["ar50"], 6)
        return metrics

    val_mod.Validator.compute_metrics = _patched_compute

    orig_save = train_mod.Trainer.save_model

    def _patched_save(self, metrics, best_metric):
        ret = orig_save(self, metrics, best_metric)
        self._ep_cnt = getattr(self, "_ep_cnt", 0) + 1
        ep = self._ep_cnt
        b50 = float(metrics.get("mAP_50", 0.0))
        b95 = float(metrics.get("mAP_50_95", 0.0))
        ball_ap50 = float(metrics.get("ball_ap50", 0.0))
        ball_ap95 = float(metrics.get("ball_ap50_95", 0.0))
        ball_ar50 = float(metrics.get("ball_ar50", 0.0))
        logger.info(
            f"[Ep {ep}] cls{args.track_class} AP50={ball_ap50:.4f} AP50-95={ball_ap95:.4f} AR50={ball_ar50:.4f} | "
            f"All Box mAP50={b50:.4f} mAP50-95={b95:.4f} | BallCopy={state['pasted']}/{state['attempts']}"
        )
        state["pasted"], state["attempts"] = 0, 0

        box_score = 0.5 * b50 + 0.5 * b95
        if box_score > getattr(self, "_best_box_score", 0.0):
            self._best_box_score = box_score
            self.save_weights("best_box.pt")
        if ball_ap50 > getattr(self, "_best_ball_map50", 0.0):
            self._best_ball_map50 = ball_ap50
            self.save_weights("best_ball_map50.pt")
            logger.info(f"[Save] best_ball_map50.pt @ ep {ep} (AP50={ball_ap50:.4f})")
        if ball_ap95 > getattr(self, "_best_ball_ap", 0.0):
            self._best_ball_ap = ball_ap95
            self.save_weights("best_ball_ap.pt")
            logger.info(f"[Save] best_ball_ap.pt @ ep {ep} (AP50-95={ball_ap95:.4f})")
        return ret

    train_mod.Trainer.save_model = _patched_save


def main():
    args = parse_args()
    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"找不到 data.yaml: {data_yaml}")

    save_dir = Path(args.output).resolve() if args.output else (_PROJECT_ROOT / "runs_dfine" / args.name)
    data_view = _TMP_ROOT / f"dfine_data_{data_yaml.parent.name}"
    cfg_dir = _TMP_ROOT / f"dfine_cfg_{args.name}"

    names = prepare_coco_view(data_yaml, data_view)
    cfg = build_runtime_config(args, names, data_view, save_dir, cfg_dir)

    install_runtime_patches(args, num_classes=len(names))
    os.environ["DFINE_SEG_CONFIG_DIR"] = str(cfg_dir)

    GlobalHydra.instance().clear()
    ddp_enabled = hasattr(cfg.train, "ddp") and cfg.train.ddp.enabled
    trainer = train_mod.Trainer(cfg)
    import time

    started_at = time.time()
    train_mod._run_training(trainer)
    if (save_dir / "model.pt").exists():
        train_mod._evaluate_checkpoint(cfg, trainer, ddp_enabled, started_at)


if __name__ == "__main__":
    main()
