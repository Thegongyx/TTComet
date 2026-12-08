#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO (bbox + polygon) → COCO JSON 自动转换工具
==============================================
特点：
  * 直接读取项目现有的 YOLO data.yaml（如 train_data/all22_split/data.yaml）
  * 不复制任何图片：生成的 COCO JSON 中 file_name 相对 images/{train,val} 目录
  * 兼容 5 列检测框（自动转为 4 点多边形，与 src/train_pingpong_v2.py 一致）
    和 9+ 列分割多边形标注
  * 统计并打印乒乓球等目标的像素尺寸分布，辅助判断训练分辨率 imgsz
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def resolve_label_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return Path(str(images_dir).replace("images", "labels"))


def _polygon_area(pts_xy: List[float]) -> float:
    """Shoelace 公式计算多边形像素面积。"""
    n = len(pts_xy) // 2
    if n < 3:
        return 0.0
    xs = pts_xy[0::2]
    ys = pts_xy[1::2]
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) * 0.5


def _list_images(img_dir: Path) -> List[Path]:
    files = [
        p for p in sorted(img_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in _IMG_EXTS
    ]
    return files


def _read_image_size(img_path: Path) -> Optional[Tuple[int, int]]:
    """快速读取图片 (width, height)，兼容中文路径。"""
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return int(im.width), int(im.height)
    except Exception:
        pass
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    return int(w), int(h)


def convert_split_to_coco(
    img_dir: Path,
    label_dir: Path,
    class_names: List[str],
    out_json: Path,
    ball_class_id: Optional[int] = None,
) -> Dict:
    """将单个 YOLO split (train 或 val) 转换为 COCO 实例分割 JSON。"""
    img_files = _list_images(img_dir)
    categories = [
        {"id": idx + 1, "name": name, "supercategory": "pingpong"}
        for idx, name in enumerate(class_names)
    ]

    images = []
    annotations = []
    ann_id = 1
    cls_counts = {i: 0 for i in range(len(class_names))}
    ball_wh_px: List[Tuple[float, float]] = []
    skipped_boxes = 0
    bbox_to_poly_count = 0

    for img_id, img_path in enumerate(img_files, start=1):
        size = _read_image_size(img_path)
        if size is None:
            continue
        w, h = size
        rel_name = img_path.relative_to(img_dir).as_posix()
        images.append({
            "id": img_id,
            "file_name": rel_name,
            "width": w,
            "height": h,
        })

        # 查找对应标签文件
        rel_stem = img_path.relative_to(img_dir).with_suffix(".txt")
        lbl_path = label_dir / rel_stem
        if not lbl_path.is_file():
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                skipped_boxes += 1
                continue
            if cls_id < 0 or cls_id >= len(class_names):
                skipped_boxes += 1
                continue

            if len(parts) == 5:
                # YOLO bbox: xc yc bw bh (normalized)
                try:
                    xc, yc, bw, bh = map(float, parts[1:5])
                except ValueError:
                    skipped_boxes += 1
                    continue
                if bw <= 1e-5 or bh <= 1e-5:
                    skipped_boxes += 1
                    continue
                x1 = max(0.0, min(float(w), (xc - bw / 2.0) * w))
                y1 = max(0.0, min(float(h), (yc - bh / 2.0) * h))
                x2 = max(0.0, min(float(w), (xc + bw / 2.0) * w))
                y2 = max(0.0, min(float(h), (yc + bh / 2.0) * h))
                if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                    skipped_boxes += 1
                    continue
                poly = [x1, y1, x2, y1, x2, y2, x1, y2]
                bbox_to_poly_count += 1
            elif len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
                try:
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    skipped_boxes += 1
                    continue
                poly = []
                for k in range(0, len(vals), 2):
                    px = max(0.0, min(float(w), vals[k] * w))
                    py = max(0.0, min(float(h), vals[k + 1] * h))
                    poly.extend([px, py])
                if len(poly) < 6:
                    skipped_boxes += 1
                    continue
            else:
                skipped_boxes += 1
                continue

            xs = poly[0::2]
            ys = poly[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            box_w = x_max - x_min
            box_h = y_max - y_min
            if box_w < 1.0 or box_h < 1.0:
                skipped_boxes += 1
                continue

            area = _polygon_area(poly)
            if area < 1.0:
                area = box_w * box_h

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls_id + 1,  # COCO category_id 从 1 开始
                "bbox": [round(x_min, 2), round(y_min, 2), round(box_w, 2), round(box_h, 2)],
                "area": round(area, 2),
                "segmentation": [[round(v, 2) for v in poly]],
                "iscrowd": 0,
            })
            ann_id += 1
            cls_counts[cls_id] += 1
            if ball_class_id is not None and cls_id == ball_class_id:
                ball_wh_px.append((box_w, box_h))

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f, ensure_ascii=False)

    stats = {
        "num_images": len(images),
        "num_annotations": len(annotations),
        "cls_counts": cls_counts,
        "bbox_to_poly_count": bbox_to_poly_count,
        "skipped_boxes": skipped_boxes,
        "ball_wh_px": ball_wh_px,
    }
    return stats


def prepare_coco_dataset(
    data_yaml: Path,
    cache_dir: Path,
    force_rebuild: bool = False,
) -> Dict:
    """
    读取 YOLO data.yaml，在 cache_dir 下生成 train.json / val.json（不复制图片）。
    返回包含 class_names、目录路径与统计信息的字典。
    """
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_names = cfg.get("names", [])
    if isinstance(raw_names, dict):
        class_names = [raw_names[k] for k in sorted(raw_names.keys())]
    else:
        class_names = list(raw_names)

    base_path = Path(cfg.get("path", ""))
    if not base_path.is_absolute():
        # 优先相对当前工作目录（项目根），否则相对 data.yaml 所在目录
        cand = Path.cwd() / base_path
        if cand.exists():
            base_path = cand.resolve()
        else:
            base_path = (data_yaml.parent / base_path).resolve()

    train_rel = cfg.get("train", "images/train")
    val_rel = cfg.get("val", "images/val")
    train_img_dir = Path(train_rel) if Path(train_rel).is_absolute() else (base_path / train_rel)
    val_img_dir = Path(val_rel) if Path(val_rel).is_absolute() else (base_path / val_rel)
    train_lbl_dir = resolve_label_dir(train_img_dir)
    val_lbl_dir = resolve_label_dir(val_img_dir)

    ball_cls_id = class_names.index("乒乓球") if "乒乓球" in class_names else 0

    train_json = cache_dir / "instances_train.json"
    val_json = cache_dir / "instances_val.json"

    train_stats = None
    val_stats = None
    if force_rebuild or not train_json.is_file():
        train_stats = convert_split_to_coco(
            train_img_dir, train_lbl_dir, class_names, train_json, ball_cls_id
        )
    if force_rebuild or not val_json.is_file():
        val_stats = convert_split_to_coco(
            val_img_dir, val_lbl_dir, class_names, val_json, ball_cls_id
        )

    if train_stats is not None:
        print(
            f"✅ [train] COCO 转换完成: {train_stats['num_images']} 图 / "
            f"{train_stats['num_annotations']} 标注 "
            f"(bbox→poly: {train_stats['bbox_to_poly_count']}, 跳过: {train_stats['skipped_boxes']})"
        )
        _print_ball_size_stats("train", train_stats["ball_wh_px"])
    else:
        print(f"ℹ️  [train] 复用已有 COCO 标注: {train_json}")

    if val_stats is not None:
        print(
            f"✅ [val]   COCO 转换完成: {val_stats['num_images']} 图 / "
            f"{val_stats['num_annotations']} 标注 "
            f"(bbox→poly: {val_stats['bbox_to_poly_count']}, 跳过: {val_stats['skipped_boxes']})"
        )
        _print_ball_size_stats("val", val_stats["ball_wh_px"])
    else:
        print(f"ℹ️  [val]   复用已有 COCO 标注: {val_json}")

    return {
        "class_names": class_names,
        "num_classes": len(class_names),
        "ball_class_id": ball_cls_id,
        "dataset_root": base_path,
        "train_img_dir": train_img_dir,
        "val_img_dir": val_img_dir,
        "train_json": train_json,
        "val_json": val_json,
    }


def _print_ball_size_stats(split: str, ball_wh: List[Tuple[float, float]]) -> None:
    if not ball_wh:
        return
    sides = np.array([math.sqrt(w * h) for w, h in ball_wh], dtype=np.float32)
    p10, p50, p90 = np.percentile(sides, [10, 50, 90])
    print(
        f"   🏓 [{split}] 乒乓球等效边长(原图像素): "
        f"样本={len(sides)} | P10={p10:.1f}px | 中位={p50:.1f}px | P90={p90:.1f}px"
    )
