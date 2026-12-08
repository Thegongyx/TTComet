#!/usr/bin/env python3
"""
D-FINE-seg 统一精度与乒乓球业务评测脚本（整理归档版）
====================================================
在 dfine 环境内直接运行（使用 faster_coco_eval，无需额外依赖）：
1. 测量 PyTorch batch=1 端到端推理速度（mean / median ms 与 FPS）
2. 计算标准 COCO Box & Segm AP（mAP50 / mAP50-95 / mAP75 / AP_small + 逐类明细）
3. 计算乒乓球实战工作点（Best F1 @ conf、P / R / F1 / 中心像素误差）
4. 计算球桌透视四角拟合像素误差（mean / median / P90）
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import time
from pathlib import Path

# AMD ROCm / MIOpen 环境变量（须在 import torch 之前）
_miopen_cache = os.path.expanduser("~/.cache/miopen")
os.makedirs(_miopen_cache, exist_ok=True)
os.environ.setdefault("MIOPEN_USER_DB_PATH", _miopen_cache)
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", _miopen_cache)
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "NONE")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import cv2
import numpy as np
import torch
import yaml
from dfine_seg.infer.torch_model import TorchModel
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util

DEFAULT_NAMES = {0: "乒乓球", 1: "其他比赛球", 2: "球员", 3: "球拍", 4: "球桌", 5: "球网"}


def parse_args():
    parser = argparse.ArgumentParser(description="D-FINE-seg 统一 COCO 与乒乓球业务指标评测")
    parser.add_argument("--model", "-m", type=str, required=True, help="D-FINE-seg checkpoint (.pt) 路径")
    parser.add_argument("--data", "-d", type=str, required=True, help="YOLO data.yaml 路径（用于读取 val 图片与标签）")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备 cuda / cpu（默认 cuda）")
    parser.add_argument("--nms", action="store_true", help="推理时开启额外 NMS（默认关闭，原生 NMS-free）")
    parser.add_argument("--save-json", type=str, default=None, help="可选：保存预测 JSON 与评估报告路径")
    return parser.parse_args()


def _resolve_split_dir(base_dir: Path, raw_entry: str) -> Path:
    p = Path(raw_entry)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _resolve_label_dir(img_dir: Path) -> Path:
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return Path(str(img_dir).replace("images", "labels"))


def build_val_gt_coco(data_yaml: Path):
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    raw_names = cfg.get("names", DEFAULT_NAMES)
    names = {i: str(v) for i, v in enumerate(raw_names)} if isinstance(raw_names, list) else {int(k): str(v) for k, v in raw_names.items()}

    val_img_dir = _resolve_split_dir(root, str(cfg["val"]))
    val_lbl_dir = _resolve_label_dir(val_img_dir)

    images, annotations = [], []
    ann_id = 1
    loaded_imgs = []
    for img_id, ip_str in enumerate(sorted(glob.glob(str(val_img_dir / "*"))), start=1):
        ip = Path(ip_str)
        if ip.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        images.append({"id": img_id, "file_name": ip.name, "width": w, "height": h})
        loaded_imgs.append((img_id, ip.name, w, h, im))

        lp = val_lbl_dir / f"{ip.stem}.txt"
        if not lp.exists():
            continue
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
                        "image_id": img_id,
                        "category_id": cls_id,
                        "bbox": [round(x1, 2), round(y1, 2), round(bw_px, 2), round(bh_px, 2)],
                        "area": round(float(area), 2),
                        "segmentation": [[round(v, 2) for v in poly]],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

    gt_dict = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": k, "name": v} for k, v in sorted(names.items())],
    }
    return gt_dict, names, loaded_imgs


def order_quad(pts):
    pts = np.array(pts, dtype=np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


def fit_quad_from_poly(poly_flat):
    pts = np.array(poly_flat, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        return None
    hull = cv2.convexHull(pts)
    peri = cv2.arcLength(hull, True)
    best = None
    for eps_f in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
        approx = cv2.approxPolyDP(hull, eps_f * peri, True)
        if len(approx) == 4:
            best = approx.reshape(4, 2)
            break
    if best is None:
        best = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_quad(best)


def match_quad_error(q_pred, q_gt):
    q_gt, q_pred = order_quad(q_gt), order_quad(q_pred)
    best_err = float("inf")
    for arr in (q_pred, q_pred[::-1]):
        for shift in range(4):
            err = float(np.mean(np.linalg.norm(np.roll(arr, shift, axis=0) - q_gt, axis=1)))
            if err < best_err:
                best_err = err
    return best_err


def box_iou_xywh(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[0] + b1[2], b2[0] + b2[2]), min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / union if union > 0 else 0.0


def run_coco_eval(gt_dict, preds, names):
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(gt_dict)

    dets_bbox, dets_segm = [], []
    by_img = {}
    for p in preds:
        by_img.setdefault(p["image_id"], []).append(p)
    for img_id, plist in by_img.items():
        plist.sort(key=lambda x: x["score"], reverse=True)
        for rank, p in enumerate(plist):
            dets_bbox.append({"image_id": img_id, "category_id": p["category_id"], "bbox": p["bbox"], "score": p["score"]})
            if rank < 100 and p.get("segmentation"):
                dets_segm.append(
                    {"image_id": img_id, "category_id": p["category_id"], "segmentation": p["segmentation"], "score": p["score"]}
                )

    def _eval(dets, iou_type):
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(dets)
            ev = COCOeval_faster(coco_gt, coco_dt, iouType=iou_type)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        prec, rec = ev.eval["precision"], ev.eval["recall"]
        out = {
            "mAP50_95": float(ev.stats[0]),
            "mAP50": float(ev.stats[1]),
            "mAP75": float(ev.stats[2]),
            "mAP_small": float(ev.stats[3]),
            "per_class": {},
        }
        for k_idx, cat_id in enumerate(sorted(names.keys())):
            p_all, p_50 = prec[:, :, k_idx, 0, 2], prec[0, :, k_idx, 0, 2]
            r_50 = rec[0, k_idx, 0, 2]
            out["per_class"][names[cat_id]] = {
                "AP50": float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0,
                "AP50_95": float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0,
                "AR50": float(r_50) if r_50 > -1 else 0.0,
            }
        return out

    res = {"bbox": _eval(dets_bbox, "bbox")}
    if dets_segm:
        res["segm"] = _eval(dets_segm, "segm")
    return res


def run_business_eval(gt_dict, preds):
    gt_by, pr_by = {}, {}
    for a in gt_dict["annotations"]:
        gt_by.setdefault((a["image_id"], a["category_id"]), []).append(a)
    for p in preds:
        pr_by.setdefault((p["image_id"], p["category_id"]), []).append(p)
    img_ids = [im["id"] for im in gt_dict["images"]]

    best_f1, best_th, best_pr = -1.0, 0.0, (0.0, 0.0, 0.0)
    for th in [round(0.05 * i, 2) for i in range(1, 19)]:
        tp = fp = fn = 0
        c_errs = []
        for iid in img_ids:
            gts = gt_by.get((iid, 0), [])
            prs = sorted([p for p in pr_by.get((iid, 0), []) if p["score"] >= th], key=lambda x: -x["score"])
            matched = set()
            for p in prs:
                best_j, best_i = -1, 0.0
                for j, g in enumerate(gts):
                    if j not in matched:
                        iou = box_iou_xywh(p["bbox"], g["bbox"])
                        if iou >= 0.5 and iou > best_i:
                            best_i, best_j = iou, j
                if best_j >= 0:
                    matched.add(best_j)
                    tp += 1
                    pb, gb = p["bbox"], gts[best_j]["bbox"]
                    c_errs.append(math.hypot(pb[0] + pb[2] / 2 - gb[0] - gb[2] / 2, pb[1] + pb[3] / 2 - gb[1] - gb[3] / 2))
                else:
                    fp += 1
            fn += len(gts) - len(matched)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1, best_th, best_pr = f1, th, (prec, rec, float(np.mean(c_errs)) if c_errs else 0.0)

    quad_errs, table_total, table_hit = [], 0, 0
    for iid in img_ids:
        gts = gt_by.get((iid, 4), [])
        prs = sorted([p for p in pr_by.get((iid, 4), []) if p["score"] >= 0.4], key=lambda x: -x["score"])
        for g in gts:
            table_total += 1
            gp = g["segmentation"][0]
            gt_q = order_quad(np.array(gp).reshape(4, 2)) if len(gp) == 8 else fit_quad_from_poly(gp)
            if gt_q is None:
                continue
            best_p, best_i = None, 0.0
            for p in prs:
                iou = box_iou_xywh(p["bbox"], g["bbox"])
                if iou > best_i:
                    best_i, best_p = iou, p
            if best_p is not None and best_i >= 0.5 and best_p.get("poly"):
                pr_q = fit_quad_from_poly(best_p["poly"])
                if pr_q is not None:
                    table_hit += 1
                    quad_errs.append(match_quad_error(pr_q, gt_q))

    return {
        "ball_best_f1": round(best_f1, 4),
        "ball_best_conf": best_th,
        "ball_best_p": round(best_pr[0], 4),
        "ball_best_r": round(best_pr[1], 4),
        "ball_center_err_px": round(best_pr[2], 2),
        "table_quad_hit": f"{table_hit}/{table_total}",
        "table_quad_mean_px": round(float(np.mean(quad_errs)), 2) if quad_errs else None,
        "table_quad_p90_px": round(float(np.percentile(quad_errs, 90)), 2) if quad_errs else None,
    }


def main():
    args = parse_args()
    gt_dict, names, loaded_imgs = build_val_gt_coco(Path(args.data).resolve())

    model = TorchModel(
        args.model, conf_thresh=0.001, apply_nms=args.nms, binarize_masks=True, mask_threshold=0.5, device=args.device
    )
    for _ in range(8):
        _ = model(loaded_imgs[0][4], conf_thresh=0.25)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    t_prod = []
    for _, _, _, _, im in loaded_imgs:
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(im, conf_thresh=0.25)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_prod.append((time.perf_counter() - t0) * 1000.0)

    preds = []
    for img_id, _, _, _, im in loaded_imgs:
        res = model(im, conf_thresh=0.001)[0]
        boxes = res["boxes"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy().astype(int)
        masks = res.get("masks")
        masks = masks.cpu().numpy().astype(np.uint8) if masks is not None else None
        for rank, i in enumerate(np.argsort(-scores)):
            x1, y1, x2, y2 = boxes[i].tolist()
            rec = {
                "image_id": img_id,
                "category_id": int(labels[i]),
                "bbox": [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)],
                "score": round(float(scores[i]), 6),
            }
            if masks is not None and rank < 100 and masks[i].sum() > 0:
                rle = mask_util.encode(np.asfortranarray(masks[i]))
                if isinstance(rle["counts"], bytes):
                    rle["counts"] = rle["counts"].decode("ascii")
                rec["segmentation"] = rle
                if int(labels[i]) in (4, 5) and float(scores[i]) >= 0.2:
                    cnts, _ = cv2.findContours(masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        largest = max(cnts, key=cv2.contourArea)
                        if len(largest) >= 3:
                            rec["poly"] = largest.reshape(-1).astype(float).tolist()
            preds.append(rec)

    coco_res = run_coco_eval(gt_dict, preds, names)
    biz_res = run_business_eval(gt_dict, preds)

    mean_ms, med_ms = float(np.mean(t_prod)), float(np.median(t_prod))
    print(f"\n===== D-FINE-seg Eval: {args.model} =====")
    print(f"[Speed b=1 e2e @conf=0.25] mean={mean_ms:.2f} ms ({1000/mean_ms:.1f} fps) | median={med_ms:.2f} ms ({1000/med_ms:.1f} fps)")
    b = coco_res["bbox"]
    print(f"[Box]  mAP50={b['mAP50']:.4f}  mAP50-95={b['mAP50_95']:.4f}  mAP75={b['mAP75']:.4f}  AP_s={b['mAP_small']:.4f}")
    if "segm" in coco_res:
        s = coco_res["segm"]
        print(f"[Mask] mAP50={s['mAP50']:.4f}  mAP50-95={s['mAP50_95']:.4f}  mAP75={s['mAP75']:.4f}")
    for c_name in names.values():
        bc = b["per_class"][c_name]
        print(f"  {c_name:8s}: Box AP50={bc['AP50']:.4f}  AP50-95={bc['AP50_95']:.4f}  AR50={bc['AR50']:.4f}")
    print(
        f"[Business] Ball Best F1={biz_res['ball_best_f1']:.4f} @conf={biz_res['ball_best_conf']} "
        f"(P={biz_res['ball_best_p']}, R={biz_res['ball_best_r']}, center_err={biz_res['ball_center_err_px']}px) | "
        f"Table Quad ({biz_res['table_quad_hit']}): mean={biz_res['table_quad_mean_px']}px, p90={biz_res['table_quad_p90_px']}px"
    )

    if args.save_json:
        out_p = Path(args.save_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"speed": {"mean_ms": mean_ms, "median_ms": med_ms}, "coco": coco_res, "business": biz_res}, f, ensure_ascii=False, indent=2)
        print(f"Saved report -> {out_p}")


if __name__ == "__main__":
    main()
