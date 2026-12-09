#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTMDet-Ins 乒乓球指标追踪与最优权重保存（对齐 src/train_pingpong_v2.py）
=======================================================================
包含两个组件：
  1. PingPongCocoMetric(CocoMetric):
     mmdet 原生 CocoMetric(classwise=True) 只记录每类的 AP (mAP50-95)，
     不单独记录每类的 AP50 (mAP50)。本子类直接从 COCOeval.eval['precision']
     中提取每个类别的 Box/Seg AP50 与 AP (mAP50-95)，写入 eval_results，
     以便精准追踪"乒乓球 mAP50"。
  2. PingPongBestCheckpointHook(Hook):
     在每次验证结束后检查乒乓球指标，自动保存：
       - best_class_<id>_map50.pth     : 乒乓球 Box mAP50 最高（优先保留）
       - best_class_<id>_ap.pth        : 乒乓球 Box mAP50-95 最高
       - best_class_<id>_seg_map50.pth : 乒乓球 Seg mAP50 最高
     同时支持基于乒乓球 Box mAP50 的早停（Early Stopping），防止过拟合。
"""

import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, is_norm
from mmcv.ops import batched_nms
from mmengine.hooks import Hook
from mmengine.model import bias_init_with_prob, constant_init, normal_init
from mmengine.registry import HOOKS, METRICS
from mmengine.runner import Runner
from mmengine.structures import InstanceData
from mmdet.evaluation.metrics import CocoMetric
from mmdet.models.dense_heads import RTMDetInsSepBNHead
from mmdet.models.dense_heads.rtmdet_ins_head import MaskFeatModule
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.models.task_modules.assigners import DynamicSoftLabelAssigner
from mmdet.models.task_modules.assigners.assign_result import AssignResult
from mmdet.models.task_modules.assigners.dynamic_soft_label_assigner import (
    EPS,
    INF,
    center_of_mass,
)
from mmdet.models.utils import (
    filter_scores_and_topk,
    select_single_mlvl,
    sigmoid_geometric_mean,
)
from mmdet.registry import MODELS, TASK_UTILS
from mmdet.structures.bbox import (
    BaseBoxes,
    cat_boxes,
    get_box_tensor,
    get_box_wh,
    scale_boxes,
)
from mmdet.utils import ConfigType, InstanceList, OptInstanceList, reduce_mean


@METRICS.register_module(force=True)
class PingPongCocoMetric(CocoMetric):
    """扩展 CocoMetric：额外计算并输出每个类别的 mAP50 和 mAP50-95（Box + Seg）。"""

    def evaluate(self, size: int) -> dict:
        # 拦截 COCOeval.summarize，直接抓取 bbox / segm 的完整 precision 矩阵
        from pycocotools.cocoeval import COCOeval

        captured: Dict[str, np.ndarray] = {}
        orig_summarize = COCOeval.summarize

        def _wrapped_summarize(coco_eval_self):
            orig_summarize(coco_eval_self)
            iou_type = getattr(coco_eval_self.params, "iouType", None)
            prec = coco_eval_self.eval.get("precision", None)
            if iou_type and prec is not None:
                # precision shape: [T, R, K, A, M]
                # T=0 对应 IoU=0.50; A=0 对应 area=all; M=2 对应 maxDets=100
                captured[iou_type] = np.array(prec, copy=True)

        COCOeval.summarize = _wrapped_summarize
        try:
            metrics = super().evaluate(size)
        finally:
            COCOeval.summarize = orig_summarize

        if not captured:
            return metrics

        classes = self.dataset_meta.get("classes", ())
        prefix = self.prefix or "coco"

        for iou_type, prec in captured.items():
            # prec: [T, R, K, A, M]
            num_cls = prec.shape[2]
            max_det_idx = min(2, prec.shape[4] - 1)
            for ci in range(min(num_cls, len(classes))):
                cname = classes[ci]
                # mAP50-95 (all IoU thresholds)
                p_all = prec[:, :, ci, 0, max_det_idx]
                p_all = p_all[p_all > -1]
                ap_all = float(np.mean(p_all)) if p_all.size > 0 else 0.0

                # mAP50 (IoU = 0.50 -> index 0)
                p_50 = prec[0, :, ci, 0, max_det_idx]
                p_50 = p_50[p_50 > -1]
                ap_50 = float(np.mean(p_50)) if p_50.size > 0 else 0.0

                metrics[f"{prefix}/{iou_type}_cls{ci}_mAP"] = round(ap_all, 4)
                metrics[f"{prefix}/{iou_type}_cls{ci}_mAP50"] = round(ap_50, 4)
                metrics[f"{prefix}/{iou_type}_{cname}_mAP50"] = round(ap_50, 4)

        return metrics


def _save_model_weights(runner: Runner, save_path: Path, extra_meta: Dict) -> bool:
    """只保存推理权重（剥离 optimizer state），若启用 EMA 则优先保存 EMA 权重以与验证分数一致。"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    target_model = None
    is_ema = False
    for h in getattr(runner, "hooks", []):
        if type(h).__name__ == "EMAHook" and getattr(h, "ema_model", None) is not None:
            target_model = h.ema_model.module
            is_ema = True
            break

    if target_model is None:
        target_model = runner.model
        if hasattr(target_model, "module"):
            target_model = target_model.module

    ckpt = {
        "meta": {
            "epoch": runner.epoch,
            "iter": runner.iter,
            "is_ema": is_ema,
            "dataset_meta": getattr(runner.val_dataloader.dataset, "metainfo", {}),
            **extra_meta,
        },
        "state_dict": {k: v.detach().cpu() for k, v in target_model.state_dict().items()},
    }
    try:
        torch.save(ckpt, str(save_path))
        return True
    except Exception as e:
        print(f"⚠️ 保存权重失败 {save_path}: {e}")
        return False


def _format_per_class_table(
    metrics: Dict[str, float],
    class_names: Sequence[str],
    prefix: str,
    highlight_cls: int,
) -> str:
    has_segm = f"{prefix}/segm_cls0_mAP50" in metrics
    header = f"{'类别':>16s}  {'Box mAP50':>10s} {'Box mAP':>9s}"
    if has_segm:
        header += f"  {'Seg mAP50':>10s} {'Seg mAP':>9s}"
    lines = [header, "-" * len(header)]

    for ci, cname in enumerate(class_names):
        mark = " ★" if ci == highlight_cls else ""
        b50 = metrics.get(f"{prefix}/bbox_cls{ci}_mAP50", float("nan"))
        bap = metrics.get(f"{prefix}/bbox_cls{ci}_mAP", float("nan"))
        row = f"{cname + mark:>16s}  {b50:10.4f} {bap:9.4f}"
        if has_segm:
            s50 = metrics.get(f"{prefix}/segm_cls{ci}_mAP50", float("nan"))
            sap = metrics.get(f"{prefix}/segm_cls{ci}_mAP", float("nan"))
            row += f"  {s50:10.4f} {sap:9.4f}"
        lines.append(row)

    all_b50 = metrics.get(f"{prefix}/bbox_mAP_50", float("nan"))
    all_bap = metrics.get(f"{prefix}/bbox_mAP", float("nan"))
    lines.append("-" * len(header))
    summary_row = f"{'[ALL 综合]':>16s}  {all_b50:10.4f} {all_bap:9.4f}"
    if has_segm:
        all_s50 = metrics.get(f"{prefix}/segm_mAP_50", float("nan"))
        all_sap = metrics.get(f"{prefix}/segm_mAP", float("nan"))
        summary_row += f"  {all_s50:10.4f} {all_sap:9.4f}"
    lines.append(summary_row)
    return "\n".join(lines)


@HOOKS.register_module(force=True)
class PingPongBestCheckpointHook(Hook):
    """
    优先保留乒乓球 mAP50 最高的模型（同时追踪乒乓球 mAP50-95 与 Seg mAP50），
    并支持基于乒乓球 mAP50 的 Early Stopping。
    """

    priority = "LOW"  # 在 EMAHook (NORMAL) 把 EMA 权重同步到模型之后执行

    def __init__(
        self,
        class_names: Sequence[str],
        track_class_id: int = 0,
        prefix: str = "coco",
        patience: int = 40,
        min_delta: float = 1e-4,
        stage2_start: int = -1,
        mask_class_ids: Optional[Sequence[int]] = None,
    ):
        self.class_names = list(class_names)
        self.track_class_id = int(track_class_id)
        self.prefix = prefix
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.stage2_start = int(stage2_start)
        self.mask_class_ids = (
            tuple(int(c) for c in mask_class_ids) if mask_class_ids else None
        )

        self.best_ball_map50 = {"score": -1.0, "epoch": -1, "metrics": None, "path": None}
        self.best_ball_ap = {"score": -1.0, "epoch": -1, "metrics": None, "path": None}
        self.best_seg_map50 = {"score": -1.0, "epoch": -1, "metrics": None, "path": None}
        self.no_improve_evals = 0
        self._stage2_reset_done = False

    def after_val_epoch(self, runner: Runner, metrics: Optional[Dict[str, float]] = None) -> None:
        if not metrics or runner.rank != 0:
            return

        if (
            self.stage2_start > 0
            and not self._stage2_reset_done
            and runner.epoch >= self.stage2_start
        ):
            self.no_improve_evals = 0
            self._stage2_reset_done = True
            print(
                f"🔄 [Stage 2] epoch={runner.epoch} 已关闭 Mosaic 进入干净全图精调，"
                "重置早停计数以确保完整收尾。"
            )

        cid = self.track_class_id
        cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"cls{cid}"
        weights_dir = Path(runner.work_dir) / "weights"

        ball_b50 = metrics.get(f"{self.prefix}/bbox_cls{cid}_mAP50", None)
        ball_bap = metrics.get(f"{self.prefix}/bbox_cls{cid}_mAP", None)
        ball_s50 = metrics.get(f"{self.prefix}/segm_cls{cid}_mAP50", None)

        improved_primary = False

        # 1. 优先：乒乓球 Box mAP50 最高
        if ball_b50 is not None and ball_b50 > self.best_ball_map50["score"] + self.min_delta:
            save_path = weights_dir / f"best_class_{cid}_map50.pth"
            if _save_model_weights(
                runner,
                save_path,
                {"metric": "ball_bbox_mAP50", "score": ball_b50, "class_id": cid, "class_name": cname},
            ):
                self.best_ball_map50.update(
                    {"score": ball_b50, "epoch": runner.epoch, "metrics": dict(metrics), "path": save_path}
                )
                improved_primary = True
                print(f"\n{'=' * 72}")
                print(
                    f"🏓 [优先保存: 类别{cid}({cname}) Box mAP50 ↑] "
                    f"epoch={runner.epoch}  mAP50={ball_b50:.4f} → {save_path}"
                )
                print(_format_per_class_table(metrics, self.class_names, self.prefix, cid))
                print(f"{'=' * 72}")

        # 2. 乒乓球 Box mAP50-95 最高（高精度落点定位）
        if ball_bap is not None and ball_bap > self.best_ball_ap["score"] + self.min_delta:
            save_path = weights_dir / f"best_class_{cid}_ap.pth"
            if _save_model_weights(
                runner,
                save_path,
                {"metric": "ball_bbox_mAP", "score": ball_bap, "class_id": cid, "class_name": cname},
            ):
                self.best_ball_ap.update(
                    {"score": ball_bap, "epoch": runner.epoch, "metrics": dict(metrics), "path": save_path}
                )
                print(
                    f"🎯 [类别{cid}({cname}) Box mAP50-95 ↑] "
                    f"epoch={runner.epoch}  AP={ball_bap:.4f} → {save_path}"
                )

        # 3. 分割 mAP50 最高（若指定 mask_class_ids 如球桌+球网，则追踪其平均 Seg mAP50；否则追踪乒乓球 Seg mAP50）
        if self.mask_class_ids:
            seg_vals = [
                metrics.get(f"{self.prefix}/segm_cls{mc}_mAP50", None)
                for mc in self.mask_class_ids
            ]
            if all(v is not None for v in seg_vals):
                seg_score = float(sum(seg_vals) / len(seg_vals))
                seg_names = "+".join(
                    self.class_names[mc] if 0 <= mc < len(self.class_names) else f"cls{mc}"
                    for mc in self.mask_class_ids
                )
                if seg_score > self.best_seg_map50["score"] + self.min_delta:
                    save_path = weights_dir / "best_table_net_seg_map50.pth"
                    if _save_model_weights(
                        runner,
                        save_path,
                        {
                            "metric": "mask_classes_segm_mAP50",
                            "score": seg_score,
                            "mask_class_ids": list(self.mask_class_ids),
                        },
                    ):
                        self.best_seg_map50.update(
                            {"score": seg_score, "epoch": runner.epoch, "metrics": dict(metrics), "path": save_path}
                        )
                        detail = " ".join(
                            f"{self.class_names[mc] if 0 <= mc < len(self.class_names) else mc}={v:.4f}"
                            for mc, v in zip(self.mask_class_ids, seg_vals)
                        )
                        print(
                            f"🧩 [{seg_names} 平均 Seg mAP50 ↑] "
                            f"epoch={runner.epoch}  avg={seg_score:.4f} ({detail}) → {save_path}"
                        )
        elif ball_s50 is not None and ball_s50 > self.best_seg_map50["score"] + self.min_delta:
            save_path = weights_dir / f"best_class_{cid}_seg_map50.pth"
            if _save_model_weights(
                runner,
                save_path,
                {"metric": "ball_segm_mAP50", "score": ball_s50, "class_id": cid, "class_name": cname},
            ):
                self.best_seg_map50.update(
                    {"score": ball_s50, "epoch": runner.epoch, "metrics": dict(metrics), "path": save_path}
                )
                print(
                    f"🧩 [类别{cid}({cname}) Seg mAP50 ↑] "
                    f"epoch={runner.epoch}  Seg_mAP50={ball_s50:.4f} → {save_path}"
                )

        # 4. Early Stopping（防过拟合，基于主指标：乒乓球 Box mAP50）
        if self.patience > 0 and ball_b50 is not None:
            if improved_primary:
                self.no_improve_evals = 0
            else:
                self.no_improve_evals += 1
                if self.no_improve_evals >= self.patience:
                    print(
                        f"\n⏹️ [EarlyStopping] 类别{cid}({cname}) Box mAP50 连续 "
                        f"{self.no_improve_evals} 次验证未提升 (最优={self.best_ball_map50['score']:.4f} "
                        f"@ epoch {self.best_ball_map50['epoch']})，提前终止训练以防过拟合。"
                    )
                    runner.train_loop._max_epochs = runner.epoch

    def after_train(self, runner: Runner) -> None:
        if runner.rank != 0:
            return
        cid = self.track_class_id
        cname = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"cls{cid}"
        print("\n" + "=" * 84)
        print(f"  📦 RTMDet-Ins-S 训练完成 — 乒乓球({cname})最优模型总览")
        print("=" * 84)
        seg_title = (
            "  球桌+球网 平均 Seg mAP50 最高 (分割掩码)"
            if self.mask_class_ids
            else "  乒乓球 Seg mAP50 最高 (分割掩码)"
        )
        for title, st in [
            ("★ 乒乓球 Box mAP50 最高 (推荐优先)", self.best_ball_map50),
            ("  乒乓球 Box mAP50-95 最高 (精确落点)", self.best_ball_ap),
            (seg_title, self.best_seg_map50),
        ]:
            if st["epoch"] >= 0 and st["path"] is not None:
                p = Path(st["path"])
                sz = f" [{p.stat().st_size / 1024 / 1024:.1f} MB]" if p.exists() else ""
                print(f"✅ {title}{sz}")
                print(f"   epoch={st['epoch']} | score={st['score']:.4f} | 路径: {p}")
            else:
                print(f"⚪ {title}: 未产生有效保存")
        print("=" * 84)


@MODELS.register_module(force=True)
class WeightedRTMDetInsSepBNHead(RTMDetInsSepBNHead):
    """
    面向小目标乒乓球的解耦加权 RTMDet-Ins 分割检测头（方案 2 架构最优解）：
      1. 支持 focus_class_id / focus_class_weight（如 5.0x 强化乒乓球 Cls + BBox 监督）。
      2. 支持 mask_start_level > 0（解耦层级：Box 分支走 P2~P5 [4,8,16,32]，
         Mask 分支与 kernel 分支仅接 P3~P5 [8,16,32]，砍掉 240x240 P2 掩码重算力）。
      3. 支持 mask_class_ids（如仅对 球桌+球网 计算掩码 Loss 与推理动态卷积解码，
         彻底消除其余类别无用掩码梯度与推理耗时）。
    """

    def __init__(
        self,
        *args,
        focus_class_id: int = -1,
        focus_class_weight: float = 1.0,
        mask_start_level: int = 0,
        mask_class_ids: Optional[Sequence[int]] = None,
        **kwargs,
    ) -> None:
        self.focus_class_id = int(focus_class_id)
        self.focus_class_weight = float(focus_class_weight)
        self.mask_start_level = int(mask_start_level)
        self.mask_class_ids = (
            tuple(int(c) for c in mask_class_ids)
            if mask_class_ids is not None and len(mask_class_ids) > 0
            else None
        )
        # 推理快速路径（默认关，训练/验证行为完全不变）：
        #   True 时 results.masks 只包含 mask 类别的行，并额外给出 results.masks_indices，
        #   避免为每个检测框都分配一张 (H, W) 全分辨率空掩码。
        #   1080p 下 N≈80 时每帧可省掉约 160 MB 的 bool 张量分配（仅逐帧推理脚本使用）。
        #   置 True 后必须用 masks_indices 做 det 索引 → mask 行 的映射。
        self.masks_only_for_mask_classes = False
        self._last_featmap_sizes: Optional[List[Tuple[int, int]]] = None
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """构建层级：mask_start_level==0 走原版；>0 时 Box 走全层级，Mask/Kernel 仅走 P3~P5。"""
        if self.mask_start_level <= 0:
            super()._init_layers()
            return

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.kernel_convs = nn.ModuleList()

        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        self.rtm_kernel = nn.ModuleList()
        self.rtm_obj = nn.ModuleList()

        weight_nums, bias_nums = [], []
        for i in range(self.num_dyconvs):
            if i == 0:
                weight_nums.append((self.num_prototypes + 2) * self.dyconv_channels)
                bias_nums.append(self.dyconv_channels)
            elif i == self.num_dyconvs - 1:
                weight_nums.append(self.dyconv_channels)
                bias_nums.append(1)
            else:
                weight_nums.append(self.dyconv_channels * self.dyconv_channels)
                bias_nums.append(self.dyconv_channels)
        self.weight_nums = weight_nums
        self.bias_nums = bias_nums
        self.num_gen_params = sum(weight_nums) + sum(bias_nums)
        pred_pad_size = self.pred_kernel_size // 2

        num_box_levels = len(self.prior_generator.strides)
        num_mask_levels = num_box_levels - self.mask_start_level
        if num_mask_levels < 1:
            raise ValueError(
                f"mask_start_level={self.mask_start_level} 过大，strides={self.prior_generator.strides}"
            )

        for _ in range(num_box_levels):
            cls_convs = nn.ModuleList()
            reg_convs = nn.ModuleList()
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                cls_convs.append(
                    ConvModule(
                        chn,
                        self.feat_channels,
                        3,
                        stride=1,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg,
                    )
                )
                reg_convs.append(
                    ConvModule(
                        chn,
                        self.feat_channels,
                        3,
                        stride=1,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg,
                    )
                )
            self.cls_convs.append(cls_convs)
            self.reg_convs.append(cls_convs)

            self.rtm_cls.append(
                nn.Conv2d(
                    self.feat_channels,
                    self.num_base_priors * self.cls_out_channels,
                    self.pred_kernel_size,
                    padding=pred_pad_size,
                )
            )
            self.rtm_reg.append(
                nn.Conv2d(
                    self.feat_channels,
                    self.num_base_priors * 4,
                    self.pred_kernel_size,
                    padding=pred_pad_size,
                )
            )
            if self.with_objectness:
                self.rtm_obj.append(
                    nn.Conv2d(
                        self.feat_channels,
                        1,
                        self.pred_kernel_size,
                        padding=pred_pad_size,
                    )
                )

        for _ in range(num_mask_levels):
            kernel_convs = nn.ModuleList()
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                kernel_convs.append(
                    ConvModule(
                        chn,
                        self.feat_channels,
                        3,
                        stride=1,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg,
                    )
                )
            self.kernel_convs.append(kernel_convs)
            self.rtm_kernel.append(
                nn.Conv2d(
                    self.feat_channels,
                    self.num_gen_params,
                    self.pred_kernel_size,
                    padding=pred_pad_size,
                )
            )

        if self.share_conv:
            for n in range(num_box_levels):
                for i in range(self.stacked_convs):
                    self.cls_convs[n][i].conv = self.cls_convs[0][i].conv
                    self.reg_convs[n][i].conv = self.reg_convs[0][i].conv

        self.mask_head = MaskFeatModule(
            in_channels=self.in_channels,
            feat_channels=self.feat_channels,
            stacked_convs=4,
            num_levels=num_mask_levels,
            num_prototypes=self.num_prototypes,
            act_cfg=self.act_cfg,
            norm_cfg=self.norm_cfg,
        )

    def init_weights(self) -> None:
        """分别遍历 rtm_cls / rtm_reg / rtm_kernel，避免长度不同时 zip 漏初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                normal_init(m, mean=0, std=0.01)
            if is_norm(m):
                constant_init(m, 1)
        bias_cls = bias_init_with_prob(0.01)
        for rtm_cls in self.rtm_cls:
            normal_init(rtm_cls, std=0.01, bias=bias_cls)
        for rtm_reg in self.rtm_reg:
            normal_init(rtm_reg, std=0.01, bias=1)
        if self.with_objectness:
            for rtm_obj in self.rtm_obj:
                normal_init(rtm_obj, std=0.01, bias=bias_cls)

    def forward(self, feats: Tuple[torch.Tensor, ...]) -> tuple:
        if self.mask_start_level <= 0:
            return super().forward(feats)

        mask_feat = self.mask_head(feats[self.mask_start_level :])
        cls_scores = []
        bbox_preds = []
        kernel_preds = []

        for idx, (x, stride) in enumerate(zip(feats, self.prior_generator.strides)):
            cls_feat = x
            reg_feat = x
            for cls_layer in self.cls_convs[idx]:
                cls_feat = cls_layer(cls_feat)
            cls_score = self.rtm_cls[idx](cls_feat)

            for reg_layer in self.reg_convs[idx]:
                reg_feat = reg_layer(reg_feat)

            if self.with_objectness:
                objectness = self.rtm_obj[idx](reg_feat)
                cls_score = inverse_sigmoid(
                    sigmoid_geometric_mean(cls_score, objectness)
                )

            reg_dist = F.relu(self.rtm_reg[idx](reg_feat)) * stride[0]
            cls_scores.append(cls_score)
            bbox_preds.append(reg_dist)

            if idx >= self.mask_start_level:
                k_idx = idx - self.mask_start_level
                kernel_feat = x
                for kernel_layer in self.kernel_convs[k_idx]:
                    kernel_feat = kernel_layer(kernel_feat)
                kernel_preds.append(self.rtm_kernel[k_idx](kernel_feat))

        return tuple(cls_scores), tuple(bbox_preds), tuple(kernel_preds), mask_feat

    def _mask_predict_by_feat_single(
        self, mask_feat: torch.Tensor, kernels: torch.Tensor, priors: torch.Tensor
    ) -> torch.Tensor:
        if self.mask_start_level <= 0:
            return super()._mask_predict_by_feat_single(mask_feat, kernels, priors)

        num_inst = priors.shape[0]
        h, w = mask_feat.size()[-2:]
        if num_inst < 1:
            return torch.empty(
                size=(num_inst, h, w),
                dtype=mask_feat.dtype,
                device=mask_feat.device,
            )
        if len(mask_feat.shape) < 4:
            mask_feat = mask_feat.unsqueeze(0)

        coord = self.prior_generator.single_level_grid_priors(
            (h, w), level_idx=self.mask_start_level, device=mask_feat.device
        ).reshape(1, -1, 2)
        points = priors[:, :2].reshape(-1, 1, 2)
        strides = priors[:, 2:].reshape(-1, 1, 2)
        relative_coord = (points - coord).permute(0, 2, 1) / (
            strides[..., 0].reshape(-1, 1, 1) * 8
        )
        relative_coord = relative_coord.reshape(num_inst, 2, h, w)

        mask_feat_cat = torch.cat(
            [relative_coord, mask_feat.repeat(num_inst, 1, 1, 1)], dim=1
        )
        weights, biases = self.parse_dynamic_params(kernels)

        n_layers = len(weights)
        x = mask_feat_cat.reshape(1, -1, h, w)
        for i, (weight, bias) in enumerate(zip(weights, biases)):
            x = F.conv2d(x, weight, bias=bias, stride=1, padding=0, groups=num_inst)
            if i < n_layers - 1:
                x = F.relu(x)
        x = x.reshape(num_inst, h, w)
        return x

    def loss_by_feat(
        self,
        cls_scores: List[torch.Tensor],
        bbox_preds: List[torch.Tensor],
        kernel_preds: List[torch.Tensor],
        mask_feat: torch.Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        batch_gt_instances_ignore: OptInstanceList = None,
    ):
        self._last_featmap_sizes = [tuple(fm.size()[-2:]) for fm in cls_scores]
        return super().loss_by_feat(
            cls_scores,
            bbox_preds,
            kernel_preds,
            mask_feat,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore,
        )

    def loss_by_feat_single(
        self,
        cls_score: torch.Tensor,
        bbox_pred: torch.Tensor,
        labels: torch.Tensor,
        label_weights: torch.Tensor,
        bbox_targets: torch.Tensor,
        assign_metrics: torch.Tensor,
        stride: Sequence[int],
    ):
        if self.focus_class_id < 0 or abs(self.focus_class_weight - 1.0) < 1e-6:
            return super().loss_by_feat_single(
                cls_score,
                bbox_pred,
                labels,
                label_weights,
                bbox_targets,
                assign_metrics,
                stride,
            )

        assert stride[0] == stride[1], "h stride is not equal to w stride!"
        cls_score = (
            cls_score.permute(0, 2, 3, 1)
            .reshape(-1, self.cls_out_channels)
            .contiguous()
        )
        bbox_pred = bbox_pred.reshape(-1, 4)
        bbox_targets = bbox_targets.reshape(-1, 4)
        labels = labels.reshape(-1)
        assign_metrics = assign_metrics.reshape(-1)
        label_weights = label_weights.reshape(-1)

        # 分类损失：放大目标类别（乒乓球）正样本的样本权重
        focus_mask = labels == self.focus_class_id
        if focus_mask.any():
            weighted_label_weights = label_weights.clone()
            weighted_label_weights[focus_mask] = (
                weighted_label_weights[focus_mask] * self.focus_class_weight
            )
        else:
            weighted_label_weights = label_weights

        targets = (labels, assign_metrics)
        loss_cls = self.loss_cls(
            cls_score, targets, weighted_label_weights, avg_factor=1.0
        )

        # FG cat_id: [0, num_classes - 1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0) & (labels < bg_class_ind)).nonzero().squeeze(1)

        if len(pos_inds) > 0:
            pos_bbox_targets = bbox_targets[pos_inds]
            pos_bbox_pred = bbox_pred[pos_inds]
            raw_pos_bbox_weight = assign_metrics[pos_inds]

            pos_focus = labels[pos_inds] == self.focus_class_id
            if pos_focus.any():
                weighted_pos_bbox_weight = raw_pos_bbox_weight.clone()
                weighted_pos_bbox_weight[pos_focus] = (
                    weighted_pos_bbox_weight[pos_focus] * self.focus_class_weight
                )
            else:
                weighted_pos_bbox_weight = raw_pos_bbox_weight

            loss_bbox = self.loss_bbox(
                pos_bbox_pred,
                pos_bbox_targets,
                weight=weighted_pos_bbox_weight,
                avg_factor=1.0,
            )
            bbox_avg_factor = raw_pos_bbox_weight.sum()
        else:
            loss_bbox = bbox_pred.sum() * 0
            bbox_avg_factor = bbox_targets.new_tensor(0.0)

        # 返回未乘倍率前的原始 avg_factor，避免分母抵消加权效果
        return loss_cls, loss_bbox, assign_metrics.sum(), bbox_avg_factor

    def loss_mask_by_feat(
        self,
        mask_feats: torch.Tensor,
        flatten_kernels: torch.Tensor,
        sampling_results_list: list,
        batch_gt_instances: list,
    ) -> torch.Tensor:
        if (
            self.mask_start_level <= 0
            and self.mask_class_ids is None
            and (self.focus_class_id < 0 or abs(self.focus_class_weight - 1.0) < 1e-6)
        ):
            return super().loss_mask_by_feat(
                mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances
            )

        skip_prefix_anchors = 0
        if self.mask_start_level > 0:
            if not self._last_featmap_sizes or len(self._last_featmap_sizes) <= self.mask_start_level:
                raise RuntimeError("WeightedRTMDetInsSepBNHead 缺少有效的 _last_featmap_sizes。")
            for lv in range(self.mask_start_level):
                h_lv, w_lv = self._last_featmap_sizes[lv]
                skip_prefix_anchors += h_lv * w_lv * self.num_base_priors
            h_target, w_target = self._last_featmap_sizes[self.mask_start_level]
            h_p2, w_p2 = self._last_featmap_sizes[0]

        mask_cls_t = (
            mask_feats.new_tensor(self.mask_class_ids, dtype=torch.long)
            if self.mask_class_ids is not None
            else None
        )

        batch_pos_mask_logits = []
        pos_gt_masks = []
        pos_gt_labels = []

        for mask_feat, kernels, sampling_results, gt_instances in zip(
            mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances
        ):
            pos_priors = sampling_results.pos_priors
            pos_inds = sampling_results.pos_inds
            pos_assigned = sampling_results.pos_assigned_gt_inds

            if gt_instances.masks.numel() == 0 or pos_inds.numel() == 0:
                continue

            gt_labels = gt_instances.labels[pos_assigned]
            gt_masks = gt_instances.masks[pos_assigned, :]

            if mask_cls_t is not None:
                keep_m = torch.isin(gt_labels, mask_cls_t)
                if not keep_m.any():
                    continue
                pos_inds = pos_inds[keep_m]
                pos_priors = pos_priors[keep_m]
                gt_masks = gt_masks[keep_m]
                gt_labels = gt_labels[keep_m]

            if self.mask_start_level > 0:
                in_prefix = pos_inds < skip_prefix_anchors
                k_inds = pos_inds - skip_prefix_anchors
                if in_prefix.any():
                    # 极少数落入 P2 的目标映射到对应 P3 坐标的 kernel
                    prefix_inds = pos_inds[in_prefix]
                    factor = 2 ** self.mask_start_level
                    y = (prefix_inds // w_p2) // factor
                    x = (prefix_inds % w_p2) // factor
                    y = y.clamp(max=h_target - 1)
                    x = x.clamp(max=w_target - 1)
                    k_inds[in_prefix] = y * w_target + x
                pos_kernels = kernels[k_inds]
            else:
                pos_kernels = kernels[pos_inds]

            pos_mask_logits = self._mask_predict_by_feat_single(
                mask_feat, pos_kernels, pos_priors
            )
            batch_pos_mask_logits.append(pos_mask_logits)
            pos_gt_masks.append(gt_masks)
            pos_gt_labels.append(gt_labels)

        if not batch_pos_mask_logits:
            return mask_feats.sum() * 0.0 + flatten_kernels.sum() * 0.0

        pos_gt_masks = torch.cat(pos_gt_masks, 0)
        batch_pos_mask_logits = torch.cat(batch_pos_mask_logits, 0)
        pos_gt_labels = torch.cat(pos_gt_labels, 0)

        num_pos = batch_pos_mask_logits.shape[0]
        num_pos_avg = (
            reduce_mean(mask_feats.new_tensor([num_pos])).clamp_(min=1).item()
        )
        if num_pos == 0:
            return mask_feats.sum() * 0.0 + flatten_kernels.sum() * 0.0

        mask_stride = self.prior_generator.strides[self.mask_start_level][0]
        scale = mask_stride // self.mask_loss_stride
        batch_pos_mask_logits = F.interpolate(
            batch_pos_mask_logits.unsqueeze(0),
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        pos_gt_masks = pos_gt_masks[
            :,
            self.mask_loss_stride // 2 :: self.mask_loss_stride,
            self.mask_loss_stride // 2 :: self.mask_loss_stride,
        ]

        # 若显式指定了 mask_class_ids（如仅球桌+球网），不向 focus_class_id 额外乘 5x
        if (
            self.mask_class_ids is None
            and self.focus_class_id >= 0
            and abs(self.focus_class_weight - 1.0) >= 1e-6
        ):
            mask_weights = torch.ones(
                num_pos,
                dtype=batch_pos_mask_logits.dtype,
                device=batch_pos_mask_logits.device,
            )
            focus_mask = pos_gt_labels == self.focus_class_id
            if focus_mask.any():
                mask_weights[focus_mask] = self.focus_class_weight
        else:
            mask_weights = None

        loss_mask = self.loss_mask(
            batch_pos_mask_logits,
            pos_gt_masks,
            weight=mask_weights,
            avg_factor=num_pos_avg,
        )
        return loss_mask

    def _predict_by_feat_single(
        self,
        cls_score_list: List[torch.Tensor],
        bbox_pred_list: List[torch.Tensor],
        kernel_pred_list: List[torch.Tensor],
        mask_feat: torch.Tensor,
        score_factor_list: List[torch.Tensor],
        mlvl_priors: List[torch.Tensor],
        img_meta: dict,
        cfg: ConfigType,
        rescale: bool = False,
        with_nms: bool = True,
    ) -> InstanceData:
        if self.mask_start_level <= 0 and self.mask_class_ids is None:
            return super()._predict_by_feat_single(
                cls_score_list,
                bbox_pred_list,
                kernel_pred_list,
                mask_feat,
                score_factor_list,
                mlvl_priors,
                img_meta,
                cfg,
                rescale=rescale,
                with_nms=with_nms,
            )

        with_score_factors = score_factor_list[0] is not None
        cfg = copy.deepcopy(self.test_cfg if cfg is None else cfg)
        img_shape = img_meta["img_shape"]
        nms_pre = cfg.get("nms_pre", -1)

        mlvl_bbox_preds = []
        mlvl_kernels = []
        mlvl_valid_priors = []
        mlvl_scores = []
        mlvl_labels = []
        mlvl_score_factors = [] if with_score_factors else None

        if self.mask_start_level > 0:
            base_kp = kernel_pred_list[0]
            h_base, w_base = base_kp.shape[-2:]
            base_kp_flat = base_kp.permute(1, 2, 0).reshape(-1, self.num_gen_params)

        for level_idx, (cls_score, bbox_pred, score_factor, priors) in enumerate(
            zip(cls_score_list, bbox_pred_list, score_factor_list, mlvl_priors)
        ):
            assert cls_score.size()[-2:] == bbox_pred.size()[-2:]
            h_lv, w_lv = cls_score.shape[-2:]

            dim = self.bbox_coder.encode_size
            bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, dim)
            if with_score_factors:
                score_factor = score_factor.permute(1, 2, 0).reshape(-1).sigmoid()
            cls_score_flat = cls_score.permute(1, 2, 0).reshape(
                -1, self.cls_out_channels
            )
            scores = (
                cls_score_flat.sigmoid()
                if self.use_sigmoid_cls
                else cls_score_flat.softmax(-1)[:, :-1]
            )
            score_thr = cfg.get("score_thr", 0)

            if level_idx >= self.mask_start_level:
                kp = kernel_pred_list[level_idx - self.mask_start_level]
                kernel_pred = kp.permute(1, 2, 0).reshape(-1, self.num_gen_params)
                results = filter_scores_and_topk(
                    scores,
                    score_thr,
                    nms_pre,
                    dict(bbox_pred=bbox_pred, priors=priors, kernel_pred=kernel_pred),
                )
                scores, labels, keep_idxs, filtered_results = results
                bbox_pred = filtered_results["bbox_pred"]
                priors = filtered_results["priors"]
                kernel_pred = filtered_results["kernel_pred"]
            else:
                results = filter_scores_and_topk(
                    scores,
                    score_thr,
                    nms_pre,
                    dict(bbox_pred=bbox_pred, priors=priors),
                )
                scores, labels, keep_idxs, filtered_results = results
                bbox_pred = filtered_results["bbox_pred"]
                priors = filtered_results["priors"]
                factor = 2 ** (self.mask_start_level - level_idx)
                y = ((keep_idxs // w_lv) // factor).clamp(max=h_base - 1)
                x = ((keep_idxs % w_lv) // factor).clamp(max=w_base - 1)
                kernel_pred = base_kp_flat[y * w_base + x]

            if with_score_factors:
                score_factor = score_factor[keep_idxs]
                mlvl_score_factors.append(score_factor)

            mlvl_bbox_preds.append(bbox_pred)
            mlvl_valid_priors.append(priors)
            mlvl_scores.append(scores)
            mlvl_labels.append(labels)
            mlvl_kernels.append(kernel_pred)

        bbox_pred = torch.cat(mlvl_bbox_preds)
        priors = cat_boxes(mlvl_valid_priors)
        bboxes = self.bbox_coder.decode(priors[..., :2], bbox_pred, max_shape=img_shape)

        results = InstanceData()
        results.bboxes = bboxes
        results.priors = priors
        results.scores = torch.cat(mlvl_scores)
        results.labels = torch.cat(mlvl_labels)
        results.kernels = torch.cat(mlvl_kernels)
        if with_score_factors:
            results.score_factors = torch.cat(mlvl_score_factors)

        return self._bbox_mask_post_process(
            results=results,
            mask_feat=mask_feat,
            cfg=cfg,
            rescale=rescale,
            with_nms=with_nms,
            img_meta=img_meta,
        )

    def _bbox_mask_post_process(
        self,
        results: InstanceData,
        mask_feat: torch.Tensor,
        cfg: ConfigType,
        rescale: bool = False,
        with_nms: bool = True,
        img_meta: Optional[dict] = None,
    ) -> InstanceData:
        if self.mask_start_level <= 0 and self.mask_class_ids is None:
            return super()._bbox_mask_post_process(
                results,
                mask_feat,
                cfg,
                rescale=rescale,
                with_nms=with_nms,
                img_meta=img_meta,
            )

        mask_stride = self.prior_generator.strides[self.mask_start_level][0]
        if rescale:
            assert img_meta.get("scale_factor") is not None
            scale_factor = [1 / s for s in img_meta["scale_factor"]]
            results.bboxes = scale_boxes(results.bboxes, scale_factor)

        if hasattr(results, "score_factors"):
            score_factors = results.pop("score_factors")
            results.scores = results.scores * score_factors

        if cfg.get("min_bbox_size", -1) >= 0:
            w, h = get_box_wh(results.bboxes)
            valid_mask = (w > cfg.min_bbox_size) & (h > cfg.min_bbox_size)
            if not valid_mask.all():
                results = results[valid_mask]

        assert with_nms, "with_nms must be True for RTMDet-Ins"
        out_h, out_w = (
            img_meta["ori_shape"][:2]
            if rescale
            else (mask_feat.shape[-2] * mask_stride, mask_feat.shape[-1] * mask_stride)
        )

        if results.bboxes.numel() > 0:
            bboxes = get_box_tensor(results.bboxes)
            det_bboxes, keep_idxs = batched_nms(
                bboxes, results.scores, results.labels, cfg.nms
            )
            results = results[keep_idxs]
            results.scores = det_bboxes[:, -1]
            results = results[: cfg.max_per_img]

            if self.mask_class_ids is not None:
                mask_cls_t = results.labels.new_tensor(
                    self.mask_class_ids, dtype=results.labels.dtype
                )
                need_mask = torch.isin(results.labels, mask_cls_t)
            else:
                need_mask = torch.ones(
                    len(results), dtype=torch.bool, device=results.bboxes.device
                )

            if need_mask.any():
                sub_logits = self._mask_predict_by_feat_single(
                    mask_feat, results.kernels[need_mask], results.priors[need_mask]
                )
                sub_logits = F.interpolate(
                    sub_logits.unsqueeze(0),
                    scale_factor=mask_stride,
                    mode="bilinear",
                )
                if rescale:
                    ori_h, ori_w = img_meta["ori_shape"][:2]
                    sub_logits = F.interpolate(
                        sub_logits,
                        size=[
                            math.ceil(sub_logits.shape[-2] * scale_factor[0]),
                            math.ceil(sub_logits.shape[-1] * scale_factor[1]),
                        ],
                        mode="bilinear",
                        align_corners=False,
                    )[..., :ori_h, :ori_w]
                sub_masks = sub_logits.sigmoid().squeeze(0) > cfg.mask_thr_binary
                if getattr(self, "masks_only_for_mask_classes", False):
                    # 推理快速路径：只算 mask 类别的行，放进 metainfo（不能写 results.masks，
                    # 因为 InstanceData 的所有 data_field 长度必须等于框数）：
                    #   results.metainfo["masks_compact"] : (n_need, H, W)
                    #   results.metainfo["masks_need"]    : (N,) bool，哪些框有掩码
                    # 注意这里**不做 nonzero**：nonzero 会让 GPU 同步（1080p 下 ~4ms/次），
                    # 索引映射交给消费者在它自己的 .cpu() 同步点顺手算。
                    results.set_metainfo({
                        "masks_compact": sub_masks,
                        "masks_need": need_mask,
                    })
                else:
                    full_masks = torch.zeros(
                        size=(len(results), sub_masks.shape[-2], sub_masks.shape[-1]),
                        dtype=torch.bool,
                        device=results.bboxes.device,
                    )
                    full_masks[need_mask] = sub_masks
                    results.masks = full_masks
            elif getattr(self, "masks_only_for_mask_classes", False):
                results.set_metainfo({
                    "masks_compact": torch.zeros(
                        size=(0, out_h, out_w),
                        dtype=torch.bool,
                        device=results.bboxes.device,
                    ),
                    "masks_need": torch.zeros(
                        (len(results),), dtype=torch.bool, device=results.bboxes.device
                    ),
                })
            else:
                results.masks = torch.zeros(
                    size=(len(results), out_h, out_w),
                    dtype=torch.bool,
                    device=results.bboxes.device,
                )
        else:
            results.masks = torch.zeros(
                size=(0, out_h, out_w),
                dtype=torch.bool,
                device=results.bboxes.device,
            )

        return results


@TASK_UTILS.register_module(force=True)
class SmallObjDynamicSoftLabelAssigner(DynamicSoftLabelAssigner):
    """
    小目标保底分配器：
      原版 DynamicSoftLabelAssigner 硬性要求网格点 prior_center 必须严格落入 GT 框内。
      当极小目标（如 3~7px 乒乓球）落入步长网格间隙、框内命中 0 个网格点时，该 GT 会静默变为背景。
      本子类在命中 0 个网格点时，自动将最小步长层距离其中心最近的 fallback_topk 个网格点纳入候选正样本。
    """

    def __init__(self, *args, fallback_topk: int = 4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fallback_topk = int(fallback_topk)

    def assign(
        self,
        pred_instances: InstanceData,
        gt_instances: InstanceData,
        gt_instances_ignore: Optional[InstanceData] = None,
        **kwargs,
    ) -> AssignResult:
        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels
        num_gt = gt_bboxes.size(0)

        decoded_bboxes = pred_instances.bboxes
        pred_scores = pred_instances.scores
        priors = pred_instances.priors
        num_bboxes = decoded_bboxes.size(0)

        assigned_gt_inds = decoded_bboxes.new_full((num_bboxes,), 0, dtype=torch.long)
        if num_gt == 0 or num_bboxes == 0:
            max_overlaps = decoded_bboxes.new_zeros((num_bboxes,))
            if num_gt == 0:
                assigned_gt_inds[:] = 0
            assigned_labels = decoded_bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
            return AssignResult(
                num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels
            )

        prior_center = priors[:, :2]
        if isinstance(gt_bboxes, BaseBoxes):
            is_in_gts = gt_bboxes.find_inside_points(prior_center)
            box_centers = gt_bboxes.centers
        else:
            lt_ = prior_center[:, None] - gt_bboxes[:, :2]
            rb_ = gt_bboxes[:, 2:] - prior_center[:, None]
            deltas = torch.cat([lt_, rb_], dim=-1)
            is_in_gts = deltas.min(dim=-1).values > 0
            box_centers = (gt_bboxes[:, :2] + gt_bboxes[:, 2:]) / 2.0

        # 小目标保底回退：若某些 GT 框内没有任何网格点，在最小 stride 层取最近点兜底
        empty_gt_inds = (is_in_gts.sum(dim=0) == 0).nonzero(as_tuple=False).squeeze(1)
        if empty_gt_inds.numel() > 0 and self.fallback_topk > 0:
            min_stride = priors[:, 2].min()
            min_stride_inds = (priors[:, 2] == min_stride).nonzero(as_tuple=False).squeeze(1)
            if min_stride_inds.numel() > 0:
                min_centers = prior_center[min_stride_inds]
                empty_centers = box_centers[empty_gt_inds]
                dists = torch.cdist(empty_centers.float(), min_centers.float())
                k = min(self.fallback_topk, int(min_stride_inds.numel()))
                _, nearest_local = torch.topk(dists, k=k, dim=1, largest=False)
                nearest_priors = min_stride_inds[nearest_local]
                for idx_i, gt_i in enumerate(empty_gt_inds.tolist()):
                    is_in_gts[nearest_priors[idx_i], gt_i] = True

        valid_mask = is_in_gts.sum(dim=1) > 0
        valid_decoded_bbox = decoded_bboxes[valid_mask]
        valid_pred_scores = pred_scores[valid_mask]
        num_valid = valid_decoded_bbox.size(0)

        if num_valid == 0:
            max_overlaps = decoded_bboxes.new_zeros((num_bboxes,))
            assigned_labels = decoded_bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
            return AssignResult(
                num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels
            )

        if hasattr(gt_instances, "masks"):
            gt_center = center_of_mass(gt_instances.masks, eps=EPS)
        else:
            gt_center = box_centers

        valid_prior = priors[valid_mask]
        strides = valid_prior[:, 2]
        distance = (
            (valid_prior[:, None, :2] - gt_center[None, :, :]).pow(2).sum(-1).sqrt()
            / strides[:, None]
        )
        soft_center_prior = torch.pow(10, distance - self.soft_center_radius)

        pairwise_ious = self.iou_calculator(valid_decoded_bbox, gt_bboxes)
        iou_cost = -torch.log(pairwise_ious + EPS) * self.iou_weight

        gt_onehot_label = (
            F.one_hot(gt_labels.to(torch.int64), pred_scores.shape[-1])
            .float()
            .unsqueeze(0)
            .repeat(num_valid, 1, 1)
        )
        valid_pred_scores = valid_pred_scores.unsqueeze(1).repeat(1, num_gt, 1)

        soft_label = gt_onehot_label * pairwise_ious[..., None]
        scale_factor = soft_label - valid_pred_scores.sigmoid()
        soft_cls_cost = F.binary_cross_entropy_with_logits(
            valid_pred_scores, soft_label, reduction="none"
        ) * scale_factor.abs().pow(2.0)
        soft_cls_cost = soft_cls_cost.sum(dim=-1)

        cost_matrix = soft_cls_cost + iou_cost + soft_center_prior

        matched_pred_ious, matched_gt_inds = self.dynamic_k_matching(
            cost_matrix, pairwise_ious, num_gt, valid_mask
        )

        assigned_gt_inds[valid_mask] = matched_gt_inds + 1
        assigned_labels = assigned_gt_inds.new_full((num_bboxes,), -1)
        assigned_labels[valid_mask] = gt_labels[matched_gt_inds].long()
        max_overlaps = assigned_gt_inds.new_full((num_bboxes,), -INF, dtype=torch.float32)
        max_overlaps[valid_mask] = matched_pred_ious
        return AssignResult(
            num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels
        )
