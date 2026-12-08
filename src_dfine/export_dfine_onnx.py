#!/usr/bin/env python3
"""
D-FINE-seg ONNX 导出、移动端算子审计与测速脚本（整理归档版）
============================================================
核心特性：
1. 默认导出 opset-17 (dynamo=False legacy exporter)，确保兼容 DirectML / 移动端部署工具链
2. 提供两种分割导出模式：
   - proto（默认）: 拆出图内 [1, 300, Hm, Wm] 巨大 Einsum，改为输出
     (labels, boxes, scores, mask_embeds [1,300,C], mask_feat [1,C,Hm,Wm])，大幅减少计算与带宽
   - standard: 原生整图 mask 点积输出 [1, 300, Hm, Wm]
3. 默认使用 Gather 替代 GridSample（可加 --grid-sample 切换），消除部分端侧 NPU 的 GridSample 回退
4. 支持 --fp16 自动修复 onnxconverter_common 转换后 Cast(to=FLOAT) 节点类型不匹配的问题
5. 支持 --audit 审计移动端敏感算子（GridSample / TopK / Gather / Einsum / Resize 等）
"""
import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from dfine_seg.dl.export import DFINEPostProcessor, _resolve, prepare_export_models, prepare_model
from dfine_seg.model.arch.utils import export_with_grid_sample

SENSITIVE_OPS = [
    "GridSample",
    "DeformConv",
    "MultiHeadAttention",
    "Attention",
    "ScatterND",
    "ScatterElements",
    "GatherND",
    "GatherElements",
    "Gather",
    "TopK",
    "NonZero",
    "NonMaxSuppression",
    "Loop",
    "If",
    "Where",
    "Einsum",
    "Softmax",
    "LayerNormalization",
    "Resize",
    "ArgMax",
    "Split",
    "Tile",
    "Expand",
    "Range",
    "Cast",
]


def parse_imgsz(raw: str):
    parts = [int(x.strip()) for x in str(raw).replace("x", ",").split(",") if x.strip()]
    if len(parts) == 1:
        return (parts[0], parts[0])
    if len(parts) == 2:
        return (parts[0], parts[1])
    raise ValueError(f"无效的 --imgsz 格式: {raw}")


def parse_args():
    parser = argparse.ArgumentParser(description="D-FINE-seg ONNX 导出与算子审计脚本")
    parser.add_argument("--model", "-m", type=str, required=True, help="训练好的 .pt 权重路径")
    parser.add_argument("--output", "-o", type=str, default=None, help="输出 ONNX 路径（默认同目录生成）")
    parser.add_argument("--task", type=str, default="segment", choices=["segment", "detect"], help="导出任务类型")
    parser.add_argument("--imgsz", type=str, default="544,960", help="输入尺寸 h,w（默认 544,960）")
    parser.add_argument(
        "--mode",
        type=str,
        default="proto",
        choices=["proto", "standard"],
        help="segment 导出模式：proto=prototype分离式（推荐）；standard=原生整图Einsum",
    )
    parser.add_argument("--grid-sample", action="store_true", help="保留 GridSample（默认用 Gather 替换）")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本（默认 17）")
    parser.add_argument("--fp16", action="store_true", help="同时转换并保存 clean FP16 ONNX")
    parser.add_argument("--audit", action="store_true", help="导出后执行算子与端侧敏感算子审计")
    return parser.parse_args()


class ProtoSegExportWrapper(nn.Module):
    """把 300 路 Einsum 拆到图外：仅输出 top-300 检测框/分值与 mask_embeds + mask_feat。"""

    def __init__(self, raw_model, num_classes: int):
        super().__init__()
        self.backbone = raw_model.backbone
        self.encoder = raw_model.encoder
        self.decoder = raw_model.decoder
        self.num_classes = num_classes
        self.post = DFINEPostProcessor(num_classes=num_classes, num_top_queries=300, use_focal_loss=True)

    def forward(self, x):
        feats = self.backbone(x)
        low_level_feat = None
        if len(feats) > len(self.encoder.in_channels):
            low_level_feat = feats[0]
            feats = feats[1:]

        dec = self.decoder
        enc_feats = self.encoder(feats)
        memory, spatial_shapes = dec._get_encoder_input(enc_feats)
        init_ref_contents, init_ref_points_unact, _, _ = dec._get_decoder_input(memory, spatial_shapes)
        out_bboxes, out_logits, _, _, _, _, hs = dec.decoder(
            init_ref_contents,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            dec.dec_bbox_head,
            dec.dec_score_head,
            dec.query_pos_head,
            dec.pre_bbox_head,
            dec.integral,
            dec.up,
            dec.reg_scale,
            attn_mask=None,
            return_queries=True,
        )
        logits = out_logits[-1]
        boxes = out_bboxes[-1]
        h_last = hs[-1]

        mask_in = [low_level_feat, *enc_feats] if low_level_feat is not None else enc_feats
        mask_feat = dec.mask_decoder(mask_in)
        mask_embed = dec.mask_head(h_last) * (dec.mask_dim**-0.5)

        abs_boxes = self.post.norm_xywh_to_abs_xyxy(boxes.flatten(0, 1), x.shape[2], x.shape[3]).view(
            boxes.shape[0], boxes.shape[1], 4
        )
        scores_all = torch.sigmoid(logits).flatten(1)
        topk_scores, topk_idx = torch.topk(scores_all, 300, dim=-1)
        topk_labels = topk_idx % self.num_classes
        topk_qidx = topk_idx // self.num_classes
        batch_idx = torch.arange(abs_boxes.shape[0], device=abs_boxes.device).unsqueeze(1).expand_as(topk_qidx)
        topk_boxes = abs_boxes[batch_idx, topk_qidx]
        topk_embeds = mask_embed[batch_idx, topk_qidx]
        return topk_labels, topk_boxes, topk_scores, topk_embeds, mask_feat


def convert_to_clean_fp16(fp32_path: Path, fp16_path: Path):
    from onnxconverter_common import float16

    m = onnx.load(str(fp32_path))
    m16 = float16.convert_float_to_float16(
        m,
        keep_io_types=True,
        check_fp16_ready=False,
        disable_shape_infer=False,
    )
    graph_out_names = {o.name for o in m16.graph.output}
    vi_types = {vi.name: vi.type.tensor_type.elem_type for vi in m16.graph.value_info}
    fixed = 0
    for node in m16.graph.node:
        if node.op_type == "Cast" and not any(o in graph_out_names for o in node.output):
            for attr in node.attribute:
                if attr.name == "to" and attr.i == 1:
                    out_t = vi_types.get(node.output[0], 0)
                    if out_t == 10 or not node.name.startswith("graph_"):
                        attr.i = 10
                        fixed += 1
    del m16.graph.value_info[:]
    onnx.save(m16, str(fp16_path))
    print(f"[FP16] {fp16_path} ({fp16_path.stat().st_size / 1e6:.2f} MB, fixed {fixed} Cast nodes)")


def audit_onnx(onnx_path: Path):
    m = onnx.load(str(onnx_path))
    ops = Counter(n.op_type for n in m.graph.node)
    sens = {k: ops[k] for k in SENSITIVE_OPS if ops[k] > 0}
    print(f"\n=== ONNX Audit: {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) ===")
    print(f"  Opset: {[o.version for o in m.opset_import]} | Total nodes: {len(m.graph.node)} | Unique ops: {len(ops)}")
    print(f"  Sensitive ops: {sens}")
    print(f"  Top 12 ops   : {ops.most_common(12)}")


def main():
    args = parse_args()
    ckpt = Path(args.model).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到模型权重: {ckpt}")

    hw = parse_imgsz(args.imgsz)
    state_dict, spec = _resolve(ckpt, args.task, hw)

    if args.output:
        out_path = Path(args.output).resolve()
    else:
        suffix = f"_{args.task}_{hw[0]}x{hw[1]}_{args.mode if args.task == 'segment' else 'det'}_op{args.opset}.onnx"
        out_path = ckpt.with_name(ckpt.stem + suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x = torch.randn(1, spec["in_channels"], *spec["img_size"])
    t0 = time.perf_counter()

    if args.task == "segment" and args.mode == "proto":
        raw_model = prepare_model(spec, state_dict, "cpu", dynamic=False)
        export_model = ProtoSegExportWrapper(raw_model, spec["num_classes"]).eval()
        out_names = ["labels", "boxes", "scores", "mask_embeds", "mask_feat"]
    else:
        _, export_model = prepare_export_models(spec, state_dict, "cpu", False, dynamic=False)
        out_names = ["labels", "boxes", "scores"] + (["masks"] if args.task == "segment" else [])

    ctx = export_with_grid_sample() if args.grid_sample else torch.no_grad()
    with ctx, torch.no_grad():
        torch.onnx.export(
            export_model,
            x,
            str(out_path),
            opset_version=args.opset,
            input_names=["input"],
            output_names=out_names,
            dynamo=False,
            do_constant_folding=True,
        )
    print(f"[ONNX OK] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {time.perf_counter() - t0:.1f}s)")

    if args.fp16:
        fp16_path = out_path.with_name(out_path.stem + "_fp16.onnx")
        convert_to_clean_fp16(out_path, fp16_path)
        if args.audit:
            audit_onnx(fp16_path)

    if args.audit:
        audit_onnx(out_path)


if __name__ == "__main__":
    main()
