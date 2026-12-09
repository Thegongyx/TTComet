#!/usr/bin/env python3
"""
ONNX INT8 静态量化（QDQ，面向 AMD NPU / VitisAI EP）
=====================================================
把 fp32 的 YOLO26-seg onnx 量化成 INT8（u8 激活 / s8 权重，per-channel），
输出被 VitisAI EP（AMD XDNA NPU）接受的 QDQ 模型。

VitisAI EP 只接管 **量化子图**：fp16/fp32 模型在 NPU 上一个节点都不会接
（实测 sess.get_providers() 只剩 CPU），所以上 NPU 必须先过这一步。

流程要点:
  - 输入必须是 **fp32** onnx（fp16 模型先用 src/export_onnx.py 不带 --half 重导）；
  - 校准集用 letterbox（114 填充、BGR→RGB、/255、NCHW）预处理，与
    src/inference_video_npu.py / webui 的推理预处理保持一致；
  - 默认 QDQ + u8/s8 + per-channel，这是 Ryzen AI 文档里认可的
    「ONNX quantizer 产出的 U8S8 模型」。

用法:
    # 1) 先导 fp32 onnx
    python src/export_onnx.py --model models/m960n.pt `
        --output models/m960n_fp32.onnx --imgsz 960 --simplify --opset 17

    # 2) 量化 (校准集默认 train_data/all22_split/images/train)
    python src/quantize_onnx_int8.py `
        --model models/m960n_fp32.onnx `
        --output models/m960n_int8.onnx `
        --calib-dir train_data/all22_split/images/train --calib-count 64

    # 3) 验证 (--probe 会显示「量化算子: True」，auto 才会优先走 NPU)
    python src/inference_video_npu.py --probe --model models/m960n_int8.onnx
    python src/inference_video_npu.py --video tmp/clip.mp4 --ep npu `
        --model models/m960n_int8.onnx --max-frames 100 --no-detection-video
"""

import os
import sys
import glob
import time
import argparse
import random

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


# ==================== 校准数据 ====================
class LetterboxCalibrationReader(CalibrationDataReader):
    """把校准图片按推理时的预处理转成 NCHW float32 blob。

    与 inference_video_npu.py 的 preprocess 完全一致:
      letterbox 到 (imgsz, imgsz), 空边填 114, BGR→RGB, /255, NCHW。
    """

    def __init__(self, image_paths, input_name, imgsz_w, imgsz_h=None):
        self.input_name = input_name
        self.imgsz_w = int(imgsz_w)
        self.imgsz_h = int(imgsz_h or imgsz_w)
        self.images = list(image_paths)
        self.idx = 0

    def _preprocess(self, path):
        img = cv2.imread(path)
        if img is None:
            return None
        h, w = img.shape[:2]
        dst_w, dst_h = self.imgsz_w, self.imgsz_h
        # 长边归一 + 居中补边（与移动端 native_yuv.cpp / export_rtmdet_mobile.py 一致；
        # 方形输入时与原来的 min(size/h, size/w) 等价）
        scale = max(dst_w, dst_h) / float(max(w, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        canvas = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
        ox, oy = (dst_w - nw) // 2, (dst_h - nh) // 2
        x0, x1 = max(0, ox), min(dst_w, ox + nw)
        y0, y1 = max(0, oy), min(dst_h, oy + nh)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = cv2.resize(
                img, (nw, nh), interpolation=cv2.INTER_LINEAR)[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        img = canvas
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, (dst_w, dst_h),
                                     swapRB=True, crop=False, ddepth=cv2.CV_32F)
        return blob

    def get_next(self):
        """返回一帧 {input_name: blob}；数据用完返回 None。"""
        while self.idx < len(self.images):
            path = self.images[self.idx]
            self.idx += 1
            blob = self._preprocess(path)
            if blob is not None:
                return {self.input_name: blob}
        return None

    def rewind(self):
        self.idx = 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        blob = self._preprocess(self.images[idx])
        return {self.input_name: blob}


# ==================== 工具 ====================
def _model_io(model_path):
    m = onnx.load(model_path, load_external_data=False)
    inp = m.graph.input[0]
    dtype = onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type)
    dims = [d.dim_value or 0 for d in inp.type.tensor_type.shape.dim]
    return inp.name, dtype, dims


def _collect_images(calib_dir, count, seed=0):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(calib_dir, "**", e), recursive=True)
    files = sorted(set(files))
    if not files:
        return []
    rnd = random.Random(seed)
    if count and count < len(files):
        files = rnd.sample(files, count)
    return files


def _summary(model_path):
    m = onnx.load(model_path, load_external_data=False)
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return ops, len(m.graph.node)


# ==================== 主流程 ====================
def parse_args():
    p = argparse.ArgumentParser(
        description="ONNX INT8 静态量化 (QDQ, u8/s8) — 面向 AMD NPU / VitisAI EP",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", "-m", required=True, help="输入 fp32 onnx 路径")
    p.add_argument("--output", "-o", required=True, help="输出 INT8 onnx 路径")
    p.add_argument("--calib-dir", required=True,
                   help="校准图片目录 (递归找 jpg/png), 例: train_data/all22_split/images/train")
    p.add_argument("--calib-count", type=int, default=64, help="校准图片数量 (0=全部)")
    p.add_argument("--imgsz", type=int, default=0, help="0 = 用模型静态输入尺寸")
    p.add_argument("--format", type=str, default="qdq", choices=["qdq", "qoperator"],
                   help="qdq=QDQ 算子 (推荐, NPU 友好) / qoperator=QLinear* 融合算子")
    p.add_argument("--activation-type", type=str, default="uint8",
                   choices=["uint8", "int8"], help="激活量化类型 (NPU 用 u8s8)")
    p.add_argument("--weight-type", type=str, default="int8", choices=["int8"])
    p.add_argument("--no-per-channel", action="store_true", help="按 per-tensor 量化权重")
    p.add_argument("--no-pre-process", action="store_true",
                   help="跳过 quant_pre_process (符号推断+简化), 模型已经简化过时可跳过")
    p.add_argument("--calibrate-method", type=str, default="minmax",
                   choices=["minmax", "percentile", "entropy"],
                   help="校准方法; 检测头塌成 0 时用 percentile 往往能救回来")
    p.add_argument("--percentile", type=float, default=99.999,
                   help="--calibrate-method percentile 时的分位数")
    p.add_argument("--symmetric-activation", action="store_true",
                   help="激活也用对称范围 (默认非对称)")
    p.add_argument("--op-types-to-exclude-output", type=str, default="",
                   help="这些算子类型 (逗号分隔) 的输出不做量化, 例: Sigmoid,Softmax")
    p.add_argument("--nodes-to-exclude", type=str, default="",
                   help="不量化的节点名 (逗号分隔), 可先用 onnx 看节点名")
    p.add_argument("--exclude-prefix", type=str, default="",
                   help="不量化的节点名前缀 (逗号分隔), 例: /model.23/ 表示整个检测头留 fp32")
    p.add_argument("--calib-ep", type=str, default="auto", choices=["auto", "cpu", "dml", "cuda"],
                   help="校准前向用哪个 EP: auto=DML→CPU (GPU 快 5~7 倍); 量化本身仍是 CPU 计算")
    p.add_argument("--backend", type=str, default="ort", choices=["ort", "quark"],
                   help="ort=ONNX Runtime 静态量化 (通用); quark=AMD Quark (Ryzen AI NPU 原生格式)")
    p.add_argument("--quark-config", type=str, default="XINT8",
                   choices=["XINT8", "A8W8", "A16W8", "BF16"],
                   help="Quark 量化格式: XINT8=NPU 原生(2 的幂对称) / A8W8=浮点 scale / A16W8=高精度")
    p.add_argument("--quark-nhwc", action="store_true",
                   help="Quark 把整图转成 NHWC (Ryzen AI NPU 原生布局, 通常明显更快)")
    p.add_argument("--quark-cache", action="store_true", default=True,
                   help="(占位) Quark 图优化缓存")
    p.add_argument("--recipe", type=str, default="plain", choices=["plain", "ultralytics", "npu"],
                   help="plain=按参数直接量化; ultralytics=官方 recipe (只量化 Conv/Gemm/MatMul); "
                        "npu=head 整体留 float, 其余(含 Mul/Add/Sigmoid)全量化 → NPU 能接管更大子图")
    p.add_argument("--rewrite-split", action="store_true",
                   help="把多输出 Split 改写成 Slice (Vitis AI NPU 编译器不支持多输出 Split, 会 abort)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _rewrite_split_to_slice(model_path, out_path):
    """把多输出的 Split 改成多个 Slice。

    Vitis AI EP（NPU）编译器硬检查 `outputs.size() == 1`，遇到多输出 Split 直接
    进程级 abort（YOLO 的 C2PSA / attention 块里有这种 Split）。Slice 是语义等价的
    单输出算子，EP 支持。
    """
    from onnx import helper, numpy_helper, shape_inference
    m = onnx.load(model_path)
    try:
        inf = shape_inference.infer_shapes(m)
    except Exception:
        inf = m
    shapes = {}
    for coll in (inf.graph.input, inf.graph.value_info, inf.graph.output):
        for vi in coll:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims:
                shapes[vi.name] = dims

    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_nodes, new_inits, used_split_inits = [], [], set()
    n_rewritten = 0
    for node in m.graph.node:
        if node.op_type != "Split" or len(node.output) <= 1:
            new_nodes.append(node)
            continue
        axis, splits = 0, None
        for a in node.attribute:
            if a.name == "axis":
                axis = a.i
            elif a.name == "split":
                splits = list(a.ints)
        if splits is None and len(node.input) > 1 and node.input[1] in inits:
            splits = [int(v) for v in inits[node.input[1]].ravel()]
            used_split_inits.add(node.input[1])
        if splits is None:
            shape = shapes.get(node.input[0])
            n_out = len(node.output)
            if not shape or axis >= len(shape) or shape[axis] <= 0 \
               or shape[axis] % n_out != 0:
                new_nodes.append(node)      # 改不了就原样保留
                continue
            splits = [shape[axis] // n_out] * n_out
        if sum(splits) != sum(splits):      # 占位，防御性
            new_nodes.append(node)
            continue

        cum = 0
        for i, size in enumerate(splits):
            st = numpy_helper.from_array(np.array([cum], dtype=np.int64),
                                         name=f"{node.name}_slice_start_{i}")
            en = numpy_helper.from_array(np.array([cum + int(size)], dtype=np.int64),
                                         name=f"{node.name}_slice_end_{i}")
            ax = numpy_helper.from_array(np.array([axis], dtype=np.int64),
                                         name=f"{node.name}_slice_axis_{i}")
            new_inits += [st, en, ax]
            new_nodes.append(helper.make_node(
                "Slice", [node.input[0], st.name, en.name, ax.name],
                [node.output[i]], name=f"{node.name}_slice_{i}"))
            cum += int(size)
        n_rewritten += 1

    if n_rewritten == 0:
        return model_path, 0
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    m.graph.initializer.extend(new_inits)
    keep = [i for i in m.graph.initializer if i.name not in used_split_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep)
    onnx.save(m, out_path)
    return out_path, n_rewritten


def _ultralytics_excludes(model_path):
    """Ultralytics 官方 INT8 口径要排除的节点: 非 Conv/Gemm/MatMul, 以及 head 边界。"""
    import re
    g = onnx.load(model_path, load_external_data=False).graph
    pats = [re.compile(r".*\.2/Conv$"), re.compile(r".*/dfl/")]
    return [n.name for n in g.node
            if n.op_type not in {"Conv", "Gemm", "MatMul"}
            or any(p.match(n.name) for p in pats)]


def _run_quark(args, reader, model_for_quant, input_name, imgsz):
    """AMD Quark 量化 (Ryzen AI NPU 原生格式: XINT8 / A8W8 / A16W8)。"""
    # Quark 在 import 期会 JIT 编译 custom_ops（需要 MSVC cl.exe）。量化本身只是
    # Python 侧的图改写，不需要那个运行期自定义算子库；本机没装 MSVC 时先打桩跳过，
    # 否则整包 import 直接抛 RuntimeError。
    try:
        import quark.common.torch_cpp_ext as _tce
        _tce.load_or_jit_stable_abi = lambda *a, **k: None
    except Exception:
        pass

    try:
        from quark.onnx import ModelQuantizer, QConfig
    except ImportError as e:
        print(f"❌ 未安装 amd-quark: pip install amd-quark  ({e})")
        sys.exit(1)

    print(f"Quark     : config={args.quark_config}  "
          f"(XINT8=NPU 原生 2 的幂对称 / A8W8=浮点 scale / A16W8=高精度)")
    print(f"            input={input_name} {imgsz}x{imgsz}, 校准 {len(reader)} 张")
    config = QConfig.get_default_config(args.quark_config)
    if args.quark_nhwc:
        config.global_quant_config.convert_nchw_to_nhwc = True
        print("布局      : NCHW → NHWC (Quark convert_nchw_to_nhwc=True)")
    if args.recipe == "ultralytics":
        # Quark 默认量化整张图, output0 里 box(像素) 与 score(0~1) 共用 scale 会把 score 归零
        # (实测 XINT8 全图量化 → 检出 0)。这里套用官方口径: 只量化权重算子, head 留 float。
        excl = _ultralytics_excludes(model_for_quant)
        config.global_quant_config.nodes_to_exclude = excl
        print(f"recipe    : ultralytics → 排除 {len(excl)} 个节点 (只量化 Conv/Gemm/MatMul)")
    quantizer = ModelQuantizer(config)

    t0 = time.time()
    quantizer.quantize_model(model_for_quant, args.output, reader)
    dt = time.time() - t0

    ops, n_nodes = _summary(args.output)
    size_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f"\n✅ Quark 量化完成 {dt:.1f}s → {args.output}  ({size_mb:.1f} MB)")
    print(f"   节点数 {n_nodes} | QuantizeLinear {ops.get('QuantizeLinear', 0)} | "
          f"DequantizeLinear {ops.get('DequantizeLinear', 0)} | "
          f"QLinearConv {ops.get('QLinearConv', 0)}")
    print("\n下一步:")
    print(f"   python src/inference_video_npu.py --probe --model {args.output}")
    print(f"   python src/inference_video_npu.py --video <clip> --ep npu "
          f"--model {args.output} --max-frames 100 --no-detection-video")


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f"❌ 模型不存在: {args.model}")
        sys.exit(1)

    input_name, dtype, dims = _model_io(args.model)
    print("=" * 64)
    print("🔢 ONNX INT8 量化 (QDQ)")
    print("=" * 64)
    print(f"输入模型 : {args.model}")
    print(f"           输入 {input_name} {dtype} {dims}")
    if "FLOAT16" in dtype:
        print("❌ 输入模型是 fp16, 量化工具要求 fp32。请先重导:")
        print("   python src/export_onnx.py --model models/m960n.pt "
              "--output models/m960n_fp32.onnx --imgsz 960 --simplify --opset 17")
        sys.exit(1)
    if "FLOAT" not in dtype:
        print(f"❌ 只支持 float32 输入模型, 当前 {dtype}")
        sys.exit(1)

    # 输入尺寸: 非方形模型（如 RTMDet 960x544）按图里的 H/W 取，--imgsz 仍可强制成方形
    in_w = int(args.imgsz or (dims[3] if len(dims) == 4 and dims[3] else 960))
    in_h = int(args.imgsz or (dims[2] if len(dims) == 4 and dims[2] else in_w))
    imgsz = max(in_w, in_h)          # Quark 分支只要单值
    print(f"           推理尺寸 {in_w}x{in_h}")

    images = _collect_images(args.calib_dir, args.calib_count, args.seed)
    if not images:
        print(f"❌ 校准目录里没有图片: {args.calib_dir}")
        sys.exit(1)
    print(f"校准集   : {len(images)} 张  (目录 {args.calib_dir})")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    # 量化前预处理: 符号 shape 推断 + 简化 (Quark 自己会做图优化, 跳过避免双重改写)
    model_for_quant = args.model
    if args.rewrite_split:
        rw = os.path.join("tmp", "nosplit_" + os.path.basename(model_for_quant))
        model_for_quant, n_rw = _rewrite_split_to_slice(model_for_quant, rw)
        print(f"图改写    : 多输出 Split → Slice {n_rw} 处 → {model_for_quant}")
    if not args.no_pre_process and args.backend == "ort":
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            pre = os.path.join("tmp", "quant_pre_" + os.path.basename(model_for_quant))
            os.makedirs("tmp", exist_ok=True)
            print("预处理   : quant_pre_process ...")
            t0 = time.time()
            quant_pre_process(model_for_quant, pre, skip_symbolic_shape=False)
            model_for_quant = pre
            print(f"           完成 {time.time() - t0:.1f}s → {pre}")
        except Exception as e:
            print(f"⚠️ quant_pre_process 失败, 直接用原模型: {type(e).__name__}: {e}")

    reader = LetterboxCalibrationReader(images, input_name, in_w, in_h)
    act_type = QuantType.QUInt8 if args.activation_type == "uint8" else QuantType.QInt8
    fmt = QuantFormat.QDQ if args.format == "qdq" else QuantFormat.QOperator
    calib_method = {"minmax": CalibrationMethod.MinMax,
                    "percentile": CalibrationMethod.Percentile,
                    "entropy": CalibrationMethod.Entropy}[args.calibrate_method]
    nodes_to_exclude = [n.strip() for n in args.nodes_to_exclude.split(",") if n.strip()]
    per_channel = not args.no_per_channel
    if args.recipe == "ultralytics":
        # 官方 YOLO26 INT8 recipe (ultralytics/utils/export/onnx.py + 新版 head 边界排除):
        #   只量化有权重的算子, head 解码全部留 float —— 否则 output0 里 box(像素) 和
        #   score(0~1) 共用一个 INT8 scale, score 会被整体舍成 0 (实测过)。
        import re
        g = onnx.load(model_for_quant, load_external_data=False).graph
        pats = [re.compile(r".*\.2/Conv$"), re.compile(r".*/dfl/")]
        auto_excl = [n.name for n in g.node
                     if n.op_type not in {"Conv", "Gemm", "MatMul"}
                     or any(p.match(n.name) for p in pats)]
        for name in auto_excl:
            if name not in nodes_to_exclude:
                nodes_to_exclude.append(name)
        per_channel = True
        print(f"recipe    : ultralytics (排除 {len(auto_excl)} 个节点, 只量化 Conv/Gemm/MatMul)")
    elif args.recipe == "npu":
        # NPU 版: head 整个留 float (保证 score/output0 不被单一 INT8 scale 压坏),
        # backbone/neck 里除 Conv 外的 Add/Mul/Sigmoid/Concat 也量化, 让 VitisAI EP
        # 能接管更大的连续子图 (否则每个 Conv 都要和 CPU 来回搬)。
        g = onnx.load(model_for_quant, load_external_data=False).graph
        auto_excl = [n.name for n in g.node
                     if n.name.startswith("/model.23/")]
        for name in auto_excl:
            if name not in nodes_to_exclude:
                nodes_to_exclude.append(name)
        per_channel = True
        print(f"recipe    : npu (head 整体留 float, 排除 {len(auto_excl)} 个节点; "
              f"backbone/neck 含 Mul/Add/Sigmoid 全量化)")
    prefixes = [p.strip() for p in args.exclude_prefix.split(",") if p.strip()]
    if prefixes:
        # 量化用的是 quant_pre_process 之后的图, 节点名基本保留原前缀
        src_model = onnx.load(model_for_quant, load_external_data=False)
        for n in src_model.graph.node:
            if any(n.name.startswith(p) for p in prefixes):
                nodes_to_exclude.append(n.name)
        print(f"前缀排除  : {prefixes} → {len(nodes_to_exclude)} 个节点不量化")

    # 校准前向跑在哪: DML 比 CPU 快很多; 量化(权重量化/图改写)本身始终是 CPU 计算
    avail = ort.get_available_providers()
    if args.calib_ep == "cpu":
        calib_providers = ["CPUExecutionProvider"]
    elif args.calib_ep == "dml":
        calib_providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif args.calib_ep == "cuda":
        calib_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:   # auto
        calib_providers = None
        for ep in ("DmlExecutionProvider", "CUDAExecutionProvider"):
            if ep in avail:
                calib_providers = [ep, "CPUExecutionProvider"]
                break
        if calib_providers is None:
            calib_providers = ["CPUExecutionProvider"]
    print(f"校准 EP   : {calib_providers}")

    if args.backend == "quark":
        return _run_quark(args, reader, model_for_quant, input_name, imgsz)

    print(f"量化参数 : {fmt.name} / act={act_type.name} / weight={QuantType.QInt8.name} / "
          f"per_channel={per_channel} / calib={args.calibrate_method}"
          f"{('(' + str(args.percentile) + ')') if args.calibrate_method == 'percentile' else ''}")
    if args.op_types_to_exclude_output:
        print(f"           不量化输出: {args.op_types_to_exclude_output}")
    if nodes_to_exclude:
        print(f"           排除节点: {len(nodes_to_exclude)} 个")
    t0 = time.time()
    quantize_static(
        model_input=model_for_quant,
        model_output=args.output,
        calibration_data_reader=reader,
        quant_format=fmt,
        activation_type=act_type,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=False,
        calibrate_method=calib_method,
        nodes_to_exclude=nodes_to_exclude or None,
        calibration_providers=calib_providers,
        extra_options={
            # 权重对称 + 激活非对称 = 标准 u8s8
            "ActivationSymmetric": bool(args.symmetric_activation),
            "WeightSymmetric": True,
            "DedicatedQDQPair": False,
            "CalibPercentile": float(args.percentile),
            # Sigmoid/Softmax 这类输出的量化范围很容易被压坏 (检测头直接变 0)
            "OpTypesToExcludeOutputQuantization": args.op_types_to_exclude_output,
        },
    )
    dt = time.time() - t0

    ops, n_nodes = _summary(args.output)
    size_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f"\n✅ 量化完成 {dt:.1f}s → {args.output}  ({size_mb:.1f} MB)")
    print(f"   节点数 {n_nodes} | QuantizeLinear {ops.get('QuantizeLinear', 0)} | "
          f"DequantizeLinear {ops.get('DequantizeLinear', 0)}")
    print("\n下一步:")
    print(f"   python src/inference_video_npu.py --probe --model {args.output}")
    print(f"   python src/inference_video_npu.py --video <clip> --ep npu "
          f"--model {args.output} --max-frames 100 --no-detection-video")


if __name__ == "__main__":
    main()
