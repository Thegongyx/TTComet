#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMCV-Lite 现代 PyTorch 兼容补丁（PyTorch 2.6 ~ 2.13+ / Windows ROCm / CUDA）
==========================================================================
核心原理：
  RTMDet-Ins 的骨干（CSPNeXt）、颈部（CSPNeXtPAFPN）与动态卷积掩码头
  全部使用标准 PyTorch 算子，不依赖 DCNv2 / RoIAlign 等自定义 CUDA 核。
  真正触发 `ModuleNotFoundError: No module named 'mmcv._ext'` 的仅是后处理
  中的 `mmcv.ops.batched_nms` / `mmcv.ops.nms`。

本模块在 `import mmdet` 之前执行：
  1. 设置 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1（兼容 PyTorch 2.6+ 的 torch.load）
  2. Mock 缺失的 `mmcv._ext`（纯 Python mmcv-lite 不会报导入错误）
  3. 将 `mmcv.ops.batched_nms` / `mmcv.ops.nms` 重定向到 `torchvision.ops`
     （原生走当前 PyTorch 的 ROCm / CUDA GPU 加速）
  4. 如已安装的 mmcv 版本超出 mmdet 硬编码上限，自动放宽检查避免误拦截
"""

import os
import sys
import types
import warnings

_PATCHED = False


def apply_mmcv_compat(verbose: bool = True) -> None:
    """在 import mmdet 之前调用，启用 mmcv-lite + torchvision.ops 兼容层。"""
    global _PATCHED
    if _PATCHED:
        return

    # 1. PyTorch 2.6+ 默认 weights_only=True 会导致加载 OpenMMLab .pth 失败
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    import torch
    import torchvision.ops as tv_ops

    # 2. 检查是否已有原生编译的 mmcv._ext；没有则注入安全替身
    has_native_ext = False
    try:
        import mmcv._ext  # noqa: F401
        has_native_ext = True
    except (ImportError, ModuleNotFoundError):
        class _DummyExtModule(types.ModuleType):
            """为纯 Python mmcv-lite 提供 mmcv._ext 占位模块，绕过 import 阶段检查。"""

            def __getattr__(self, name: str):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)

                def _unimplemented_op(*args, **kwargs):
                    raise NotImplementedError(
                        f"[mmcv_compat] 模型或管线调用了尚未纯 Python 化的 C++ 算子 'mmcv._ext.{name}'。"
                    )

                return _unimplemented_op

        import importlib.machinery

        ext_mod = _DummyExtModule("mmcv._ext")
        ext_mod.__spec__ = importlib.machinery.ModuleSpec("mmcv._ext", None)
        sys.modules["mmcv._ext"] = ext_mod

    # 3. 如果安装的是 mmcv-lite，给 mmcv.ops 补齐 batched_nms / nms
    if not has_native_ext:
        import mmcv
        import mmcv.ops as mmcv_ops

        def _tv_nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
            """使用 torchvision.ops.nms 替代 mmcv.ops.nms。"""
            if boxes.numel() == 0:
                return (
                    boxes.new_empty((0, 5)),
                    boxes.new_empty((0,), dtype=torch.long),
                )
            if score_threshold > 0:
                valid_mask = scores > score_threshold
                valid_inds = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)
                if valid_inds.numel() == 0:
                    return (
                        boxes.new_empty((0, 5)),
                        boxes.new_empty((0,), dtype=torch.long),
                    )
                boxes_f = boxes[valid_inds]
                scores_f = scores[valid_inds]
            else:
                valid_inds = None
                boxes_f = boxes
                scores_f = scores

            # torchvision.ops.nms 要求 float32 / float16 一致
            keep = tv_ops.nms(boxes_f.float(), scores_f.float(), float(iou_threshold))
            if max_num > 0:
                keep = keep[:max_num]

            if valid_inds is not None:
                keep = valid_inds[keep]

            dets = torch.cat([boxes[keep], scores[keep].unsqueeze(-1)], dim=-1)
            return dets, keep

        def _tv_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
            """使用 torchvision.ops.batched_nms 替代 mmcv.ops.batched_nms。"""
            if boxes.numel() == 0:
                return (
                    boxes.new_empty((0, 5)),
                    boxes.new_empty((0,), dtype=torch.long),
                )

            if nms_cfg is None:
                # 不做 NMS，直接按分数降序返回
                scores_sorted, keep = scores.sort(descending=True)
                dets = torch.cat([boxes[keep], scores_sorted.unsqueeze(-1)], dim=-1)
                return dets, keep

            nms_cfg_copy = dict(nms_cfg)
            nms_type = nms_cfg_copy.pop("type", "nms")
            if nms_type not in ("nms", "nms_rotated"):
                warnings.warn(
                    f"[mmcv_compat] nms type='{nms_type}' 不在原生 torchvision 支持列表，已回退标准 NMS。"
                )
            iou_threshold = float(nms_cfg_copy.pop("iou_threshold", 0.5))

            if class_agnostic:
                keep = tv_ops.nms(boxes.float(), scores.float(), iou_threshold)
            else:
                keep = tv_ops.batched_nms(
                    boxes.float(), scores.float(), idxs, iou_threshold
                )

            dets = torch.cat([boxes[keep], scores[keep].unsqueeze(-1)], dim=-1)
            return dets, keep

        # 挂载到 mmcv.ops 及 mmcv.ops.nms 子模块（mmdet 两种导入路径都会用到）
        mmcv_ops.nms = _tv_nms
        mmcv_ops.batched_nms = _tv_batched_nms
        try:
            import mmcv.ops.nms as mmcv_ops_nms
            mmcv_ops_nms.nms = _tv_nms
            mmcv_ops_nms.batched_nms = _tv_batched_nms
        except Exception:
            pass

        if verbose:
            import multiprocessing
            if multiprocessing.current_process().name == "MainProcess":
                print(
                    f"[mmcv_compat] 已启用纯 Python mmcv-lite 兼容层 "
                    f"(mmcv={getattr(mmcv, '__version__', '?')}, "
                    f"torch={torch.__version__}, batched_nms → torchvision.ops)"
                )
    else:
        if verbose:
            print("[mmcv_compat] 检测到原生 mmcv._ext，跳过 monkey-patch。")

    # 4. 放宽 mmdet 对 mmcv 版本号的硬编码上限检查（如 mmcv 2.2.0 触发 <2.2.0 断言）
    _patch_mmdet_mmcv_version_check()

    # 5. 确保 mmengine.utils.dl_utils.misc.mmcv_full_available 返回 False（走 PyTorch 原生分支）
    if not has_native_ext:
        try:
            import mmengine.utils.dl_utils.misc as _mm_misc
            _mm_misc.mmcv_full_available = lambda: False
            import mmengine.model.utils as _mm_model_utils
            if hasattr(_mm_model_utils, "mmcv_full_available"):
                _mm_model_utils.mmcv_full_available = lambda: False
        except Exception:
            pass

    # 6. 修复 Windows 中文系统在重定向 stdout / UTF-8 模式下 mmengine.collect_env 解码 MSVC 输出报 UnicodeDecodeError
    _patch_mmengine_collect_env()

    _PATCHED = True


def _patch_mmengine_collect_env() -> None:
    """防止 Windows 中文版 cl.exe 输出 GBK 字节流导致 mmengine collect_env() 抛出 UnicodeDecodeError。"""
    try:
        import importlib
        import locale
        import torch

        dl_utils_pkg = importlib.import_module("mmengine.utils.dl_utils")
        ce_mod = importlib.import_module("mmengine.utils.dl_utils.collect_env")
        runner_mod = importlib.import_module("mmengine.runner.runner")

        _orig_collect_env = ce_mod.collect_env

        def _safe_collect_env():
            try:
                return _orig_collect_env()
            except UnicodeDecodeError:
                orig_getpref = locale.getpreferredencoding
                orig_dev_enc = os.device_encoding
                try:
                    os.device_encoding = lambda fd: "gbk"
                    locale.getpreferredencoding = lambda do_setlocale=True: "gbk"
                    return _orig_collect_env()
                except Exception:
                    info = {
                        "sys.platform": sys.platform,
                        "Python": sys.version.split()[0],
                        "PyTorch": torch.__version__,
                        "CUDA available": torch.cuda.is_available(),
                    }
                    if torch.cuda.is_available():
                        info["GPU 0"] = torch.cuda.get_device_name(0)
                    return info
                finally:
                    os.device_encoding = orig_dev_enc
                    locale.getpreferredencoding = orig_getpref

        ce_mod.collect_env = _safe_collect_env
        dl_utils_pkg.collect_env = _safe_collect_env
        runner_mod.collect_env = _safe_collect_env
    except Exception:
        pass


def _patch_mmdet_mmcv_version_check() -> None:
    """在首次 import mmdet 前，如果 mmcv 版本 >= 2.2.0，防止 mmdet 3.3.0 断言报错。"""
    try:
        import mmcv
        ver_str = getattr(mmcv, "__version__", "")
        parts = [int(p) for p in ver_str.split(".")[:2] if p.isdigit()]
        if len(parts) >= 2 and (parts[0] > 2 or (parts[0] == 2 and parts[1] >= 2)):
            # mmdet/__init__.py 会校验 mmcv_minimum_version <= mmcv_version < mmcv_maximum_version
            # 直接在 mmdet 加载前不改写磁盘文件，而是临时把 mmcv.__version__ 伪装为 2.1.0，
            # 加载完 mmdet 后再恢复真实版本号
            real_ver = mmcv.__version__
            mmcv.__version__ = "2.1.0"
            try:
                import mmdet  # noqa: F401
            finally:
                mmcv.__version__ = real_ver
    except Exception:
        pass
