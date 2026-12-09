#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
加密资产读取（WebUI 运行时）
============================
打包后的模型/脚本只有 `.enc` 密文，密钥来自构建期生成的 `_assetkey.py`
（随 PYZ 一起编译进 exe）。开发态没有 `.enc` 时自动退回读明文，互不影响。

对外接口：
    asset_bytes(path)      -> bytes | None   有 <path>.enc 时解密返回；否则 None
    session_arg(path)      -> bytes | str   喂给 ort.InferenceSession 的参数（密文→bytes）
    load_module(path)      -> module        加载 .py / .py.enc 为模块（本进程按路径缓存）
    is_protected(path)     -> bool
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

MAGIC = b"TTCE1"
_MODULES: dict[str, types.ModuleType] = {}

_key_cached: bytes | None = None
_key_tried = False


def _key() -> bytes | None:
    """构建期写入 _assetkey.py 的密钥；开发态没有该文件就返回 None。"""
    global _key_cached, _key_tried
    if _key_tried:
        return _key_cached
    _key_tried = True
    try:
        from _assetkey import get as _get_key   # 打包进 PYZ，不在磁盘明文
        k = bytes(_get_key())
        _key_cached = k if len(k) == 32 else None
    except Exception:
        _key_cached = None
    return _key_cached


def is_protected(path: str) -> bool:
    return str(path).endswith(".enc")


def asset_bytes(path: str) -> bytes | None:
    """给一个"明文资产路径"，若存在同名 .enc 则解密返回；否则返回 None。"""
    enc = path if is_protected(path) else path + ".enc"
    if not os.path.exists(enc):
        return None
    key = _key()
    if key is None:
        raise RuntimeError(
            f"资产是加密的（{os.path.basename(enc)}），但当前环境没有解密密钥："
            "请用打包后的 exe 运行，或先执行 packaging/protect_assets.py 生成 _assetkey.py")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    with open(enc, "rb") as f:
        blob = f.read()
    if blob[:5] != MAGIC:
        raise ValueError(f"不是 TTComet 加密资产: {enc}")
    nonce, ct = blob[5:17], blob[17:]
    aad = os.path.basename(path if not is_protected(path) else path[:-4])
    return AESGCM(key).decrypt(nonce, ct, aad.encode("utf-8"))


def session_arg(path: str):
    """ONNX 会话入参：密文 → bytes（不落盘）；明文 → 原路径字符串。"""
    data = asset_bytes(path)
    return data if data is not None else path


def load_module(path: str) -> types.ModuleType:
    """加载 .py 或 .py.enc 为模块对象（按路径缓存，避免重复解密/执行）。"""
    if path in _MODULES:
        return _MODULES[path]
    name = "_pp_" + os.path.splitext(os.path.basename(path))[0].replace(".", "_")
    data = asset_bytes(path)
    if data is not None:
        mod = types.ModuleType(name)
        mod.__file__ = path
        exec(compile(data, path, "exec"), mod.__dict__)   # 源码不落盘
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载脚本: {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _MODULES[path] = mod
    return mod


def find_with_enc(cands: list[str]) -> str | None:
    """在候选路径里找到第一个存在的（明文优先，其次 .enc）。"""
    for c in cands:
        if c and os.path.exists(c):
            return c
    for c in cands:
        if c and os.path.exists(c + ".enc"):
            return c + ".enc"
    return None
