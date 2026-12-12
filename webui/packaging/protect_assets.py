#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
打包期的资产加密（模型 .onnx + 高光/后处理脚本 .py）
======================================================
目标：分发出去的 exe 里**没有明文模型和明文脚本**，只有 `.enc` 密文；
密钥在构建期随机生成，只以混淆形式写进 `webui/app/_assetkey.py`（随 PYZ 编译进 exe）。

格式（每个文件独立）：
    magic  b"TTCE1"            5 B
    nonce  12 B                随机
    ct     AES-256-GCM(plaintext, aad=文件名)

用法：
    webui\\.venv\\Scripts\\python.exe packaging\\protect_assets.py          # 生成/刷新 .enc
    webui\\.venv\\Scripts\\python.exe packaging\\protect_assets.py --new-key # 换新密钥（旧 .enc 全部重写）
    webui\\.venv\\Scripts\\python.exe packaging\\protect_assets.py --verify  # 只解密校验，不写文件
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"TTCE1"
_HERE = os.path.dirname(os.path.abspath(__file__))
WEBUI = os.path.dirname(_HERE)                 # webui/
ROOT = os.path.dirname(WEBUI)                  # 项目根
KEY_FILE = os.path.join(WEBUI, "app", "_assetkey.py")
_MASK = 0x5A

MODELS = [
    os.path.join(WEBUI, "models", n)
    for n in ("m960n_fp16_nonms.onnx", "s960n_fp16_nonms.onnx",
              "n960n_fp16_nonms.onnx", "rd_tiny_fp16_v2.onnx")
]
SCRIPTS = [
    os.path.join(ROOT, "src", "pingpong_highlight.py"),
    os.path.join(ROOT, "src", "remove_watermark.py"),
    os.path.join(ROOT, "src", "remove_narration.py"),
    os.path.join(ROOT, "src_rtmdet", "inference_video_rtmdet.py"),
    os.path.join(ROOT, "src_rtmdet", "pingpong_highlight_rtmdet.py"),
]


# ---------------------------------------------------------------------------
# 密钥
# ---------------------------------------------------------------------------
def load_key() -> bytes | None:
    """从已生成的 _assetkey.py 里读回密钥（存在且可解析时）。"""
    if not os.path.exists(KEY_FILE):
        return None
    ns: dict = {}
    try:
        with open(KEY_FILE, "r", encoding="utf-8") as f:
            exec(compile(f.read(), KEY_FILE, "exec"), ns)
        k = ns["get"]()
        return bytes(k) if len(k) == 32 else None
    except Exception:
        return None


def write_key(key: bytes) -> None:
    masked = [b ^ _MASK for b in key]
    body = "\n".join(
        "    " + ", ".join(f"0x{b:02X}" for b in masked[i:i + 8]) + ","
        for i in range(0, len(masked), 8)
    )
    text = (
        '"""由 packaging/protect_assets.py 自动生成（构建期随机密钥，勿提交/勿分发源码）。"""\n'
        "# 资产解密密钥（32 B，按 0x%02X 掩码存，避免明文 grep）\n"
        "_MASK = 0x%02X\n"
        "_D = (\n%s\n)\n\n\n"
        "def get() -> bytes:\n"
        "    return bytes(b ^ _MASK for b in _D)\n" % (_MASK, _MASK, body)
    )
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    with open(KEY_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# ---------------------------------------------------------------------------
# 加解密
# ---------------------------------------------------------------------------
def encrypt_file(key: bytes, path: str) -> int:
    with open(path, "rb") as f:
        data = f.read()
    aad = os.path.basename(path).encode("utf-8")
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, data, aad)
    out = path + ".enc"
    with open(out, "wb") as f:
        f.write(MAGIC + nonce + ct)
    return len(ct) + 17


def decrypt_blob(key: bytes, blob: bytes, aad_name: str) -> bytes:
    if blob[:5] != MAGIC:
        raise ValueError("不是 TTComet 加密资产（magic 不匹配）")
    nonce, ct = blob[5:17], blob[17:]
    return AESGCM(key).decrypt(nonce, ct, aad_name.encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="加密 WebUI 的模型与脚本资产")
    ap.add_argument("--new-key", action="store_true", help="重新生成密钥（旧 .enc 全部重写）")
    ap.add_argument("--verify", action="store_true", help="只校验：解密现有 .enc 并比对大小")
    args = ap.parse_args()

    key = None if args.new_key else load_key()
    if key is None:
        key = secrets.token_bytes(32)
        if args.verify:
            print("! 没有可用密钥，无法校验", file=sys.stderr)
            return 1
        write_key(key)
        print(f"[key] 已生成新密钥 → {os.path.relpath(KEY_FILE, ROOT)}")
    else:
        print(f"[key] 复用已有密钥 → {os.path.relpath(KEY_FILE, ROOT)}")

    targets = [(p, "model") for p in MODELS] + [(p, "script") for p in SCRIPTS]
    ok = fail = 0
    for path, kind in targets:
        if not os.path.exists(path):
            print(f"  [跳过] 缺文件 {os.path.relpath(path, ROOT)}")
            continue
        if args.verify:
            enc = path + ".enc"
            if not os.path.exists(enc):
                print(f"  [缺失] {os.path.relpath(enc, ROOT)}")
                fail += 1
                continue
            try:
                with open(enc, "rb") as f:
                    plain = decrypt_blob(key, f.read(), os.path.basename(path))
                same = len(plain) == os.path.getsize(path)
                print(f"  [{'OK' if same else '大小不符'}] {os.path.relpath(path, ROOT)} "
                      f"{len(plain) / 1e6:.2f} MB")
                ok += 1 if same else 0
                fail += 0 if same else 1
            except Exception as e:
                print(f"  [解密失败] {os.path.relpath(enc, ROOT)}: {type(e).__name__}: {e}")
                fail += 1
            continue
        n = encrypt_file(key, path)
        print(f"  [{kind}] {os.path.relpath(path, ROOT)} → "
              f"{os.path.basename(path)}.enc ({n / 1e6:.2f} MB)")
        ok += 1

    print(f"[done] {ok} 个成功 / {fail} 个失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
