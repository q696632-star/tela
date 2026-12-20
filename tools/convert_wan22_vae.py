#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any


DTYPE_SIZES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
}


def _torch_dtype_map(torch: Any) -> dict[Any, str]:
    mapping = {
        torch.float64: "F64",
        torch.int64: "I64",
        torch.float32: "F32",
        torch.int32: "I32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int8: "I8",
        torch.uint8: "U8",
    }
    if hasattr(torch, "float8_e4m3fn"):
        mapping[torch.float8_e4m3fn] = "F8_E4M3"
    return mapping


def _tensor_bytes(tensor: Any) -> bytes:
    if sys.byteorder != "little":
        raise RuntimeError("convert_wan22_vae.py requires a little-endian host")
    t = tensor.detach().cpu().contiguous()
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return b""
    return ctypes.string_at(t.data_ptr(), nbytes)


def _load_pth_state_dict(pth_path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load .pth checkpoints (install torch)") from exc

    obj = torch.load(pth_path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError(f"{pth_path}: expected dict checkpoint, got {type(obj).__name__}")
    for wrapper_key in ("state_dict", "model", "vae"):
        if wrapper_key in obj and isinstance(obj[wrapper_key], dict):
            obj = obj[wrapper_key]
            break

    dtype_map = _torch_dtype_map(torch)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for name, val in obj.items():
        if not isinstance(name, str) or not isinstance(val, torch.Tensor):
            raise ValueError(f"{pth_path}: non-tensor entry {name!r} ({type(val).__name__})")
        st_dtype = dtype_map.get(val.dtype)
        if st_dtype is None:
            raise ValueError(f"{pth_path}: unsupported dtype {val.dtype} for tensor {name!r}")
        shape = [int(d) for d in val.shape]
        raw = _tensor_bytes(val)
        expected = DTYPE_SIZES[st_dtype]
        for d in shape:
            expected *= d
        if len(raw) != expected:
            raise ValueError(f"{pth_path}: tensor {name!r} byte length {len(raw)} != expected {expected}")
        out[name] = (st_dtype, shape, raw)
    if not out:
        raise ValueError(f"{pth_path}: checkpoint contains zero tensors")
    return out


def write_safetensors_atomic(
    dst_path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> dict[str, str]:
    ordered = sorted(tensors.items(), key=lambda kv: (-DTYPE_SIZES[kv[1][0]], kv[0]))
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)

    offset = 0
    digests: dict[str, str] = {}
    for name, (dtype, shape, raw) in ordered:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        digests[name] = hashlib.sha256(raw).hexdigest()
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            for _, (_, _, raw) in ordered:
                if raw:
                    fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
        verify_safetensors_against_map(tmp_path, tensors, digests)
        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digests


def read_safetensors_meta_and_hashes(st_path: Path) -> tuple[dict[str, tuple[str, list[int], int, str]], int]:
    file_size = st_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{st_path}: truncated safetensors file ({file_size} bytes)")
    with open(st_path, "rb") as fp:
        (hdr_len,) = struct.unpack("<Q", fp.read(8))
        if hdr_len > file_size - 8:
            raise ValueError(f"{st_path}: header length {hdr_len} exceeds file size {file_size}")
        header = json.loads(fp.read(hdr_len).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"{st_path}: malformed JSON header")
        data_base = 8 + hdr_len
        data_size = file_size - data_base

        result: dict[str, tuple[str, list[int], int, str]] = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            dtype = entry["dtype"]
            shape = [int(d) for d in entry["shape"]]
            begin, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            if begin < 0 or begin > end or end > data_size:
                raise ValueError(f"{st_path}: tensor {name!r} data_offsets [{begin}, {end}] out of range")
            nbytes = end - begin
            fp.seek(data_base + begin)
            h = hashlib.sha256()
            rem = nbytes
            while rem > 0:
                chunk = fp.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    raise ValueError(f"{st_path}: unexpected EOF reading tensor {name!r}")
                h.update(chunk)
                rem -= len(chunk)
            result[name] = (dtype, shape, nbytes, h.hexdigest())
    return result, file_size


def verify_safetensors_against_map(
    st_path: Path,
    expected: dict[str, tuple[str, list[int], bytes]],
    expected_hashes: dict[str, str] | None = None,
) -> int:
    actual, file_size = read_safetensors_meta_and_hashes(st_path)
    exp_keys = set(expected.keys())
    act_keys = set(actual.keys())
    if exp_keys != act_keys:
        missing = sorted(exp_keys - act_keys)[:5]
        extra = sorted(act_keys - exp_keys)[:5]
        raise ValueError(f"{st_path}: key mismatch (missing={missing}, extra={extra})")

    for name, (exp_dtype, exp_shape, raw) in expected.items():
        act_dtype, act_shape, act_bytes, act_sha = actual[name]
        if act_dtype != exp_dtype:
            raise ValueError(f"{st_path}: tensor {name!r} dtype {act_dtype} != {exp_dtype}")
        if act_shape != exp_shape:
            raise ValueError(f"{st_path}: tensor {name!r} shape {act_shape} != {exp_shape}")
        if act_bytes != len(raw):
            raise ValueError(f"{st_path}: tensor {name!r} bytes {act_bytes} != {len(raw)}")
        exp_sha = expected_hashes[name] if expected_hashes is not None else hashlib.sha256(raw).hexdigest()
        if act_sha != exp_sha:
            raise ValueError(f"{st_path}: tensor {name!r} sha256 {act_sha} != {exp_sha}")
    return file_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert Wan2.2_VAE.pth to Wan2.2_VAE.safetensors with per-tensor SHA-256 verification"
    )
    ap.add_argument("input", type=Path, help="Input Wan2.2_VAE.pth checkpoint")
    ap.add_argument("output", nargs="?", type=Path, help="Output .safetensors path (default: <input>.safetensors)")
    ap.add_argument("--verify", action="store_true", help="Verify existing .safetensors against input .pth")
    args = ap.parse_args(argv)

    src_path: Path = args.input
    dst_path: Path = args.output if args.output is not None else src_path.with_suffix(".safetensors")
    if not src_path.is_file():
        print(f"error: input checkpoint not found: {src_path}", file=sys.stderr)
        return 1

    tensors = _load_pth_state_dict(src_path)
    total_bytes = sum(len(raw) for _, _, raw in tensors.values())

    if args.verify:
        if not dst_path.is_file():
            print(f"error: safetensors file not found: {dst_path}", file=sys.stderr)
            return 1
        file_size = verify_safetensors_against_map(dst_path, tensors)
        print(
            f"VERIFIED OK: {dst_path} ({len(tensors)} tensors, {total_bytes:,} tensor bytes, "
            f"{file_size:,} file bytes, 100% SHA-256 match)"
        )
        return 0

    write_safetensors_atomic(
        dst_path,
        tensors,
        metadata={"format": "pt", "source": src_path.name},
    )
    file_size = dst_path.stat().st_size
    print(
        f"CONVERTED & VERIFIED OK: {src_path} -> {dst_path} ({len(tensors)} tensors, "
        f"{total_bytes:,} tensor bytes, {file_size:,} file bytes, 100% SHA-256 match)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
