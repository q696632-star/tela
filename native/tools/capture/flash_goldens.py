#!/usr/bin/env python3
"""Generate BF16 FlashAttention-2 golden cases, FP64 oracles, reference SDPA errors, and SDPA timings."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

TE_CHECKPOINT = Path.home() / "ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
R3CAP_TEXT = Path.home() / "tela-data/r3cap/crush-092mp/text.safetensors"


def gpu_telemetry():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,clocks.sm,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu": parts[0],
        "sm_clock_mhz": float(parts[1]),
        "power_w": float(parts[2]),
        "power_limit_w": float(parts[3]),
        "temp_c": float(parts[4]),
    }


def hadamard_256(device):
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float64,
        device=device,
    ) / 2.0
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h


def load_dequant_te_proj(sf, key, h256, device):
    w = sf.get_tensor(key + ".weight").to(device=device, dtype=torch.float64)
    s = sf.get_tensor(key + ".weight_scale").to(device=device, dtype=torch.float64)
    w = w * s
    n, k = w.shape
    return (w.view(n, k // 256, 256) @ h256).view(n, k).float()


def rms_norm_fp64(x, weight, eps):
    y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight
    return y


def rope_split_half_fp64(x, cos, sin, pairs):
    if pairs <= 0 or cos is None:
        return x
    c = cos[:, None, :]
    s = sin[:, None, :]
    x1 = x[..., :pairs]
    x2 = x[..., pairs : 2 * pairs]
    rest = x[..., 2 * pairs :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, rest), dim=-1)


def prepare_bf16_ref(q, k, norm_mode, q_norm, k_norm, eps, rope):
    """Reference prepare: FP32 RMSNorm + split-half RoPE, cast to BF16 (matching ComfyUI)."""
    qf = q.float()
    kf = k.float()
    if norm_mode == "rms":
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    elif norm_mode == "rms_weight":
        # ComfyUI llama.py: q_norm/k_norm return BF16 before apply_rope
        qf = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * q_norm.float()).to(torch.bfloat16).float()
        kf = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps) * k_norm.float()).to(torch.bfloat16).float()
    if rope is not None:
        pairs = rope.shape[1]
        c = rope[:, None, :, 0].float()
        s = rope[:, None, :, 1].float()
        qf = torch.cat((qf[..., :pairs] * c - qf[..., pairs : 2 * pairs] * s,
                        qf[..., pairs : 2 * pairs] * c + qf[..., :pairs] * s,
                        qf[..., 2 * pairs :]), dim=-1)
        kf = torch.cat((kf[..., :pairs] * c - kf[..., pairs : 2 * pairs] * s,
                        kf[..., pairs : 2 * pairs] * c + kf[..., :pairs] * s,
                        kf[..., 2 * pairs :]), dim=-1)
    return qf.to(torch.bfloat16), kf.to(torch.bfloat16)


def make_mrope_table(pos_ids, head_dim=128, theta=5e6, device="cuda"):
    """Qwen3-VL interleaved MRoPE (T/H/W = 24/20/20, theta=5e6) -> [rows, 64, 2] float32 (cos, sin)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq[None, None, :]
    inter = freqs[0].clone()
    inter[:, 1:60:3] = freqs[1, :, 1:60:3]
    inter[:, 2:60:3] = freqs[2, :, 2:60:3]
    return torch.stack((inter.cos(), inter.sin()), dim=-1).contiguous()


def make_vision_rope_table(seg_lens, head_dim=72, theta=10000.0, device="cuda"):
    """2D vision RoPE (theta=10000, 36 pairs = 18 H + 18 W) -> [rows, 36, 2] float32 (cos, sin)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float32, device=device) / (head_dim // 2)))
    chunks = []
    for n in seg_lens:
        w = max(1, int(math.isqrt(n)))
        idx = torch.arange(n, dtype=torch.float32, device=device)
        ph = torch.div(idx, w, rounding_mode="floor")
        pw = idx - ph * w
        ang = torch.cat((ph[:, None] * inv_freq[None, :], pw[:, None] * inv_freq[None, :]), dim=-1)
        chunks.append(torch.stack((ang.cos(), ang.sin()), dim=-1))
    return torch.cat(chunks, dim=0).contiguous()


def make_vae_rope_table(seg_lens, pairs=24, theta=10000.0, device="cuda"):
    """Partial split-half RoPE (24 pairs on dims [0, 48)) -> [rows, 24, 2] float32 (cos, sin)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, pairs * 2, 2, dtype=torch.float32, device=device) / (pairs * 2)))
    chunks = []
    for n in seg_lens:
        pos = torch.arange(n, dtype=torch.float32, device=device)
        ang = pos[:, None] * inv_freq[None, :]
        chunks.append(torch.stack((ang.cos(), ang.sin()), dim=-1))
    return torch.cat(chunks, dim=0).contiguous()


def fp64_attention_segment(q, k, v, causal=False):
    """Textbook FP64 attention for one segment: q [Lq, Hq, D], k/v [Lk, Hkv, D] (float64) -> [Lq, Hq, D] float64."""
    lq, hq, d = q.shape
    lk, hkv, _ = k.shape
    group = hq // hkv
    scale = 1.0 / math.sqrt(d)
    out = torch.empty((lq, hq, d), dtype=torch.float64, device=q.device)
    if causal:
        prefix = lk - lq
        q_idx = torch.arange(lq, device=q.device)[:, None] + prefix
        k_idx = torch.arange(lk, device=q.device)[None, :]
        mask = k_idx > q_idx
    for h in range(hq):
        kvh = h // group
        qh = q[:, h, :]
        kh = k[:, kvh, :]
        vh = v[:, kvh, :]
        scores = (qh @ kh.T) * scale
        if causal:
            scores.masked_fill_(mask, float("-inf"))
        peak = scores.max(dim=-1, keepdim=True).values
        w = torch.exp(scores - peak)
        w = w / w.sum(dim=-1, keepdim=True)
        out[:, h, :] = w @ vh
    return out


def sdpa_bf16_segment(q, k, v, causal=False):
    """Torch BF16 SDPA as ComfyUI calls it: q [Lq, Hq, D], k/v [Lk, Hkv, D] bf16 -> [Lq, Hq, D] bf16."""
    lq, hq, _ = q.shape
    lk, hkv, _ = k.shape
    qt = q.transpose(0, 1).unsqueeze(0).contiguous()
    kt = k.transpose(0, 1).unsqueeze(0).contiguous()
    vt = v.transpose(0, 1).unsqueeze(0).contiguous()
    attn_mask = None
    if causal:
        prefix = lk - lq
        q_idx = torch.arange(lq, device=q.device)[:, None] + prefix
        k_idx = torch.arange(lk, device=q.device)[None, :]
        attn_mask = torch.zeros((1, 1, lq, lk), dtype=torch.bfloat16, device=q.device)
        attn_mask.masked_fill_(k_idx > q_idx, torch.finfo(torch.bfloat16).min / 4)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, enable_gqa=(hq != hkv))
    return out[0].transpose(0, 1).contiguous()


def per_head_rel_l2(test_bf16, oracle_f64):
    diff = test_bf16.double() - oracle_f64
    num = diff.pow(2).sum(dim=(0, 2)).sqrt()
    den = oracle_f64.pow(2).sum(dim=(0, 2)).sqrt().clamp_min(1e-30)
    vals = (num / den).cpu().tolist()
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"median": med, "max": max(vals), "per_head": vals}


def eval_case(name, q, k, v, norm_mode, q_norm, k_norm, eps, rope, segs, causal, prefix=None):
    """Compute exact FP64 oracle and BF16 SDPA reference error (plus permutation spread)."""
    q64 = q.double()
    k64 = k.double()
    v64 = v.double()
    qn64 = q_norm.double() if q_norm is not None else None
    kn64 = k_norm.double() if k_norm is not None else None
    if norm_mode == "rms":
        q64 = rms_norm_fp64(q64, None, eps)
        k64 = rms_norm_fp64(k64, None, eps)
    elif norm_mode == "rms_weight":
        q64 = rms_norm_fp64(q64, qn64, eps)
        k64 = rms_norm_fp64(k64, kn64, eps)
    if rope is not None:
        pairs = rope.shape[1]
        c64 = rope[:, :, 0].double()
        s64 = rope[:, :, 1].double()
        q64 = rope_split_half_fp64(q64, c64, s64, pairs)
        k64 = rope_split_half_fp64(k64, c64, s64, pairs)

    qb, kb = prepare_bf16_ref(q, k, norm_mode, q_norm, k_norm, eps, rope)
    vb = v

    if prefix is not None:
        pq, pk, pv, prope = prefix
        pq64 = rms_norm_fp64(pq.double(), qn64, eps) if norm_mode == "rms_weight" else pq.double()
        pk64 = rms_norm_fp64(pk.double(), kn64, eps) if norm_mode == "rms_weight" else pk.double()
        pv64 = pv.double()
        if prope is not None:
            pairs = prope.shape[1]
            pq64 = rope_split_half_fp64(pq64, prope[:, :, 0].double(), prope[:, :, 1].double(), pairs)
            pk64 = rope_split_half_fp64(pk64, prope[:, :, 0].double(), prope[:, :, 1].double(), pairs)
        _, pkb = prepare_bf16_ref(pq, pk, norm_mode, q_norm, k_norm, eps, prope)
        pvb = pv
    else:
        pk64 = pv64 = pkb = pvb = None

    oracle = torch.empty_like(q64)
    ref_out = torch.empty_like(qb)
    ref_out_perm = torch.empty_like(qb)
    hq = q.shape[1]
    hkv = k.shape[1]
    group = hq // hkv

    kv_perm = torch.arange(hkv - 1, -1, -1, device=q.device)
    q_perm = (kv_perm[:, None] * group + torch.arange(group, device=q.device)[None, :]).reshape(-1)
    q_inv = torch.argsort(q_perm)

    for b, e in zip(segs[:-1], segs[1:]):
        if prefix is not None:
            k64_s = torch.cat((pk64, k64[b:e]), dim=0)
            v64_s = torch.cat((pv64, v64[b:e]), dim=0)
            kb_s = torch.cat((pkb, kb[b:e]), dim=0)
            vb_s = torch.cat((pvb, vb[b:e]), dim=0)
        else:
            k64_s, v64_s, kb_s, vb_s = k64[b:e], v64[b:e], kb[b:e], vb[b:e]
        oracle[b:e] = fp64_attention_segment(q64[b:e], k64_s, v64_s, causal=causal)
        ref_out[b:e] = sdpa_bf16_segment(qb[b:e], kb_s, vb_s, causal=causal)
        p_out = sdpa_bf16_segment(qb[b:e, q_perm], kb_s[:, kv_perm], vb_s[:, kv_perm], causal=causal)
        ref_out_perm[b:e] = p_out[:, q_inv]

    err = per_head_rel_l2(ref_out, oracle)
    err_perm = per_head_rel_l2(ref_out_perm, oracle)
    spread = {
        "median_diff": abs(err["median"] - err_perm["median"]),
        "max_diff": abs(err["max"] - err_perm["max"]),
        "rel_max_diff": abs(err["max"] - err_perm["max"]) / max(err["max"], 1e-12),
    }
    print(f"[{name}] SDPA vs FP64: med={err['median']:.6e} max={err['max']:.6e} (perm max diff={spread['max_diff']:.2e})")
    return oracle, err, spread


def pack_qkv_split(q, k, v):
    rows = q.shape[0]
    return torch.cat((q.reshape(rows, -1), k.reshape(rows, -1), v.reshape(rows, -1)), dim=-1).contiguous()


def pack_qkv_interleaved(q, k, v):
    rows = q.shape[0]
    return torch.cat((q, k, v), dim=-1).reshape(rows, -1).contiguous()


def time_sdpa_ms(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "tela-data/R3-TE/flash")
    ap.add_argument("--errors-json", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.errors_json.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    torch.manual_seed(20261127)
    results = {"telemetry": gpu_telemetry(), "cases": {}, "sdpa_timing": {}}

    def save_case(name, tensors, meta, err, spread):
        save_file({k: v.cpu().contiguous() for k, v in tensors.items()}, str(args.out_dir / f"{name}.safetensors"))
        results["cases"][name] = {**meta, "sdpa_error": err, "spread": spread}

    # 1 & 2. LM random 2880 and 2462
    for rows, tag in ((2880, "lm_rand_2880"), (2462, "lm_rand_2462")):
        g = torch.Generator(device=device).manual_seed(100 + rows)
        q = torch.randn((rows, 64, 128), generator=g, device=device, dtype=torch.float32).to(torch.bfloat16)
        k = torch.randn((rows, 8, 128), generator=g, device=device, dtype=torch.float32).to(torch.bfloat16)
        v = torch.randn((rows, 8, 128), generator=g, device=device, dtype=torch.float32).to(torch.bfloat16)
        qn = (1.0 + 0.2 * torch.randn((128,), generator=g, device=device)).to(torch.bfloat16)
        kn = (1.0 + 0.2 * torch.randn((128,), generator=g, device=device)).to(torch.bfloat16)
        pos = torch.arange(rows, device=device)[None, :].expand(3, rows)
        rope = make_mrope_table(pos, 128, 5e6, device)
        segs = [0, rows]
        oracle, err, spread = eval_case(tag, q, k, v, "rms_weight", qn, kn, 1e-6, rope, segs, causal=True)
        save_case(
            tag,
            {
                "qkv": pack_qkv_split(q, k, v),
                "q_norm": qn,
                "k_norm": kn,
                "rope": rope,
                "segments": torch.tensor(segs, dtype=torch.int32),
                "oracle": oracle.float(),
            },
            {"rows": rows, "q_heads": 64, "kv_heads": 8, "head_dim": 128, "mask": "causal", "norm": "rms_weight", "eps": 1e-6, "rope_pairs": 64},
            err,
            spread,
        )

    # 3 & 4. LM real layer 0 and layer 49 from R3-CAP crush-092mp
    if R3CAP_TEXT.exists() and TE_CHECKPOINT.exists():
        h256 = hadamard_256(device)
        with safe_open(str(R3CAP_TEXT), framework="pt") as cap, safe_open(str(TE_CHECKPOINT), framework="pt") as ckpt:
            pos = cap.get_tensor("lm.position_ids").to(device)
            rope = make_mrope_table(pos, 128, 5e6, device)
            for layer in (0, 49):
                tag = f"lm_layer{layer}_2880"
                x = cap.get_tensor(f"lm.layer{layer}.in").to(device=device, dtype=torch.float32)
                ln_w = ckpt.get_tensor(f"model.layers.{layer}.input_layernorm.weight").to(device=device, dtype=torch.float32)
                xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * ln_w
                wq = load_dequant_te_proj(ckpt, f"model.layers.{layer}.self_attn.q_proj", h256, device)
                wk = load_dequant_te_proj(ckpt, f"model.layers.{layer}.self_attn.k_proj", h256, device)
                wv = load_dequant_te_proj(ckpt, f"model.layers.{layer}.self_attn.v_proj", h256, device)
                q = (xn @ wq.T).view(2880, 64, 128).to(torch.bfloat16)
                k = (xn @ wk.T).view(2880, 8, 128).to(torch.bfloat16)
                v = (xn @ wv.T).view(2880, 8, 128).to(torch.bfloat16)
                qn = ckpt.get_tensor(f"model.layers.{layer}.self_attn.q_norm.weight").to(device=device, dtype=torch.bfloat16)
                kn = ckpt.get_tensor(f"model.layers.{layer}.self_attn.k_norm.weight").to(device=device, dtype=torch.bfloat16)
                segs = [0, 2880]
                oracle, err, spread = eval_case(tag, q, k, v, "rms_weight", qn, kn, 1e-6, rope, segs, causal=True)
                save_case(
                    tag,
                    {
                        "qkv": pack_qkv_split(q, k, v),
                        "q_norm": qn,
                        "k_norm": kn,
                        "rope": rope,
                        "segments": torch.tensor(segs, dtype=torch.int32),
                        "oracle": oracle.float(),
                    },
                    {"rows": 2880, "q_heads": 64, "kv_heads": 8, "head_dim": 128, "mask": "causal", "norm": "rms_weight", "eps": 1e-6, "rope_pairs": 64},
                    err,
                    spread,
                )
                del wq, wk, wv, x, xn
        del h256
        torch.cuda.empty_cache()

    # 5. LM prefix 926 + 4 clips x 1954
    g = torch.Generator(device=device).manual_seed(9261954)
    p_rows, c_rows, n_clips = 926, 1954, 4
    s_rows = c_rows * n_clips
    pq = torch.randn((p_rows, 64, 128), generator=g, device=device).to(torch.bfloat16)
    pk = torch.randn((p_rows, 8, 128), generator=g, device=device).to(torch.bfloat16)
    pv = torch.randn((p_rows, 8, 128), generator=g, device=device).to(torch.bfloat16)
    sq = torch.randn((s_rows, 64, 128), generator=g, device=device).to(torch.bfloat16)
    sk = torch.randn((s_rows, 8, 128), generator=g, device=device).to(torch.bfloat16)
    sv = torch.randn((s_rows, 8, 128), generator=g, device=device).to(torch.bfloat16)
    qn = (1.0 + 0.2 * torch.randn((128,), generator=g, device=device)).to(torch.bfloat16)
    kn = (1.0 + 0.2 * torch.randn((128,), generator=g, device=device)).to(torch.bfloat16)
    p_pos = torch.arange(p_rows, device=device)[None, :].expand(3, p_rows)
    p_rope = make_mrope_table(p_pos, 128, 5e6, device)
    c_pos = (torch.arange(c_rows, device=device) + p_rows)[None, :].expand(3, c_rows)
    c_rope_one = make_mrope_table(c_pos, 128, 5e6, device)
    s_rope = c_rope_one.repeat(n_clips, 1, 1).contiguous()
    segs = [0, 1954, 3908, 5862, 7816]
    oracle, err, spread = eval_case(
        "lm_prefix_4clips", sq, sk, sv, "rms_weight", qn, kn, 1e-6, s_rope, segs, causal=True, prefix=(pq, pk, pv, p_rope)
    )
    save_case(
        "lm_prefix_4clips",
        {
            "prefix_qkv": pack_qkv_split(pq, pk, pv),
            "prefix_rope": p_rope,
            "qkv": pack_qkv_split(sq, sk, sv),
            "rope": s_rope,
            "q_norm": qn,
            "k_norm": kn,
            "segments": torch.tensor(segs, dtype=torch.int32),
            "oracle": oracle.float(),
        },
        {"prefix_rows": p_rows, "rows": s_rows, "segments": [1954] * 4, "q_heads": 64, "kv_heads": 8, "head_dim": 128, "mask": "causal", "norm": "rms_weight", "eps": 1e-6, "rope_pairs": 64},
        err,
        spread,
    )

    # 6. Vision segments [3672, 960, 960, 960, 960] and random + 1-row segment, head_dim=72, 16 heads
    for tag, seg_lens, seed in (
        ("vision_segments", [3672, 960, 960, 960, 960], 7201),
        ("vision_1row", [1, 17, 64, 1, 130, 73], 7202),
    ):
        rows = sum(seg_lens)
        segs = [0]
        for n in seg_lens:
            segs.append(segs[-1] + n)
        g = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn((rows, 16, 72), generator=g, device=device).to(torch.bfloat16)
        k = torch.randn((rows, 16, 72), generator=g, device=device).to(torch.bfloat16)
        v = torch.randn((rows, 16, 72), generator=g, device=device).to(torch.bfloat16)
        rope = make_vision_rope_table(seg_lens, 72, 10000.0, device)
        oracle, err, spread = eval_case(tag, q, k, v, "none", None, None, 0.0, rope, segs, causal=False)
        save_case(
            tag,
            {
                "qkv": pack_qkv_split(q, k, v),
                "rope": rope,
                "segments": torch.tensor(segs, dtype=torch.int32),
                "oracle": oracle.float(),
            },
            {"rows": rows, "segments": seg_lens, "q_heads": 16, "kv_heads": 16, "head_dim": 72, "mask": "full", "norm": "none", "eps": 0.0, "rope_pairs": 36},
            err,
            spread,
        )

    # 7. VAE decoder segments [1797, 1797], head_dim=64, 32 heads, per-head [q|k|v], Norm::rms eps=1e-5, 24 RoPE pairs
    seg_lens = [1797, 1797]
    rows = sum(seg_lens)
    segs = [0, 1797, 3594]
    g = torch.Generator(device=device).manual_seed(6401)
    q = torch.randn((rows, 32, 64), generator=g, device=device).to(torch.bfloat16)
    k = torch.randn((rows, 32, 64), generator=g, device=device).to(torch.bfloat16)
    v = torch.randn((rows, 32, 64), generator=g, device=device).to(torch.bfloat16)
    rope = make_vae_rope_table(seg_lens, 24, 10000.0, device)
    oracle, err, spread = eval_case("vae_decoder", q, k, v, "rms", None, None, 1e-5, rope, segs, causal=False)
    save_case(
        "vae_decoder",
        {
            "qkv": pack_qkv_interleaved(q, k, v),
            "rope": rope,
            "segments": torch.tensor(segs, dtype=torch.int32),
            "oracle": oracle.float(),
        },
        {"rows": rows, "segments": seg_lens, "q_heads": 32, "kv_heads": 32, "head_dim": 64, "row_stride": 6144, "head_stride": 192, "mask": "full", "norm": "rms", "eps": 1e-5, "rope_pairs": 24},
        err,
        spread,
    )

    # ---- Reference torch SDPA timings (median of 5 after warm-up)
    torch.cuda.empty_cache()

    q = torch.randn((1, 64, 2880, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, 8, 2880, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, 8, 2880, 128), device=device, dtype=torch.bfloat16)
    idx = torch.arange(2880, device=device)
    cmask = torch.zeros((1, 1, 2880, 2880), device=device, dtype=torch.bfloat16)
    cmask.masked_fill_(idx[None, :] > idx[:, None], torch.finfo(torch.bfloat16).min / 4)
    ms_lm = time_sdpa_ms(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=cmask, enable_gqa=True))
    ms_lm_iscausal = time_sdpa_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
    flops_lm = 2.0 * (2880 ** 2) * 128 * 64
    results["sdpa_timing"]["lm_2880_mask"] = {"ms": ms_lm, "tflops": flops_lm / (ms_lm * 1e9)}
    results["sdpa_timing"]["lm_2880_is_causal"] = {"ms": ms_lm_iscausal, "tflops": flops_lm / (ms_lm_iscausal * 1e9)}

    ms_4clips = time_sdpa_ms(lambda: [F.scaled_dot_product_attention(q, k, v, attn_mask=cmask, enable_gqa=True) for _ in range(4)])
    results["sdpa_timing"]["lm_prefix_4clips_ref"] = {"ms": ms_4clips, "tflops": (4.0 * flops_lm) / (ms_4clips * 1e9)}
    del q, k, v, cmask

    vis_segs = [3672, 960, 960, 960, 960]
    vis_qkv = [(torch.randn((1, 16, n, 72), device=device, dtype=torch.bfloat16),
                torch.randn((1, 16, n, 72), device=device, dtype=torch.bfloat16),
                torch.randn((1, 16, n, 72), device=device, dtype=torch.bfloat16)) for n in vis_segs]
    ms_vis = time_sdpa_ms(lambda: [F.scaled_dot_product_attention(qi, ki, vi) for qi, ki, vi in vis_qkv])
    flops_vis = sum(4.0 * (n ** 2) * 72 * 16 for n in vis_segs)
    results["sdpa_timing"]["vision_segments"] = {"ms": ms_vis, "tflops": flops_vis / (ms_vis * 1e9)}
    del vis_qkv

    vq = torch.randn((24, 32, 1797, 64), device=device, dtype=torch.bfloat16)
    vk = torch.randn((24, 32, 1797, 64), device=device, dtype=torch.bfloat16)
    vv = torch.randn((24, 32, 1797, 64), device=device, dtype=torch.bfloat16)
    ms_vae = time_sdpa_ms(lambda: F.scaled_dot_product_attention(vq, vk, vv))
    flops_vae = 24.0 * 4.0 * (1797 ** 2) * 64 * 32
    results["sdpa_timing"]["vae_24x1797"] = {"ms": ms_vae, "tflops": flops_vae / (ms_vae * 1e9)}
    results["telemetry_after"] = gpu_telemetry()

    args.errors_json.write_text(json.dumps(results, indent=2) + "\n")
    print("SDPA timing summary:", json.dumps(results["sdpa_timing"], indent=2))
    print("Telemetry:", results["telemetry_after"])


if __name__ == "__main__":
    main()
