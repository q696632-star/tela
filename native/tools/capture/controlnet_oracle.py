"""FP32 Fun ControlNet-Union oracle: the control chain through the first injection, for test_model_controlnet.

  <python with torch + safetensors> controlnet_oracle.py --checkpoint DIT.safetensors --controlnet CN.safetensors
      --out FILE [--seed 0] [--strength 1.5] [--device cuda]

Builds one deterministic ref2va-shaped case (text, one reference image, audio and video rows in packed order), with the
time curve sampled from the checkpoint's adaln_t_table and the RoPE table from its rope.inv_freq, and writes the inputs
together with the FP32 results the engine must reproduce:

  c_in       = before_proj(c0) + h_in, where c0 is h_in with the video rows replaced by control_proj_in(patchified control
               latent, zero-padded to the checkpoint's channel count) and the reference rows by control_proj_in(0)
  c_out0     = control block 0 (c_in)
  h_block0   = DiT block 0 (h_in)
  h_inject0  = h_block0 + strength * after_proj(c_out0), audio rows left untouched

The control math follows the Apache-2.0 VideoX-Fun MiniMax-H3 control transformer (aigc-apps/VideoX-Fun,
videox_fun/models/minimax_h3_transformer3d_control.py: c = before_proj(c) + x, skip = after_proj(block(c)), audio rows of
the skip zeroed, hidden += skip * scale); the block, RoPE and AdaLN math is step_oracle.py's. INT8 ConvRot weights are
dequantized exactly and un-rotated, every op after that is FP32 with exact attention. Inputs that the engine holds in BF16
(h_in, the RoPE table, the patchified control rows) are rounded to BF16 before the oracle uses them.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from step_oracle import HEAD_DIM, HEADS, HIDDEN, ROT, exact_sdpa, hadamard, rms, rope_split_half, rope_table

TEXT, KIND_TEXT, KIND_REF_IMG, KIND_AUDIO, KIND_VIDEO = 16, 0, 3, 5, 6
REF_GRID, AUDIO_T, VIDEO_GRID = (1, 4, 4), 12, (3, 6, 4)
CURVE_POINTS, CURVE_WIDTH = 1025, 8


class Linears:
    def __init__(self, path, prefix, device):
        self.f = safe_open(str(path), "pt", device="cpu")
        self.prefix, self.device, self.H = prefix, device, hadamard(device)

    def get(self, name):
        return self.f.get_tensor(self.prefix + name).to(self.device)

    def linear(self, key):
        raw = self.get(key + ".weight")
        if raw.dtype != torch.int8:
            return raw.float()
        w = raw.double() * self.get(key + ".weight_scale").double()
        n, k = w.shape
        return (w.view(n, k // 256, 256) @ self.H).view(n, k).float()


def segments():
    rows, out = 0, []
    for kind, grid in ((KIND_TEXT, None), (KIND_REF_IMG, REF_GRID), (KIND_AUDIO, None), (KIND_VIDEO, VIDEO_GRID)):
        n = TEXT if kind == KIND_TEXT else 2 * AUDIO_T if kind == KIND_AUDIO else grid[0] * grid[1] * grid[2]
        t, h, w = grid if grid else (0, 0, 0)
        out.append([rows, rows + n, kind, t, h, w])
        rows += n
    return out


def positions(segs):
    pos = []
    for begin, end, kind, t, h, w in segs:
        if kind in (KIND_REF_IMG, KIND_VIDEO):
            offset = 64 if kind == KIND_REF_IMG else 0
            pos += [[offset + f, y, x] for f in range(t) for y in range(h) for x in range(w)]
        else:
            pos += [[i, i, i] for i in range(end - begin)]
    return torch.tensor(pos, dtype=torch.float64)


def sample_curve(table, ts):
    out = []
    for t in ts:
        position = min(max(t, 0.0), 1.0) * (CURVE_POINTS - 1)
        low = min(int(position // 1), CURVE_POINTS - 2)
        weight = position - low
        out.append(table[low] + weight * (table[low + 1] - table[low]))
    return torch.stack(out)


def block(w, prefix, x, t_emb, row_mod, rope):
    w_ad = w.get(prefix + "adaln_proj.linear.weight").float()
    b_ad = w.get(prefix + "adaln_proj.linear.bias").to(torch.bfloat16).float()
    tables = (t_emb @ w_ad.T + b_ad).view(t_emb.shape[0] * 3, 6 * HIDDEN)[row_mod]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = tables.chunk(6, dim=-1)
    h1 = rms(x, w.get(prefix + "norm1.weight").float()) * (1.0 + scale_msa) + shift_msa
    q, k, v = (h1 @ w.linear(prefix + "attn.qkv_proj").T).view(x.shape[0], 3, HEADS, HEAD_DIM).unbind(1)
    q = rope_split_half(rms(q, w.get(prefix + "attn.q_norm.weight").float()), rope)
    k = rope_split_half(rms(k, w.get(prefix + "attn.k_norm.weight").float()), rope)
    x = x + gate_msa * (exact_sdpa(q, k, v) @ w.linear(prefix + "attn.out_proj").T)
    h2 = rms(x, w.get(prefix + "norm2.weight").float()) * (1.0 + scale_mlp) + shift_mlp
    gate, up = (h2 @ w.linear(prefix + "mlp.fc1").T).chunk(2, dim=-1)
    return x + gate_mlp * ((F.silu(gate) * up) @ w.linear(prefix + "mlp.fc2").T)


def bf16(x):
    return x.to(torch.bfloat16).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--controlnet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.5)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev, gen = a.device, torch.Generator().manual_seed(a.seed)
    with safe_open(a.checkpoint, "pt", device="cpu") as f:
        dit_prefix = "" if "adaln_t_table" in f.keys() else "model.diffusion_model."
    dit = Linears(a.checkpoint, dit_prefix, dev)
    net = Linears(a.controlnet, "control_", dev)

    segs = segments()
    rows = segs[-1][1]
    pos = positions(segs)
    rope = bf16(rope_table(pos.to(dev), dit.get("rope.inv_freq").float()))
    t_values = [0.7, 0.0]
    t_emb = sample_curve(dit.get("adaln_t_table").float(), t_values)
    mod_of = {KIND_TEXT: 2, KIND_REF_IMG: 3, KIND_AUDIO: 1, KIND_VIDEO: 0}
    mod_segments = [[begin, end, mod_of[kind]] for begin, end, kind, *_ in segs]
    row_mod = torch.empty(rows, dtype=torch.long, device=dev)
    for begin, end, mod in mod_segments:
        row_mod[begin:end] = mod

    h_in = bf16(torch.randn(rows, HIDDEN, generator=gen)).to(dev)
    vt, vh, vw = VIDEO_GRID
    latent = torch.randn(24, vt, 2 * vh, 2 * vw, generator=gen)
    control_rows = bf16(latent.view(24, vt, vh, 2, vw, 2).permute(1, 2, 4, 0, 3, 5).reshape(-1, 96)).to(dev)

    proj_w, proj_b = net.get("proj_in.weight").float(), net.get("proj_in.bias").float()
    padded = torch.zeros(control_rows.shape[0], proj_w.shape[1], device=dev)
    padded[:, :96] = control_rows
    c0 = h_in.clone()
    keep = torch.ones(rows, 1, device=dev)
    for begin, end, kind, *_ in segs:
        if kind == KIND_VIDEO:
            c0[begin:end] = padded @ proj_w.T + proj_b
        elif kind == KIND_REF_IMG:
            c0[begin:end] = proj_b
        elif kind == KIND_AUDIO:
            keep[begin:end] = 0.0
    c_in = c0 @ net.linear("blocks.0.before_proj").T + net.get("blocks.0.before_proj.bias").float() + h_in
    c_out0 = block(net, "blocks.0.", c_in, t_emb, row_mod, rope)
    h_block0 = block(dit, "blocks.0.", h_in, t_emb, row_mod, rope)
    skip = c_out0 @ net.linear("blocks.0.after_proj").T + net.get("blocks.0.after_proj.bias").float()
    h_inject0 = h_block0 + a.strength * skip * keep

    meta = {"controlnet": Path(a.controlnet).name, "checkpoint": Path(a.checkpoint).name, "seed": str(a.seed),
            "t_values": json.dumps(t_values)}
    save_file({
        "segments": torch.tensor(segs, dtype=torch.int32),
        "positions": pos.contiguous(),
        "tags": torch.ones(TEXT, dtype=torch.uint8),
        "mod_segments": torch.tensor(mod_segments, dtype=torch.int32),
        "t_values": torch.tensor(t_values, dtype=torch.float32),
        "t_emb": t_emb.cpu().contiguous(),
        "rope": rope.reshape(rows, ROT * 2).to(torch.bfloat16).cpu().contiguous(),
        "h_in": h_in.to(torch.bfloat16).cpu().contiguous(),
        "control_latent": latent.contiguous(),
        "strength": torch.tensor(a.strength, dtype=torch.float32),
        "c_in": c_in.cpu().contiguous(),
        "c_out0": c_out0.cpu().contiguous(),
        "h_block0": h_block0.cpu().contiguous(),
        "h_inject0": h_inject0.cpu().contiguous(),
    }, a.out, metadata=meta)
    print(f"wrote {a.out}: rows={rows} skip/hidden rms={float((a.strength * skip * keep).pow(2).mean().sqrt() / h_block0.pow(2).mean().sqrt()):.3f}")


if __name__ == "__main__":
    main()
