"""FP32 block oracle: one DiT block run in FP32 from a dumped input, the L1 bar's "true block".

  <ComfyUI python> block_oracle.py --dump DIR --step S --block B --out FILE [--device cuda]

DIR is a reference dump (S1-01's h5 Sage render or h6 SDPA render): step<S>/block<B>.safetensors gives x_in, step<S>/step.safetensors
the curve rows (t_emb), the RoPE table and the modulation segments. Weights: the block's four linears as the render used them
(package 01's merged pika_1+slider_1.5 INT8 rows, dequantized exactly), norms and AdaLN from the checkpoint (the FP16 bias rounded to
BF16 as the reference holds it). Every op after that is FP32 and unquantized, with exact attention. Writes x_out FP32 [rows, 5376] in
ComfyUI's row order.
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DATA = Path(os.environ.get("H3_DATA", "."))
MERGED = DATA / "p01" / "crush-05mp" / "weights.safetensors"
CHECKPOINT = Path(os.environ.get("H3_MODELS", os.path.expanduser("~/ComfyUI/models"))) / "diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
HIDDEN, HEADS, HEAD_DIM, ROT, EPS = 5376, 56, 128, 96, 1e-5


def tensor(path, name, device):
    with safe_open(str(path), "pt", device="cpu") as f:
        return f.get_tensor(name).to(device)


def hadamard(device):
    # ConvRot's rotation of one 256-wide group: the 4th Kronecker power of H4 / 2, orthogonal and symmetric.
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(device)


def linear(block, name, device):
    # The INT8 rows hold W rotated per 256-wide group of K (activations are rotated the same way at run time, so
    # the product is unchanged). The oracle multiplies unrotated activations, so it rotates the dequantized rows back:
    # W = W_stored · H per group (H is its own inverse).
    key = f"pika_1+slider_1.5/blocks.{block}.{name}"
    w = tensor(MERGED, key + ".weight", device).double() * tensor(MERGED, key + ".weight_scale", device).double()
    n, k = w.shape
    return (w.view(n, k // 256, 256) @ hadamard(device)).view(n, k).float()


def rms(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def rope_split_half(x, table):
    # x [rows, heads, 128]; the first 96 dims rotate in split halves (pairs i, i + 48) by table [rows, 48, 2, 2]
    # = [[cos, -sin], [sin, cos]], the rest pass through: comfy-kitchen's apply_rope_split_half1 in FP32.
    a, b, rest = x[..., :ROT // 2], x[..., ROT // 2:ROT], x[..., ROT:]
    t = table[:, None]
    return torch.cat((a * t[..., 0, 0] + b * t[..., 0, 1], a * t[..., 1, 0] + b * t[..., 1, 1], rest), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev, step_dir = a.device, Path(a.dump) / f"step{a.step}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stored = f"model.diffusion_model.blocks.{a.block}."

    x = tensor(step_dir / f"block{a.block}.safetensors", "x_in", dev).float()
    t_emb = tensor(step_dir / "step.safetensors", "t_emb", dev).float()
    table = tensor(step_dir / "step.safetensors", "rope_freqs", dev).float().reshape(x.shape[0], ROT // 2, 2, 2)
    with safe_open(str(step_dir / "step.safetensors"), "pt") as f:
        segments = json.loads(f.metadata()["mod_segments"])
    row_mod = torch.empty(x.shape[0], dtype=torch.long, device=dev)
    for begin, end, mod in segments:
        row_mod[begin:end] = mod

    w = tensor(CHECKPOINT, stored + "adaln_proj.linear.weight", dev).float()
    bias = tensor(CHECKPOINT, stored + "adaln_proj.linear.bias", dev).to(torch.bfloat16).float()
    tables = (t_emb @ w.T + bias).view(t_emb.shape[0] * 3, 6 * HIDDEN)[row_mod]  # [rows, 6 * hidden]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = tables.chunk(6, dim=-1)
    del tables

    h1 = rms(x, tensor(CHECKPOINT, stored + "norm1.weight", dev).float()) * (1 + scale_msa) + shift_msa
    q, k, v = (h1 @ linear(a.block, "attn.qkv_proj", dev).T).view(x.shape[0], 3, HEADS, HEAD_DIM).unbind(1)
    del h1
    q = rope_split_half(rms(q, tensor(CHECKPOINT, stored + "attn.q_norm.weight", dev).float()), table)
    k = rope_split_half(rms(k, tensor(CHECKPOINT, stored + "attn.k_norm.weight", dev).float()), table)
    attn = torch.empty(x.shape[0], HEADS, HEAD_DIM, device=dev)
    for head in range(HEADS):  # one head at a time: exact FP32 attention without a heads x rows x rows buffer
        attn[:, head] = F.scaled_dot_product_attention(q[None, :, head], k[None, :, head], v[None, :, head])[0]
    del q, k, v
    x1 = x + gate_msa * (attn.view(x.shape[0], -1) @ linear(a.block, "attn.out_proj", dev).T)
    del attn, x

    h2 = rms(x1, tensor(CHECKPOINT, stored + "norm2.weight", dev).float()) * (1 + scale_mlp) + shift_mlp
    fc1, fc2 = linear(a.block, "mlp.fc1", dev), linear(a.block, "mlp.fc2", dev)
    mlp = torch.empty_like(x1)
    for begin in range(0, x1.shape[0], 4096):
        gate, up = (h2[begin:begin + 4096] @ fc1.T).chunk(2, dim=-1)
        mlp[begin:begin + 4096] = (F.silu(gate) * up) @ fc2.T
    save_file({"x_out": (x1 + gate_mlp * mlp).cpu().contiguous()}, a.out)


if __name__ == "__main__":
    main()
