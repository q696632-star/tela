"""FP32 full-step DiT oracle: one teacher-forced step (all 50 blocks + head + denoise + LCM blend) in FP32.

  <ComfyUI python> step_oracle.py --capture DIR --checkpoint FILE [--lora FILE:STRENGTH ...]
      --steps 0,1,2,3,4,5 --out FILE [--compare FILE] [--device cuda]

Reads request.safetensors and steps.safetensors from DIR. Weights are loaded one block at a time from the INT8 ConvRot
checkpoint (un-rotated by the 256-wide Hadamard in FP64), with any fold LoRAs added in FP64 (strength * alpha / rank, or
strength when .alpha is absent). Every op after that runs in exact FP32 (allow_tf32=False) with exact per-head SDPA.
Writes step<S>.denoised_video and step<S>.next_video in FP32 to --out, and prints rel L2 of the reference capture (and
optional --compare engine latents saved by h3-validate --save) against the FP32 oracle.
"""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HIDDEN, HEADS, HEAD_DIM, ROT, EPS = 5376, 56, 128, 96, 1e-5
BLOCKS, REFINER_BLOCKS = 50, 2


def hadamard(device):
    # ConvRot's 256-wide orthogonal symmetric Hadamard (4th Kronecker power of H4 / 2).
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(device)


class Weights:
    def __init__(self, checkpoint, loras, device):
        self.ckpt = safe_open(str(checkpoint), "pt", device="cpu")
        self.loras = [(safe_open(str(p), "pt", device="cpu"), float(s)) for p, s in loras]
        self.lora_keys = [set(f.keys()) for f, _ in self.loras]
        self.device = device
        self.H = hadamard(device)

    def get(self, name):
        return self.ckpt.get_tensor("model.diffusion_model." + name).to(self.device)

    def linear(self, key):
        # key is e.g. "blocks.0.attn.qkv_proj" or "token_refiner.blocks.0.attn.qkv_proj" or "condition_proj".
        full = "model.diffusion_model." + key + ".weight"
        raw = self.ckpt.get_tensor(full).to(self.device)
        if raw.dtype == torch.int8:
            scale = self.ckpt.get_tensor("model.diffusion_model." + key + ".weight_scale").to(self.device).double()
            w = raw.double() * scale
            n, k = w.shape
            w = (w.view(n, k // 256, 256) @ self.H).view(n, k)
        else:
            w = raw.double()
        lora_prefix = "diffusion_model." + key
        for (lf, strength), keys in zip(self.loras, self.lora_keys):
            ka, kb = lora_prefix + ".lora_A.weight", lora_prefix + ".lora_B.weight"
            if ka in keys:
                a = lf.get_tensor(ka).to(self.device).double()
                b = lf.get_tensor(kb).to(self.device).double()
                kalpha = lora_prefix + ".alpha"
                ratio = float(lf.get_tensor(kalpha).item()) / float(a.shape[0]) if kalpha in keys else 1.0
                w = w + (strength * ratio) * (b @ a)
        return w.float()


def rms(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def rope_table(positions, inv_freq):
    # Match embed.cu rope_kernel: float32 angles from positions, cos/sin in FP32.
    pos = positions.float()  # [rows, 3]
    angles = (pos[:, :, None] * inv_freq[None, None, :]).reshape(pos.shape[0], ROT // 2)
    c, s = torch.cos(angles), torch.sin(angles)
    return torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2)


def rope_split_half(x, table):
    a, b, rest = x[..., :ROT // 2], x[..., ROT // 2:ROT], x[..., ROT:]
    t = table[:, None]
    return torch.cat((a * t[..., 0, 0] + b * t[..., 0, 1], a * t[..., 1, 0] + b * t[..., 1, 1], rest), dim=-1)


def exact_sdpa(q, k, v):
    attn = torch.empty_like(q)
    for head in range(HEADS):
        attn[:, head] = F.scaled_dot_product_attention(q[None, :, head], k[None, :, head], v[None, :, head])[0]
    return attn.view(q.shape[0], -1)


def run_refiner(weights, text_states):
    cond_w = weights.linear("condition_proj")
    cond_b = weights.get("condition_proj.bias").float()
    x = text_states.float() @ cond_w.T + cond_b
    del cond_w, cond_b
    for i in range(REFINER_BLOCKS):
        p = f"token_refiner.blocks.{i}."
        h1 = rms(x, weights.get(p + "norm1.weight").float())
        q, k, v = (h1 @ weights.linear(p + "attn.qkv_proj").T).view(x.shape[0], 3, HEADS, HEAD_DIM).unbind(1)
        q = rms(q, weights.get(p + "attn.q_norm.weight").float())
        k = rms(k, weights.get(p + "attn.k_norm.weight").float())
        x = x + exact_sdpa(q, k, v) @ weights.linear(p + "attn.out_proj").T
        del h1, q, k, v
        h2 = rms(x, weights.get(p + "norm2.weight").float())
        gate, up = (h2 @ weights.linear(p + "mlp.fc1").T).chunk(2, dim=-1)
        x = x + (F.silu(gate) * up) @ weights.linear(p + "mlp.fc2").T
        del h2, gate, up
    return rms(x, weights.get("token_refiner.final_norm.weight").float())


def shift_sigma(sigma, s_from, s_to):
    if sigma <= 0.0 or sigma >= 1.0 or s_from == s_to:
        return sigma
    # Inverse of time_shift(s_from, u) = s*u / (1 + (s-1)*u) -> u = sigma / (s - (s-1)*sigma)
    u = sigma / (s_from - (s_from - 1.0) * sigma)
    return (s_to * u) / (1.0 + (s_to - 1.0) * u)


def build_h(weights, req, text_refined, x_in_video, x_in_audio, sigma, dev):
    # Patchify video [24, T, H, W] -> [T*(H/2)*(W/2), 96] and audio [32, 2, A] -> [2*A, 32], then project into
    # ComfyUI's packed row order (the segments' begin..end order).
    c, t, hh, ww = x_in_video.shape
    v_rows = x_in_video.view(c, t, hh // 2, 2, ww // 2, 2).permute(1, 2, 4, 0, 3, 5).reshape(-1, c * 4)
    sigma_v = max(float(sigma), 1e-6)
    audio_scale = float(req.get_tensor("audio_scale").item())
    shift_v = float(req.get_tensor("shift_video").item())
    shift_a = float(req.get_tensor("shift_audio").item())
    carry = 1.0 if audio_scale == 1.0 else shift_sigma(sigma_v, shift_v, shift_a) / sigma_v
    a_rows = (x_in_audio * carry).permute(1, 2, 0).reshape(-1, x_in_audio.shape[0])

    vp_w, vp_b = weights.get("video_patch_proj.weight").float(), weights.get("video_patch_proj.bias").float()
    ap_w, ap_b = weights.get("audio_patch_proj.weight").float(), weights.get("audio_patch_proj.bias").float()
    cond_v = req.get_tensor("cond_video").to(dev).float()
    cond_a = req.get_tensor("cond_audio").to(dev).float()
    segs = req.get_tensor("segments").tolist()  # [begin, end, kind, t, h, w]
    total_rows = max(s[1] for s in segs)
    h = torch.empty(total_rows, HIDDEN, device=dev, dtype=torch.float32)

    cv_i = ca_i = 0
    video_range = None
    # layout::Kind: text=0, cond=1, cond_audio=2, ref_img=3, ref_audio=4, audio=5, video=6
    for begin, end, kind, *_ in segs:
        n = end - begin
        if kind == 0:
            h[begin:end] = text_refined
        elif kind in (1, 3):
            h[begin:end] = cond_v[cv_i:cv_i + n] @ vp_w.T + vp_b
            cv_i += n
        elif kind in (2, 4):
            h[begin:end] = cond_a[ca_i:ca_i + n] @ ap_w.T + ap_b
            ca_i += n
        elif kind == 5:
            h[begin:end] = a_rows @ ap_w.T + ap_b
        elif kind == 6:
            h[begin:end] = v_rows @ vp_w.T + vp_b
            video_range = (begin, end)
        else:
            raise ValueError(f"unknown segment kind {kind}")
    return h, video_range


def run_step(weights, req, steps_f, text_refined, rope, step, dev):
    sigmas = req.get_tensor("sigmas").tolist()
    sigma = float(sigmas[step])
    x_in_v = steps_f.get_tensor(f"step{step}.x_in_video").to(dev).float()
    x_in_a = steps_f.get_tensor(f"step{step}.x_in_audio").to(dev).float()
    t_emb = steps_f.get_tensor(f"step{step}.t_emb").to(dev).float()
    mod_segs = steps_f.get_tensor(f"step{step}.mod_segments").tolist()

    x, (v_begin, v_end) = build_h(weights, req, text_refined, x_in_v, x_in_a, sigma, dev)
    row_mod = torch.empty(x.shape[0], dtype=torch.long, device=dev)
    video_t = None
    for begin, end, mod in mod_segs:
        row_mod[begin:end] = mod
        if begin == v_begin:
            video_t = mod // 3

    for b in range(BLOCKS):
        p = f"blocks.{b}."
        w_ad = weights.get(p + "adaln_proj.linear.weight").float()
        b_ad = weights.get(p + "adaln_proj.linear.bias").to(torch.bfloat16).float()
        tables = (t_emb @ w_ad.T + b_ad).view(t_emb.shape[0] * 3, 6 * HIDDEN)[row_mod]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = tables.chunk(6, dim=-1)
        del w_ad, b_ad, tables

        h1 = rms(x, weights.get(p + "norm1.weight").float()) * (1.0 + scale_msa) + shift_msa
        qkv_w = weights.linear(p + "attn.qkv_proj")
        q, k, v = (h1 @ qkv_w.T).view(x.shape[0], 3, HEADS, HEAD_DIM).unbind(1)
        del h1, qkv_w
        q = rope_split_half(rms(q, weights.get(p + "attn.q_norm.weight").float()), rope)
        k = rope_split_half(rms(k, weights.get(p + "attn.k_norm.weight").float()), rope)
        attn = exact_sdpa(q, k, v)
        del q, k, v
        out_w = weights.linear(p + "attn.out_proj")
        x = x + gate_msa * (attn @ out_w.T)
        del attn, out_w, shift_msa, scale_msa, gate_msa

        h2 = rms(x, weights.get(p + "norm2.weight").float()) * (1.0 + scale_mlp) + shift_mlp
        fc1, fc2 = weights.linear(p + "mlp.fc1"), weights.linear(p + "mlp.fc2")
        mlp = torch.empty_like(x)
        for begin in range(0, x.shape[0], 4096):
            gate, up = (h2[begin:begin + 4096] @ fc1.T).chunk(2, dim=-1)
            mlp[begin:begin + 4096] = (F.silu(gate) * up) @ fc2.T
        x = x + gate_mlp * mlp
        del h2, fc1, fc2, mlp, shift_mlp, scale_mlp, gate_mlp

    # Final layer (video rows only)
    h_ad_w = weights.get("final_layer.adaln_proj.linear.weight").float()
    h_ad_b = weights.get("final_layer.adaln_proj.linear.bias").to(torch.bfloat16).float()
    head_mod = (t_emb @ h_ad_w.T + h_ad_b)[video_t]
    h_shift, h_scale = head_mod[:HIDDEN], head_mod[HIDDEN:]
    hv = rms(x[v_begin:v_end], weights.get("final_layer.norm.weight").float()) * (1.0 + h_scale) + h_shift
    vel = hv @ weights.get("final_layer.video_out.weight").float().T + weights.get("final_layer.video_out.bias").float()
    c, t, hh, ww = x_in_v.shape
    vel = vel.view(t, hh // 2, ww // 2, c, 2, 2).permute(3, 0, 1, 4, 2, 5).reshape(c, t, hh, ww)
    denoised = x_in_v + sigma * vel

    # LCM blend to next step
    sigma_next = float(sigmas[step + 1])
    if sigma_next > 0.0:
        step_noise = req.get_tensor("step_noise_video")[step].to(dev).float()
        nxt = sigma_next * step_noise + (1.0 - sigma_next) * denoised
    else:
        nxt = denoised
    return denoised.cpu().contiguous(), nxt.cpu().contiguous()


def rel_l2(a, b):
    d = (a.double() - b.double()).pow(2).sum().item()
    n = b.double().pow(2).sum().item()
    return math.sqrt(d / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lora", action="append", default=[])
    ap.add_argument("--steps", default="0,1,2,3,4,5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = a.device
    cap = Path(a.capture)
    req = safe_open(str(cap / "request.safetensors"), "pt", device="cpu")
    steps_f = safe_open(str(cap / "steps.safetensors"), "pt", device="cpu")
    cmp_f = safe_open(a.compare, "pt", device="cpu") if a.compare else None
    loras = [item.rsplit(":", 1) for item in a.lora]

    weights = Weights(a.checkpoint, loras, dev)
    text_refined = run_refiner(weights, req.get_tensor("text").to(dev))
    rope = rope_table(req.get_tensor("positions").to(dev), weights.get("rope.inv_freq").float())

    saved = {}
    step_ids = [int(s) for s in a.steps.split(",") if s.strip()]
    for s in step_ids:
        denoised, nxt = run_step(weights, req, steps_f, text_refined, rope, s, dev)
        saved[f"step{s}.denoised_video"] = denoised
        saved[f"step{s}.next_video"] = nxt
        ref_d = steps_f.get_tensor(f"step{s}.denoised_video").float()
        ref_n = steps_f.get_tensor(f"step{s}.next_video").float()
        line = (f"step {s + 1}  ref_vs_oracle: next={rel_l2(ref_n, nxt):.6f} denoised={rel_l2(ref_d, denoised):.6f}")
        if cmp_f is not None:
            eng_n = cmp_f.get_tensor(f"teacher-forced-{s + 1}").float().view_as(nxt)
            line += f"  ours_vs_oracle: next={rel_l2(eng_n, nxt):.6f}  ours_vs_ref: next={rel_l2(eng_n, ref_n):.6f}"
        print(line, flush=True)
    save_file(saved, a.out)


if __name__ == "__main__":
    main()
