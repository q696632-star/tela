"""L0 cases for the embed kernels: inputs, an FP64 oracle and the reference's own output, one safetensors file.

  python3 embed_cases.py [--device cpu|cuda] [--out DIR]       (writes DIR/cases.safetensors, default tela-data/p07)

The reference outputs come from the functions of comfy/ldm/minimax/model.py (copied below, line numbers in the comments,
because importing the module starts ComfyUI's device setup) and from torch's own ops on `--device`; the test that reads
the file runs our kernel on the same inputs and requires its error vs the FP64 oracle to be no larger than the reference's.
Weights, the curve table and inv_freq are the checkpoint's, so the shapes and values are the real ones.
"""
import argparse
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CHECKPOINT = os.path.join(os.environ.get("H3_MODELS", os.path.expanduser("~/ComfyUI/models")), "diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors")
PREFIX = "model.diffusion_model."


def patchify_video(latent, patch_size=(1, 2, 2)):  # model.py:49
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):  # model.py:59
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent):  # model.py:66
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def reference_rope(positions, inv_freq):  # MiniMaxH3Model.rope_freqs (model.py:558) + rope_rotation_table (model.py:156)
    pos = positions.to(torch.float32)
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    c, s = torch.cos(half), torch.sin(half)
    return torch.stack([c, -s, s, c], dim=-1).reshape(-1, 48, 2, 2).to(torch.bfloat16)


def reference_curve(table, t_vals):  # MiniMaxH3Model._time_embedding, curve form (model.py:639)
    pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
    return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=os.path.join(os.environ.get("H3_DATA", "."), "p07"))
    args = parser.parse_args()
    device = args.device
    gen = torch.Generator().manual_seed(7)

    def randn(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    with safe_open(CHECKPOINT, "pt") as ck:
        weight = lambda name: ck.get_tensor(PREFIX + name)
        video_w, video_b = weight("video_patch_proj.weight"), weight("video_patch_proj.bias")
        audio_w, audio_b = weight("audio_patch_proj.weight"), weight("audio_patch_proj.bias")
        table, inv_freq = weight("adaln_t_table"), weight("rope.inv_freq")
        head_norm, head_w, head_b = weight("final_layer.norm.weight"), weight("final_layer.video_out.weight"), weight("final_layer.video_out.bias")

    out = {}

    def put(name, tensor):
        out[name] = tensor.detach().cpu().contiguous()

    # patchify: the reference's model input is the latent cast to BF16 (apply_model), then patchify_video in FP32.
    for i, (t, h, w) in enumerate([(3, 8, 6), (22, 60, 34)]):
        x = randn(24, t, h, w, scale=2.0)
        put(f"patchify{i}.in", x)
        put(f"patchify{i}.oracle", patchify_video(x[None].double()))
        put(f"patchify{i}.ref", patchify_video(x[None].to(device).bfloat16().float()))

    # pack_audio: the carry multiplies in BF16 (MiniMaxH3Model.forward: audio_src * carry.to(bf16)); scale 1 skips it.
    for i, (a, scale) in enumerate([(122, 0.8125), (7, 0.5144381523132324), (122, 1.0)]):
        x = randn(32, 2, a, scale=2.0)
        put(f"pack{i}.in", x)
        put(f"pack{i}.scale", torch.tensor(scale, dtype=torch.float32))
        put(f"pack{i}.oracle", pack_audio(x[None].double()) * torch.tensor(scale, dtype=torch.float32).double())
        xb = x[None].to(device).bfloat16()
        if scale != 1.0:
            xb = xb * torch.tensor(scale, device=device).bfloat16()
        put(f"pack{i}.ref", pack_audio(xb.float()))

    # project: FP32 linear on the BF16-exact weight; ComfyUI adds the bias rounded to BF16 (measured against the dump).
    for i, (n, w_, b_) in enumerate([(1000, video_w, video_b), (244, audio_w, audio_b)]):
        rows = randn(n, w_.shape[1], scale=1.5)
        put(f"project{i}.rows", rows)
        put(f"project{i}.w", w_)
        put(f"project{i}.b", b_)
        put(f"project{i}.oracle", rows.double() @ w_.double().T + b_.double())
        put(f"project{i}.ref", torch.nn.functional.linear(rows.to(device), w_.to(device).float(), b_.to(device).bfloat16().float()).bfloat16())

    # curve: the unique timesteps of a render, the clamps, the ends and random values.
    t_vals = torch.cat([torch.tensor([0.0, 1.0, 0.0769230769, 0.999, 0.25, 0.5, 2e-7, 0.6667, -0.1, 1.2]), torch.rand(54, generator=gen)])
    put("curve.table", table)
    put("curve.t", t_vals)
    pos = t_vals.double().clamp(0, 1) * 1024
    i0 = pos.floor().long().clamp(max=1023)
    tab = table.double()
    put("curve.oracle", tab[i0] + (pos - i0).unsqueeze(1) * (tab[i0 + 1] - tab[i0]))
    put("curve.ref", reference_curve(table.to(device), t_vals.to(device)))

    # rope: positions as a render has them (frames, rows and columns of the patch grid, some fractional) and far larger.
    positions = torch.cat([torch.rand(3000, 3, generator=gen, dtype=torch.float64) * 40, torch.rand(1000, 3, generator=gen, dtype=torch.float64) * 2000 - 1000])
    put("rope.positions", positions)
    put("rope.inv_freq", inv_freq)
    angle = positions.unsqueeze(-1) * inv_freq.double().view(1, 1, -1)
    half = torch.cat(angle.unbind(dim=1), dim=-1)
    c, s = torch.cos(half), torch.sin(half)
    put("rope.oracle", torch.stack([c, -s, s, c], dim=-1).reshape(-1, 48, 2, 2))
    put("rope.ref", reference_rope(positions.to(device), inv_freq.to(device)))

    # head: BF16 hidden rows with a few huge channels (as a DiT's last block has), the checkpoint's norm, head and a
    # real modulation row (AdaLN of the curve at t = 0.0769).
    n = 2500
    x = randn(n, 5376, scale=2.0)
    x[:, [17, 2051, 4000]] *= 60.0
    x = x.bfloat16()
    curve_row = reference_curve(table, torch.tensor([0.0769230769]))
    with safe_open(CHECKPOINT, "pt") as ck:
        shift_scale = torch.nn.functional.linear(curve_row, ck.get_tensor(PREFIX + "final_layer.adaln_proj.linear.weight").float(), ck.get_tensor(PREFIX + "final_layer.adaln_proj.linear.bias").float())
    shift, scale = shift_scale[0, :5376].contiguous(), shift_scale[0, 5376:].contiguous()
    eps = 1e-5
    for name, tensor in [("x", x), ("norm_weight", head_norm), ("shift", shift), ("scale", scale), ("w", head_w), ("b", head_b)]:
        put(f"head.{name}", tensor)
    put("head.eps", torch.tensor(eps, dtype=torch.float32))
    xd = x.double()
    normed = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * head_norm.double()
    put("head.oracle", (normed * (1.0 + scale.double()) + shift.double()) @ head_w.double().T + head_b.double())
    xr, nw, sh, sc = x.to(device), head_norm.to(device), shift.to(device), scale.to(device)
    modulated = (torch.nn.functional.rms_norm(xr, (5376,), nw, eps) * (1.0 + sc) + sh).to(torch.float32)
    put("head.ref", torch.nn.functional.linear(modulated, head_w.to(device).float(), head_b.to(device).bfloat16().float()))

    # denoise: x - model_output * sigma with the model output = -bf16(unpatchify(rows)) (model.py:819 and calculate_denoised).
    t, h, w = 22, 60, 34
    rows = randn(t * (h // 2) * (w // 2), 96, scale=3.0)
    x = randn(24, t, h, w, scale=2.0)
    sigma = torch.tensor(0.9230769872665405, dtype=torch.float32)
    put("denoise.rows", rows)
    put("denoise.x", x)
    put("denoise.sigma", sigma)
    put("denoise.oracle", x.double() + sigma.double() * unpatchify_video(rows.double(), t, h // 2, w // 2)[0])
    velocity = -unpatchify_video(rows.to(device), t, h // 2, w // 2).bfloat16().float()[0]
    put("denoise.ref", x.to(device) - velocity * sigma.to(device))

    os.makedirs(args.out, exist_ok=True)
    save_file(out, os.path.join(args.out, "cases.safetensors"))
    print("wrote", os.path.join(args.out, "cases.safetensors"), len(out), "tensors on", device)


if __name__ == "__main__":
    main()
