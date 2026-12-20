"""vae_references.py: the video and audio VAEs' references, taken once as files (package vae-3 of R3-VAE).

  gpu    [--out DIR] [--smoke] [--cpu]   inside the 4090 hold, ComfyUI venv: the reference's own outputs (decoder frames and one tile's taps,
                                         encoder taps, conv outputs, audio latents). --smoke --cpu runs cropped inputs on the CPU.
  oracle [--out DIR] [--what ...]        CPU, FP64 (taskset lane): the decoder tile, the encoder tile-clip, the convs and the audio encoder
  report [--out DIR]                     CPU: PSNR/SSIM, the five summary JSONs in results/R3-VAE and the sha256 manifest
  check  A B                             two output folders hold the same files byte for byte (timing file excluded)
Data goes to $H3_DATA/R3-VAE/references/ (default ~/tela-data).
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("H3_DATA", Path.home() / "tela-data"))
COMFY = Path(os.environ.get("COMFY", Path.home() / "ComfyUI"))
VAES = COMFY / "models" / "vae"
INT8, FP16, AUDIO = (VAES / n for n in ("minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors", "minimax_h3_audio_vae_fp32.safetensors"))
# clip tag -> (R3-CAP folder, S2-04 hold-a1 render whose final latent the bars are checked against)
CLIPS = {"c092": ("crush-092mp", "c092-r1"), "c05": ("crush-05mp", "c05-r2")}
S204, CAP = DATA / "S2-04" / "a1-stages", DATA / "r3cap"
DEFAULT_OUT = DATA / "R3-VAE" / "references"
RESULTS = REPO / "results" / "R3-VAE"
FLAGS = ["--use-sage-attention", "--reserve-vram", "0.5", "--enable-triton-backend"]  # the render server's own flags (comfyui-setup/start.sh)
TILE_FRAMES = 7 * 4

# the table of vae-1: (name, weight key in the FP16 file, input D, H, W after padding, stride_t, stride_hw); n = 1, one tile-clip.
ROWS = [("conv_in", "encoder.conv_in", 19, 258, 258, 1, 1), ("level0", "encoder.down.0.block.0.conv1", 19, 258, 258, 1, 1),
        ("down0", "encoder.down.0.downsample.conv", 19, 257, 257, 1, 2), ("level1_first", "encoder.down.1.block.0.conv1", 19, 130, 130, 1, 1),
        ("level1_shortcut", "encoder.down.1.block.0.nin_shortcut", 17, 128, 128, 1, 1), ("level1", "encoder.down.1.block.0.conv2", 19, 130, 130, 1, 1),
        ("down1", "encoder.down.1.downsample.conv", 19, 129, 129, 2, 2), ("level2", "encoder.down.2.block.0.conv1", 11, 66, 66, 1, 1),
        ("down2", "encoder.down.2.downsample.conv", 11, 65, 65, 2, 2), ("level3_first", "encoder.down.3.block.0.conv1", 7, 34, 34, 1, 1),
        ("level3_shortcut", "encoder.down.3.block.0.nin_shortcut", 5, 32, 32, 1, 1), ("level3", "encoder.down.3.block.0.conv2", 7, 34, 34, 1, 1),
        ("down3", "encoder.down.3.downsample.conv", 7, 33, 33, 1, 2), ("level4", "encoder.down.4.block.0.conv1", 7, 18, 18, 1, 1),
        ("level5_first", "encoder.down.5.block.0.conv1", 7, 18, 18, 1, 1), ("level5_shortcut", "encoder.down.5.block.0.nin_shortcut", 5, 16, 16, 1, 1),
        ("level5", "encoder.down.5.block.0.conv2", 7, 18, 18, 1, 1), ("conv_out", "encoder.conv_out", 7, 18, 18, 1, 1),
        ("quant_conv", "quant_conv", 5, 16, 16, 1, 1), ("conv_out_folded", "fold", 7, 18, 18, 1, 1)]
TAPS = ["conv_in"] + [f"down{i}.{k}" for i in range(6) for k in ("block0", "block1") + (("downsample",) if i < 4 else ())] + ["conv_out", "quant_conv"]
TAPS = sorted(set(TAPS), key=TAPS.index)
TIME_DOWN, SPACE_DOWN = (1, 2, 2, 1, 1, 1), (2, 2, 2, 2, 1, 1)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def maxabs(a, b):
    return float((a.double() - b.double()).abs().max())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def put(path, tensors):
    save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(path))


def get(path, name):
    with safe_open(str(path), "pt") as f:
        return f.get_tensor(name)


def dump(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=1))


# ---------------------------------------------------------------- the reference (GPU, ComfyUI's own code)

def boot(cpu):
    # comfy reads its flags from argv once, at import: the render server's flags on the card, --cpu for the smoke.
    sys.argv = [sys.argv[0]] + (["--cpu"] if cpu else FLAGS)
    sys.path.insert(0, str(COMFY))
    import comfy.options
    comfy.options.enable_args_parsing()


def grab(x):
    if x.is_cuda:
        torch.cuda.synchronize()
    return x.detach().to("cpu", copy=True)


class Taps:
    """Forward hooks that keep the first call's tensor (the first tile of the first chunk or clip); they only read."""

    def __init__(self):
        self.out, self.handles = {}, []

    def after(self, name, module, pick=lambda o: o[0]):
        def hook(m, args, out):
            if name not in self.out:
                self.out[name] = grab(pick(out))
        self.handles.append(module.register_forward_hook(hook))

    def before(self, name, module, pick=lambda a: a[0][0]):
        def hook(m, args):
            if name not in self.out:
                self.out[name] = grab(pick(args))
        self.handles.append(module.register_forward_pre_hook(hook))

    def close(self):
        for h in self.handles:
            h.remove()


def load_vae(path, overlap):
    import comfy.sd, comfy.utils
    sd, meta = comfy.utils.load_torch_file(str(path), return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=meta)
    vae.throw_exception_if_invalid()
    if hasattr(vae.first_stage_model, "tile_overlap_min"):
        vae.first_stage_model.tile_overlap_min = overlap  # the workflow's VAETileOverlap node does this for the decoder (32); the encoder keeps 64
    return vae


def decode(vae, latent):
    """The workflow's VAEDecodeTiled call; the first decoder call's batch element 0 (chunk 0, top-left tile) is kept through hooks."""
    dec = vae.first_stage_model.decoder
    taps = Taps()
    taps.before("z", dec)
    taps.before("h0", dec.transformer_blocks[0])
    for i, blk in enumerate(dec.transformer_blocks):
        taps.after(f"block{i}", blk)
    taps.after("norm_out", dec.norm_out)
    taps.after("proj_out", dec.proj_out)
    taps.after("pixels", dec)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            frames = vae.decode_tiled(latent, tile_x=32, tile_y=32, overlap=4)
    finally:
        taps.close()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    frames = frames.reshape(-1, *frames.shape[-3:]).float().cpu()
    u8 = (frames * 255.0).round().clamp(0, 255).to(torch.uint8)  # the save node's rounding
    return frames, u8, taps.out, time.perf_counter() - t0


def encoder_run(vae, pixels):
    enc = vae.first_stage_model.encoder
    taps = Taps()
    taps.before("x", enc)
    taps.after("conv_in", enc.conv_in)
    for i, level in enumerate(enc.down):
        for j, blk in enumerate(level.block):
            taps.after(f"down{i}.block{j}", blk)
        if hasattr(level, "downsample"):
            taps.after(f"down{i}.downsample", level.downsample)
    taps.after("conv_out", enc.conv_out)
    taps.after("quant_conv", vae.first_stage_model.quant_conv)
    try:
        with torch.no_grad():
            z = vae.encode(pixels)
    finally:
        taps.close()
    return z.float().cpu(), taps.out


def conv_input(kind, idx, shape):
    # The CPU generator is deterministic for a seed, so the oracle regenerates the same N(0, 1) numbers; the GPU gets them rounded to FP16.
    g = torch.Generator().manual_seed((7000 if kind == "guide" else 8000) + idx)
    return torch.randn(shape, generator=g, dtype=torch.float64).half()


def conv_weights(name, key):
    with safe_open(str(FP16), "pt") as f:
        if key == "fold":  # quant_conv folded into conv_out, mean half only (the engine's vae-1 contract), folded in FP64 then rounded to FP16
            q, qb = f.get_tensor("quant_conv.weight")[:24, :, 0, 0, 0].double(), f.get_tensor("quant_conv.bias")[:24].double()
            w, b = f.get_tensor("encoder.conv_out.weight").double(), f.get_tensor("encoder.conv_out.bias").double()
            return torch.einsum("om,mcthw->octhw", q, w).half(), (q @ b + qb).half()
        return f.get_tensor(key + ".weight"), f.get_tensor(key + ".bias")


def conv_cases(smoke):
    rows = ROWS[9:] if smoke else ROWS
    for kind in ("guide", "sheet"):
        for idx, (name, key, d, h, w, st, shw) in enumerate(rows):
            yield kind, idx, name, key, (d if kind == "guide" else 1), h, w, st, shw


def gpu_convs(dev, smoke):
    dtype = torch.float32 if dev == "cpu" else torch.float16
    outs, hashes = {}, {}
    for kind, idx, name, key, d, h, w, st, shw in conv_cases(smoke):
        wt, b = conv_weights(name, key)
        if kind == "sheet" and wt.shape[2] == 3:
            wt = wt[:, :, -1:]  # one frame: the reference convolves only the last temporal tap (autopad causal_zero)
        x = conv_input(kind, idx, (1, wt.shape[1], d, h, w))
        hashes[f"{kind}.{name}"] = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        xc = x.to(dev, dtype).contiguous(memory_format=torch.channels_last_3d)
        wc = wt.to(dev, dtype).contiguous(memory_format=torch.channels_last_3d)
        with torch.no_grad():
            y = F.conv3d(xc, wc, b.to(dev, dtype), stride=(st, shw, shw))
        outs[f"{kind}.{name}"] = y.contiguous().cpu()
    return outs, hashes


def run_gpu(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    boot(a.cpu)
    import comfy.model_management as mm
    import comfy.ldm.minimax.vae as mv
    import comfy.ldm.modules.attention as attn
    dev = "cpu" if a.cpu else "cuda"
    summary, timing = {"decode": {}, "encode": {}, "audio": {}}, {}
    for tag, (cap, render) in CLIPS.items():
        if a.smoke and tag != "c05":
            continue
        latent = get(S204 / render / "final_latent.safetensors", "video").float()
        if a.smoke:
            latent = latent[:, :, :7, :16, :16].contiguous()
        for name, path in (("int8", INT8), ("fp16", FP16)):
            if a.smoke and name == "int8" and a.skip_int8:
                continue
            vae = load_vae(path, 32)
            old = mv.optimized_attention
            if name == "fp16":
                mv.optimized_attention = attn.attention_pytorch  # exact FP16 flash attention, not the server's SageAttention
            try:
                frames, u8, taps, secs = decode(vae, latent)
            finally:
                mv.optimized_attention = old
            np.save(out / f"decode-{tag}-{name}.frames.npy", frames.half().numpy())
            np.save(out / f"decode-{tag}-{name}.frames_u8.npy", u8.numpy())
            put(out / f"tile-{tag}-{name}.safetensors", taps)
            entry = {"frames": list(frames.shape), "tile_taps": len(taps), "seconds": secs}
            if name == "int8" and not a.smoke:
                with safe_open(str(CAP / cap / "decode.safetensors"), "pt") as f:
                    ref_u8, ref_f32 = f.get_tensor("Decoded.frames"), f.get_tensor("Decoded.frames_f32")
                entry["vs_r3cap_u8_differing_bytes"] = int((u8 != ref_u8).sum())
                entry["vs_r3cap_f32_bit_equal"] = bool(torch.equal(frames, ref_f32))
                entry["vs_r3cap_f32_max_abs"] = maxabs(frames, ref_f32)
            summary["decode"][f"{tag}.{name}"] = entry
            timing[f"decode.{tag}.{name}"] = secs
            del vae
            mm.soft_empty_cache()
    # encoders: the FP16 file, tiles overlap 64 as in the workflow
    vae = load_vae(FP16, 64)
    for tag, (cap, _) in CLIPS.items():
        if a.smoke and tag != "c05":
            continue
        sheet = get(CAP / cap / "sheet.safetensors", "Sheet.pixels")
        if a.smoke:
            sheet = sheet[:, :256, :256]
        z, _ = encoder_run(vae, sheet)
        put(out / f"encode-sheet-{tag}.safetensors", {"latent": z[0]})
        e = {"shape": list(z[0].shape)}
        if not a.smoke:
            ref = get(CAP / cap / "sheet.safetensors", "Sheet.latent")
            e.update(bit_equal_to_r3cap=bool(torch.equal(z[0], ref)), rel_l2_to_r3cap=rel(z[0], ref), max_abs_to_r3cap=maxabs(z[0], ref))
        summary["encode"][f"sheet.{tag}"] = e
    cap = CLIPS["c092"][0]
    guide = get(CAP / cap / "guide.safetensors", "Guide.pixels")
    if a.smoke:
        guide = guide[:17, :256, :256].contiguous()
    z, taps = encoder_run(vae, guide)
    put(out / "encode-guide.safetensors", {"latent": z[0], **{f"tap.{k}": v for k, v in taps.items()}})
    e = {"shape": list(z[0].shape), "taps": sorted(taps)}
    if not a.smoke:
        ref = get(CAP / cap / "guide.safetensors", "Guide.latent")
        e.update(bit_equal_to_r3cap=bool(torch.equal(z[0], ref)), rel_l2_to_r3cap=rel(z[0], ref), max_abs_to_r3cap=maxabs(z[0], ref),
                 same_guide_in_05mp=sha256_file(CAP / "crush-05mp" / "guide.safetensors") == sha256_file(CAP / cap / "guide.safetensors"))
    summary["encode"]["guide"] = e
    del vae
    mm.soft_empty_cache()
    outs, hashes = gpu_convs(dev, a.smoke)
    put(out / "conv-gpu.safetensors", outs)
    summary["conv_input_sha256"] = hashes
    vae = load_vae(AUDIO, 0)
    for label, file in (("Sound", "sound"), ("Forced", "forced")):
        wave = get(CAP / cap / f"{file}.safetensors", f"{label}.waveform")
        if a.smoke:
            wave = wave[:, :800 * 24]
        model, seen = vae.first_stage_model, {}
        orig = model.encode
        model.encode = lambda w, orig=orig: (seen.__setitem__("in", grab(w)), orig(w))[1]
        try:
            with torch.no_grad():
                z = vae.encode(wave).float().cpu()
        finally:
            del model.encode
        put(out / f"audio-{file}.safetensors", {"model_in": seen["in"], "latent": z[0]})
        e = {"model_in": list(seen["in"].shape), "latent": list(z[0].shape)}
        if not a.smoke:
            ref = get(CAP / cap / f"{file}.safetensors", f"{label}.latent")
            e.update(bit_equal_to_r3cap=bool(torch.equal(z[0], ref)), rel_l2_to_r3cap=rel(z[0], ref), max_abs_to_r3cap=maxabs(z[0], ref))
        summary["audio"][file] = e
    import importlib.metadata as md
    b = torch.backends
    summary["fingerprint"] = {
        "gpu": torch.cuda.get_device_name(0) if not a.cpu else "cpu", "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": b.cudnn.version(),
        "comfy_kitchen": md.version("comfy-kitchen"), "flags": "--cpu" if a.cpu else " ".join(FLAGS), "cudnn_benchmark": b.cudnn.benchmark,
        "cudnn_allow_tf32": b.cudnn.allow_tf32, "matmul_allow_tf32": b.cuda.matmul.allow_tf32,
        "fp16_accumulation": getattr(b.cuda.matmul, "allow_fp16_accumulation", None), "int8_attention_available": attn.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE,
        "server_attention": attn.optimized_attention.__name__, "fp16_decoder_attention": "attention_pytorch",
        "dynamic_vram": False, "conv_call": "F.conv3d channels_last_3d FP16 (the reference's call; kitchen fp16_conv3d is the FP16-accumulate opt-in, off)",
        "tile_overlap_decode": 32, "tile_overlap_encode": 64}
    if not a.cpu:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,power.limit,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        timing["nvidia_smi_at_end"] = smi
    dump(out, "gpu-summary.json", summary)
    dump(out, "gpu-timing.json", timing)
    print("gpu stage done", out)


# ---------------------------------------------------------------- the FP64 oracles (CPU)

def hadamard():
    # ConvRot's rotation of one 256-wide group of K: the 4th Kronecker power of H4 / 2, orthogonal and symmetric (checked against the FP16 file: 0.8 % = the INT8 quantization error, the Sylvester matrix gives 140 %).
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h


def rope_table(t, h, w):
    # Exact FP64 RoPE: coordinates (i + 0.5) / n * 2 - 1 per axis, angle = 2 pi * coordinate * 100^(-k/8), pair j = axis * 8 + k; the 5 suffix rows (4 registers + zero row) keep angle 0.
    axes = [(torch.arange(n, dtype=torch.float64) + 0.5) / n * 2 - 1 for n in (t, h, w)]
    ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    ids = torch.cat([ids, torch.zeros(5, 3, dtype=torch.float64)])
    inv = 1 / 100.0 ** torch.arange(0, 1, 0.125, dtype=torch.float64)
    ang = (2 * math.pi * ids[:, :, None] * inv[None, None, :]).flatten(1)
    return ang.cos(), ang.sin()


def rms(x, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def block_weights(path, b, int8, dtype):
    p = f"decoder.transformer_blocks.{b}."
    out = {}
    with safe_open(str(path), "pt") as f:
        for n in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
            w = f.get_tensor(p + n + ".weight").double()
            if int8:  # codes x row scale, then the rotation undone: W = W_stored . H per 256-wide group
                w = w * f.get_tensor(p + n + ".weight_scale").double()
                rows, k = w.shape
                w = (w.view(rows, k // 256, 256) @ hadamard()).view(rows, k)
            out[n] = (w.to(dtype), f.get_tensor(p + n + ".bias").to(dtype))
        for n in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            out[n] = f.get_tensor(p + n).to(dtype)
    return out


def run_block(x, w, rope):
    s, dt = x.shape[0], x.dtype
    cos, sin = (r.to(dt) for r in rope)

    def rot(t):
        a, b = t[..., :24], t[..., 24:48]
        c, sn = cos[:, None], sin[:, None]
        return torch.cat([a * c - b * sn, a * sn + b * c, t[..., 48:]], -1)

    qkv = (rms(x) * w["norm1.weight"]) @ w["attn.to_qkv"][0].T + w["attn.to_qkv"][1]
    q, k, v = qkv.view(s, 32, 192).chunk(3, -1)
    q, k = rot(rms(q)), rot(rms(k))
    out = torch.empty(s, 32, 64, dtype=dt)
    for h0 in range(0, 32, 8):  # exact softmax attention, 8 heads at a time
        sc = torch.einsum("shd,thd->hst", q[:, h0:h0 + 8], k[:, h0:h0 + 8]) / 8.0
        out[:, h0:h0 + 8] = torch.einsum("hst,thd->shd", sc.softmax(-1), v[:, h0:h0 + 8])
    x = x + w["scale1"] * (out.reshape(s, -1) @ w["attn.to_out"][0].T + w["attn.to_out"][1])
    g, u = ((rms(x) * w["norm2.weight"]) @ w["ff.w1"][0].T + w["ff.w1"][1]).chunk(2, -1)
    return x + w["scale2"] * ((F.silu(g) * u) @ w["ff.w2"][0].T + w["ff.w2"][1])


def tile_pixels(x, path):
    with safe_open(str(path), "pt") as f:
        nw, nb = f.get_tensor("decoder.norm_out.weight").double(), f.get_tensor("decoder.norm_out.bias").double()
        pw, pb = f.get_tensor("decoder.proj_out.weight").double(), f.get_tensor("decoder.proj_out.bias").double()
    y = F.layer_norm(x, (2048,), nw, nb, 1e-5) @ pw.T + pb
    return y[:1792].view(7, 16, 16, 3, 4, 16, 16).permute(3, 0, 4, 1, 5, 2, 6).reshape(3, 28, 256, 256)


def decoder_oracle(ref_file, path, int8, mode, rope):
    """mode free: the chain from the reference's embedded rows; teacher: block b is fed the reference's block b - 1 output."""
    refs = [get(ref_file, "h0")] + [get(ref_file, f"block{i}") for i in range(36)]
    x = refs[0].double()
    outs, errs = [], []
    for b in range(36):
        w = block_weights(path, b, int8, torch.float64)
        x = run_block(refs[b].double() if mode == "teacher" else x, w, rope)
        outs.append(x.float())
        errs.append({"block": b, "rel_l2": rel(refs[b + 1], x), "max_abs": maxabs(refs[b + 1], x)})
        print(f"  {mode} block {b} {errs[-1]['rel_l2']:.3e}", flush=True)
    return torch.stack(outs), errs, tile_pixels(x, path)


def oracle_decode(out, tags, only_fp16_free=False):
    torch.set_num_threads(16)
    res = {}
    rope = rope_table(7, 16, 16)
    for tag in tags:
        i8, f16 = out / f"tile-{tag}-int8.safetensors", out / f"tile-{tag}-fp16.safetensors"
        r = {}
        if i8.exists():
            w = block_weights(INT8, 0, True, torch.float64)
            h0 = get(i8, "h0").double()
            r["fp32_self_check_block0_rel_l2"] = rel(run_block(h0.float(), {k: ((v[0].float(), v[1].float()) if isinstance(v, tuple) else v.float()) for k, v in w.items()}, rope), run_block(h0, w, rope))
            for mode in ("free", "teacher"):
                outs, errs, px = decoder_oracle(i8, INT8, True, mode, rope)
                put(out / f"oracle-{tag}-int8-{mode}.safetensors", {"blocks": outs, "pixels": px.float()})
                ref_px = get(i8, "pixels").double()
                r[f"int8_{mode}"] = {"per_block": errs, "pixels_rel_l2": rel(ref_px, px)}
                if mode == "free" and f16.exists():  # the oracle (INT8 weights) against the FP16 decoder's tile
                    refs = [get(f16, f"block{k}") for k in range(36)]
                    r["int8_oracle_vs_fp16_decoder"] = {"per_block_rel_l2": [rel(refs[k], outs[k]) for k in range(36)], "pixels_rel_l2": rel(get(f16, "pixels"), px)}
                    r["int8_reference_vs_fp16_decoder"] = {"per_block_rel_l2": [rel(refs[k], get(i8, f"block{k}")) for k in range(36)], "pixels_rel_l2": rel(get(f16, "pixels"), ref_px)}
        if f16.exists():
            outs, errs, px = decoder_oracle(f16, FP16, False, "free", rope)
            put(out / f"oracle-{tag}-fp16-free.safetensors", {"blocks": outs, "pixels": px.float()})
            r["fp16_free"] = {"per_block": errs, "pixels_rel_l2": rel(get(f16, "pixels"), px)}
        res[tag] = r
    return res


# The encoder in FP64, written from the formulas (not the reference's module): conv3d is a sum over taps of Cout x Cin GEMMs, so no im2col buffer of 30 GB.
def conv64(x, w, b, st=1, shw=1, pad=(1, 1, 1, 1), front=2):
    if any(pad):
        x = F.pad(x[None], (pad[0], pad[1], pad[2], pad[3], 0, 0), mode="reflect")[0]
    if front:
        x = F.pad(x, (0, 0, 0, 0, front, 0))
    return conv_taps(x, w, b, st, shw)


def conv_taps(x, w, b, st, shw):
    co, ci, kt, kh, kw = w.shape
    d, h, wd = x.shape[1:]
    zo, po, qo = (d - kt) // st + 1, (h - kh) // shw + 1, (wd - kw) // shw + 1
    out = b[:, None].expand(co, zo * po * qo).clone()
    for a in range(kt):
        for r in range(kh):
            for s in range(kw):
                patch = x[:, a:a + st * (zo - 1) + 1:st, r:r + shw * (po - 1) + 1:shw, s:s + shw * (qo - 1) + 1:shw].reshape(ci, -1)
                out.addmm_(w[:, :, a, r, s], patch)
    return out.view(co, zo, po, qo)


def norm_silu(x, w, b):
    c, t, h, wd = x.shape
    g = x.permute(1, 0, 2, 3).reshape(t, 32, -1)  # statistics per frame and group
    y = ((g - g.mean(-1, keepdim=True)) * torch.rsqrt(g.var(-1, unbiased=False, keepdim=True) + 1e-6)).view(t, c, h, wd).permute(1, 0, 2, 3)
    return F.silu(y * w[:, None, None, None] + b[:, None, None, None])


class Enc64:
    def __init__(self):
        self.f = safe_open(str(FP16), "pt")

    def p(self, key):
        return self.f.get_tensor(key + ".weight").double(), self.f.get_tensor(key + ".bias").double()

    def block(self, x, i, j):
        k = f"encoder.down.{i}.block.{j}."
        h = conv64(norm_silu(x, *self.p(k + "norm1")), *self.p(k + "conv1"))
        if f"{k}nin_shortcut.weight" in self.f.keys():
            x = conv_taps(x, *self.p(k + "nin_shortcut"), 1, 1)
        return conv64(norm_silu(h, *self.p(k + "norm2")), *self.p(k + "conv2")) + x

    def tap(self, name, x):
        if name == "conv_in":
            return conv64(x, *self.p("encoder.conv_in"))
        if name == "conv_out":
            return conv64(norm_silu(x, *self.p("encoder.norm_out")), *self.p("encoder.conv_out"))
        if name == "quant_conv":
            return conv_taps(x, *self.p("quant_conv"), 1, 1)
        level, kind = name.split(".")
        i = int(level[4:])
        if kind == "downsample":
            return conv64(x, *self.p(f"encoder.down.{i}.downsample.conv"), TIME_DOWN[i], SPACE_DOWN[i], pad=(0, 1, 0, 1))
        return self.block(x, i, int(kind[5:]))


def oracle_encode(out):
    torch.set_num_threads(16)
    path = out / "encode-guide.safetensors"
    ref = {k: get(path, f"tap.{k}").double() for k in TAPS + ["x"]}
    enc, res = Enc64(), {"free_run": {}, "teacher_forced": {}}
    x, oracle = ref["x"], {}
    for prev, name in zip(["x"] + TAPS, TAPS):
        t0 = time.time()
        x = enc.tap(name, x)
        tf = enc.tap(name, ref[prev])
        oracle[name] = x
        res["free_run"][name] = {"rel_l2": rel(ref[name], x), "max_abs": maxabs(ref[name], x)}
        res["teacher_forced"][name] = {"rel_l2": rel(ref[name], tf), "max_abs": maxabs(ref[name], tf)}
        print(f"  {name} free {res['free_run'][name]['rel_l2']:.3e} teacher {res['teacher_forced'][name]['rel_l2']:.3e} ({time.time() - t0:.0f} s)", flush=True)
    put(out / "oracle-encode-moments.safetensors", {"moments_free_run": oracle["quant_conv"].float()})
    return res


def oracle_convs(out, smoke):
    torch.set_num_threads(16)
    gpu = out / "conv-gpu.safetensors"
    summary = json.loads((out / "gpu-summary.json").read_text())
    res = {}
    for kind, idx, name, key, d, h, w, st, shw in conv_cases(smoke):
        wt, b = conv_weights(name, key)
        if kind == "sheet" and wt.shape[2] == 3:
            wt = wt[:, :, -1:]
        x = conv_input(kind, idx, (1, wt.shape[1], d, h, w))
        assert hashlib.sha256(x.numpy().tobytes()).hexdigest() == summary["conv_input_sha256"][f"{kind}.{name}"], "random input differs from the GPU stage's"
        y = conv_taps(x[0].double(), wt.double(), b.double(), st, shw)[None]
        g = get(gpu, f"{kind}.{name}")
        res[f"{kind}.{name}"] = {"rel_l2": rel(g, y), "max_abs": maxabs(g, y), "out_shape": list(g.shape), "flop": 2 * g[0, 0].numel() * g.shape[1] * wt.shape[1] * wt[0, 0].numel()}
        print(f"  conv {kind}.{name} {res[f'{kind}.{name}']['rel_l2']:.3e}", flush=True)
    return res


def oracle_audio(out):
    torch.set_num_threads(16)
    boot(True)
    from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
    from safetensors.torch import load_file
    model = MiniMaxH3AudioVAE()
    model.load_state_dict(load_file(str(AUDIO)), strict=True)
    model.double().eval()  # the reference's own module in FP64: the math is the reference's, only the precision differs
    res = {}
    for file in ("sound", "forced"):
        wave, ref = get(out / f"audio-{file}.safetensors", "model_in"), get(out / f"audio-{file}.safetensors", "latent")
        with torch.no_grad():
            z = model.encode(wave.double())[0]
        put(out / f"oracle-audio-{file}.safetensors", {"latent": z.float()})
        res[file] = {"rel_l2": rel(ref, z), "max_abs": maxabs(ref, z)}
        print("  audio", file, res[file], flush=True)
    return res


def run_oracle(a):
    out = Path(a.out)
    what = a.what.split(",")
    res = {}
    if "convs" in what:
        res["convs"] = oracle_convs(out, a.smoke)
    if "encode" in what:
        res["encode"] = oracle_encode(out)
    if "audio" in what:
        res["audio"] = oracle_audio(out)
    if "decode" in what:
        res["decode"] = oracle_decode(out, [t for t in CLIPS if (a.smoke is False or t == "c05")] if a.clips is None else a.clips.split(","))
    for k, v in res.items():
        dump(out, f"oracle-{k}.json", v)


# ---------------------------------------------------------------- report

def frame_scores(pair):
    from skimage.metrics import structural_similarity
    a, b, is_u8 = pair
    top = 255.0 if is_u8 else 1.0
    a, b = a.astype(np.float64), b.astype(np.float64)
    mse = float(((a - b) ** 2).mean())
    return (float("inf") if mse == 0 else 10 * math.log10(top * top / mse)), structural_similarity(a, b, channel_axis=2, data_range=top)


def compare_frames(x, y, is_u8):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        r = list(ex.map(frame_scores, [(x[i], y[i], is_u8) for i in range(len(x))], chunksize=4))
    p, s = np.array([v[0] for v in r]), np.array([v[1] for v in r])
    return {"psnr_mean": float(p.mean()), "psnr_min": float(p.min()), "ssim_mean": float(s.mean()), "ssim_min": float(s.min())}


def mkv_frames(path, h, w):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}


def run_report(a):
    out = Path(a.out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    gpu = json.loads((out / "gpu-summary.json").read_text())
    orc = {k: json.loads((out / f"oracle-{k}.json").read_text()) for k in ("decode", "encode", "audio", "convs") if (out / f"oracle-{k}.json").exists()}
    fp = gpu["fingerprint"]
    dec = {"fingerprint": fp, "lab_22nov_int8_vs_fp16_psnr_db": 43.6, "clips": {}}
    for tag in CLIPS:
        i8u, f8u = (np.load(out / f"decode-{tag}-{n}.frames_u8.npy") for n in ("int8", "fp16"))
        i8f, f8f = (np.load(out / f"decode-{tag}-{n}.frames.npy") for n in ("int8", "fp16"))
        mkv = mkv_frames(S204 / CLIPS[tag][1] / "frames.mkv", i8u.shape[1], i8u.shape[2])
        c = {"frames": list(i8u.shape), "gpu_stage": gpu["decode"][f"{tag}.int8"],
             "int8_u8_vs_s204_frames_mkv": {"frames": len(mkv), "differing_bytes": int((mkv != i8u).sum()), "max_diff": int(np.abs(mkv.astype(int) - i8u).max())},
             "int8_vs_fp16_u8": compare_frames(i8u, f8u, True), "int8_vs_fp16_float16": compare_frames(i8f, f8f, False)}
        if tag in orc.get("decode", {}):
            c["tile"] = orc["decode"][tag]
        dec["clips"][tag] = c
        print("decode report", tag, c["int8_vs_fp16_u8"], flush=True)
    dump(RESULTS, "decode-reference.json", dec)
    dump(RESULTS, "encode-reference.json", {"fingerprint": fp, "gpu_stage": gpu["encode"], "oracle_guide_tile_clip": orc.get("encode")})
    dump(RESULTS, "audio-reference.json", {"fingerprint": fp, "gpu_stage": gpu["audio"], "oracle": orc.get("audio")})
    conv = orc.get("convs", {})
    dump(RESULTS, "conv-reference-errors.json", {"fingerprint": fp, "call": fp["conv_call"], "input": "N(0,1) float64 from torch.Generator seed 7000+row (guide) / 8000+row (sheet), rounded to FP16; the checkpoint's real FP16 weights and biases; oracle = FP64 CPU on the same rounded values",
                                                 "rows": conv})
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p), **({"tensors": header(p)} if p.suffix == ".safetensors" else {})}
             for p in sorted(out.iterdir()) if p.name != "gpu-timing.json" and p.is_file()}
    dump(RESULTS, "references.json", {"folder": "~/tela-data/R3-VAE/references", "files": files})


def strip_timing(path):
    obj = json.loads(Path(path).read_text())
    for entry in obj.get("decode", {}).values():
        entry.pop("seconds", None)
    return obj


def run_check(a):
    names = lambda d: sorted(p.name for p in Path(d).iterdir() if p.name != "gpu-timing.json")
    bad = [] if names(a.a) == names(a.b) else ["file lists differ"]
    for n in names(a.a):
        pa, pb = Path(a.a) / n, Path(a.b) / n
        if not pb.exists():
            continue
        same = (strip_timing(pa) == strip_timing(pb)) if n == "gpu-summary.json" else (sha256_file(pa) == sha256_file(pb))
        if not same:
            bad.append(n)
    print("check:", "FAILED " + str(bad) if bad else "identical")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["gpu", "oracle", "report", "check"])
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--what", default="convs,encode,audio,decode")
    ap.add_argument("--clips")
    a = ap.parse_args()
    {"gpu": run_gpu, "oracle": run_oracle, "report": run_report, "check": run_check}[a.stage](a)


if __name__ == "__main__":
    main()
