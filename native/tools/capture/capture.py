"""Golden capture: what round 2 tests the engine against, taken from ComfyUI's own code during one real render.

Output directory (any; linked from $H3_DATA/capture/<its name> when that is free), all .safetensors:
  request.safetensors   every field of model::Request, named as the field, ComfyUI's row order, host tensors
    segments i32 [n,6]     begin, end, kind (layout::Kind order: text cond cond_audio ref_img ref_audio audio video), t, h, w
    positions f64 [rows,3] tags u8 [text rows] text bf16 [text rows,5120]  cond_video f32 [rows,96]  cond_audio f32 [rows,32]
    visual_aug audio_aug audio_scale shift_video shift_audio: f32 0-d      video_t video_h video_w audio_t: i32 0-d
    video, noise_video, clean_video f32 [24,t,h,w]; audio, noise_audio, clean_audio f32 [32,2,T]   (x0 = noise_scaling(sigma_0, noise, clean))
    mask_video, mask_audio f32, latent-shaped, shape [0] when the render had no mask
    step_noise_video f32 [steps-1,24,t,h,w], step_noise_audio [steps-1,32,2,T]   sigmas f32 [steps+1]   sampler u8 (the name's bytes)
  steps.safetensors     per step i: step<i>.{x,x_in,model,denoised,next}_{video,audio} (x entering the step, the model's input after
                        mask_input, the model's output before mask_output, the output after it, the latent after the step),
                        step<i>.dit_{video,audio} (bf16 [1,...]: what the DiT's _forward receives, after the audio carry), step<i>.timestep f32 [1],
                        step<i>.mod_segments i32 [m,3], step<i>.unique_t f64 [M], step<i>.t_emb f32 [M,8]
  ops-step0.safetensors, ops-step2.safetensors   (first dense step, first Spark step), blocks 0, 1, 49 as block<b>.<name>:
                        x_in norm1_out h1 qkv_out attn_out attn_proj x1 norm2_out h2 fc1_out mlp_out x_out (bf16 [S,...], every row),
                        the six AdaLN tables {shift,scale,gate}_{msa,mlp} (f32 [M,5376]); fc2's input is swiglu(fc1_out)
                        top level: refiner_out, condition_in/out, refiner0.<linear>.in/out, h (embedded), rope_table, t_emb, final_video, final_audio
  weights.safetensors   <set>/<checkpoint name> for blocks 0 and 49 (int8 .weight + f32 .weight_scale), token_refiner block 0 and
                        condition_proj (bf16), as ComfyUI holds them after merging, for the five LoRA sets in SETS
  final_latent.safetensors   the render's final latent (S1-01's LabDumpLatent), compared with S1-01's reference
  manifest.json         sha256 of every file, the hash of every step's input latents, and whether each step's DiT input equals the reference's own

Usage:
  python3 capture.py --check DIR --reference FILE     exit 0 when the directory is complete, its hashes match and its final latent is the
                                                      reference's bit for bit (this GPU's undumped render of the same graph)
  python3 capture.py --manifest DIR --reference FILE [--dump DIR]   write manifest.json (CPU); --dump: the reference's own per-step inputs
  ComfyUI's python capture.py --run DIR [--clip crush] [--size 0.5|0.92]   the hold: starts its own server, renders the graph
                                                      eval/workflow-api/<clip>-<size>mp.json with hooks, captures weights, stops it
  Environment: H3_DATA (data root), H3_COMFY (ComfyUI folder), H3_INPUT (the graph's input folder), H3_PORT (our own server's port).
This file is also a ComfyUI custom node module (LabCaptureModel, LabCaptureWeights); --check and --manifest need only the standard library.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

REPO = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("H3_DATA", "."))
SIZE_TAGS = {"0.5": "05", "0.92": "092"}
STEPS, OPS_STEPS, OPS_BLOCKS = 6, (0, 2), (0, 1, 49)
KINDS = ["text", "cond", "cond_audio", "ref_img", "ref_audio", "audio", "video"]
HIDDEN, TEXT_DIM = 5376, 5120
LINEARS = {"attn.qkv_proj": (21504, 5376), "attn.out_proj": (5376, 7168), "mlp.fc1": (28672, 5376), "mlp.fc2": (5376, 14336)}
PIKA, SLIDER = "pika_h3_flex_ref2va_v1_bf16.safetensors", "MMH3-RealismSlider-V1.safetensors"
SETS = {"none": [], "pika_1": [(PIKA, 1.0)], "pika_1+slider_1.5": [(PIKA, 1.0), (SLIDER, 1.5)],
        "slider_1.5+pika_1": [(SLIDER, 1.5), (PIKA, 1.0)], "pika_0.5": [(PIKA, 0.5)]}
WEIGHT_BLOCKS = (0, 49)

# ---------------------------------------------------------------- the files' contract (standard library only)

# A shape is a tuple of ints and symbols. Symbols (rows, text, ...) must take one value across the whole request, so the
# check catches a tensor from another render as well as a wrong rank.
REQUEST = {
    "segments": ("I32", ("n", 6)), "positions": ("F64", ("rows", 3)), "tags": ("U8", ("text",)), "text": ("BF16", ("text", TEXT_DIM)),
    "cond_video": ("F32", ("cv", 96)), "cond_audio": ("F32", ("ca", 32)),
    "visual_aug": ("F32", ()), "audio_aug": ("F32", ()), "audio_scale": ("F32", ()), "shift_video": ("F32", ()), "shift_audio": ("F32", ()),
    "video_t": ("I32", ()), "video_h": ("I32", ()), "video_w": ("I32", ()), "audio_t": ("I32", ()),
    "video": ("F32", (24, "vt", "vh", "vw")), "noise_video": ("F32", (24, "vt", "vh", "vw")), "clean_video": ("F32", (24, "vt", "vh", "vw")),
    "audio": ("F32", (32, 2, "at")), "noise_audio": ("F32", (32, 2, "at")), "clean_audio": ("F32", (32, 2, "at")),
    "step_noise_video": ("F32", ("noises", 24, "vt", "vh", "vw")), "step_noise_audio": ("F32", ("noises", 32, 2, "at")),
    "sigmas": ("F32", ("sigmas",)), "sampler": ("U8", ("name",)),
}
MASKS = {"mask_video": (24, "vt", "vh", "vw"), "mask_audio": (32, 2, "at")}
STEP_LATENTS = [f"{k}_{s}" for k in ("x", "x_in", "model", "denoised", "next", "dit") for s in ("video", "audio")]


def block_spec():
    spec = {name: ("BF16", ("S", width)) for name, width in
            (("x_in", HIDDEN), ("norm1_out", HIDDEN), ("h1", HIDDEN), ("attn_out", LINEARS["attn.out_proj"][1]), ("attn_proj", HIDDEN),
             ("x1", HIDDEN), ("norm2_out", HIDDEN), ("h2", HIDDEN), ("mlp_out", HIDDEN), ("x_out", HIDDEN),
             ("qkv_out", LINEARS["attn.qkv_proj"][0]), ("fc1_out", LINEARS["mlp.fc1"][0]))}
    # AdaLN makes three modulation rows (video, text, audio tag) per distinct timestep, so its tables have 3M rows where t_emb has M.
    spec.update({f"{k}_{t}": ("F32", ("M3", HIDDEN)) for k in ("shift", "scale", "gate") for t in ("msa", "mlp")})
    return spec


def top_spec():
    spec = {"refiner_out": ("BF16", ("text", HIDDEN)), "condition_in": ("BF16", ("text", TEXT_DIM)), "condition_out": ("BF16", ("text", HIDDEN)),
            "h": ("BF16", ("S", HIDDEN)), "rope_table": ("BF16", (1, "S", 1, 48, 2, 2)), "t_emb": ("F32", ("M", 8)),
            "final_video": ("F32", ("vrows", 96)), "final_audio": ("F32", ("arows", 32))}
    spec.update({f"refiner0.{lin}.{d}": ("BF16", ("text", cols)) for lin, (rows, k) in LINEARS.items() for d, cols in (("in", k), ("out", rows))})
    return spec




def read_header(path):
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return header, 8 + size


def sha256_file(path, start=0, stop=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = (os.path.getsize(path) if stop is None else stop) - start
        while left > 0:
            chunk = f.read(min(1 << 24, left))
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def tensor_sha256(path, name):
    header, base = read_header(path)
    a, b = header[name]["data_offsets"]
    return sha256_file(path, base + a, base + b)


def merge_safetensors(parts, out):
    """Concatenates .safetensors files into one by streaming their data, never holding a tensor in memory."""
    entries = []
    for part in parts:
        header, base = read_header(part)
        entries += [(name, info, part, base) for name, info in header.items()]
    names = [e[0] for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate tensor names merging into {out}")
    header, offset = {}, 0
    for name, info, _, _ in entries:
        size = info["data_offsets"][1] - info["data_offsets"][0]
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for name, info, part, base in entries:
            a, b = info["data_offsets"]
            with open(part, "rb") as src:
                src.seek(base + a)
                shutil.copyfileobj(_limited(src, b - a), f, 1 << 24)


class _limited:
    def __init__(self, f, n):
        self.f, self.n = f, n

    def read(self, k):
        data = self.f.read(min(k, self.n))
        self.n -= len(data)
        return data


def check_tensors(path, spec, symbols, where, problems):
    header, _ = read_header(path)
    for name, (dtype, shape) in spec.items():
        info = header.get(name)
        if info is None:
            problems.append(f"{where}: missing {name}")
            continue
        got = tuple(info["shape"])
        if info["dtype"] != dtype or len(got) != len(shape):
            problems.append(f"{where}: {name} is {info['dtype']}{list(got)}, documented {dtype}{list(shape)}")
            continue
        for want, have in zip(shape, got):
            if symbols.setdefault(want, have) != have if isinstance(want, str) else want != have:
                problems.append(f"{where}: {name} dim {want} is {have}, expected {symbols.get(want, want)}")
    return header


def weight_spec(prefix):
    spec = {}
    for block in WEIGHT_BLOCKS:
        for lin, (rows, k) in LINEARS.items():
            spec[f"{prefix}blocks.{block}.{lin}.weight"] = ("I8", (rows, k))
            spec[f"{prefix}blocks.{block}.{lin}.weight_scale"] = ("F32", (rows, 1))
    for lin, (rows, k) in LINEARS.items():
        spec[f"{prefix}token_refiner.blocks.0.{lin}.weight"] = ("BF16", (rows, k))
    spec[f"{prefix}condition_proj.weight"] = ("BF16", (HIDDEN, TEXT_DIM))
    spec[f"{prefix}condition_proj.bias"] = ("BF16", (HIDDEN,))
    return spec


def check(directory, reference):
    problems = []
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if not manifest:
        problems.append("manifest.json missing")
    for name, info in manifest.get("files", {}).items():
        path = directory / name
        if not path.exists() or path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
            problems.append(f"manifest: {name} missing, resized or changed")
    errors = directory / "capture-errors.json"
    if errors.exists() and json.loads(errors.read_text()):
        problems.append(f"hook errors recorded in {errors.name}")

    symbols = {}
    request = directory / "request.safetensors"
    if request.exists():
        header = check_tensors(request, REQUEST, symbols, "request", problems)
        for name, shape in MASKS.items():
            info = header.get(name)
            if info is None:
                problems.append(f"request: missing {name}")
            elif info["shape"] != [0] and tuple(info["shape"]) != tuple(symbols.get(d, d) for d in shape):
                problems.append(f"request: {name} is {info['shape']}, neither empty nor latent-shaped")
        if symbols.get("sigmas") and symbols.get("noises") != symbols["sigmas"] - 2:
            problems.append("request: step noises are not steps - 1")
    else:
        problems.append("request.safetensors missing")

    steps = directory / "steps.safetensors"
    if steps.exists():
        header, _ = read_header(steps)
        count = symbols.get("sigmas", STEPS + 1) - 1
        for i in range(count):
            for name in STEP_LATENTS + ["mod_segments", "unique_t", "t_emb", "timestep"]:
                if f"step{i}.{name}" not in header:
                    problems.append(f"steps: missing step{i}.{name}")
            check_tensors(steps, {f"step{i}.dit_video": ("BF16", (1, 24, "vt", "vh", "vw")), f"step{i}.dit_audio": ("BF16", (1, 32, 2, "at")),
                                  f"step{i}.timestep": ("F32", (1,))}, symbols, "steps", problems)
    else:
        problems.append("steps.safetensors missing")

    for step in OPS_STEPS:
        path = directory / f"ops-step{step}.safetensors"
        if not path.exists():
            problems.append(f"{path.name} missing")
            continue
        local = dict(symbols)
        local["S"] = symbols.get("rows", local.get("S"))
        check_tensors(path, top_spec(), local, path.name, problems)
        for block in OPS_BLOCKS:
            check_tensors(path, {f"block{block}.{n}": s for n, s in block_spec().items()}, local, path.name, problems)
        if local.get("M3") != 3 * local.get("M", 0):
            problems.append(f"{path.name}: AdaLN tables have {local.get('M3')} rows for {local.get('M')} timesteps")

    weights = directory / "weights.safetensors"
    if weights.exists():
        for name in SETS:
            check_tensors(weights, weight_spec(f"{name}/"), {}, f"weights {name}", problems)
    else:
        problems.append("weights.safetensors missing")

    latent = directory / "final_latent.safetensors"
    if latent.exists() and reference.exists():
        if sha256_file(latent) != sha256_file(reference):
            problems.append(f"final latent differs from {reference}")
    else:
        problems.append(f"final_latent.safetensors or the reference {reference} missing")
    return problems


def write_manifest(directory, reference, dump):
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in sorted(directory.iterdir()) if p.suffix in (".safetensors", ".json") and p.name != "manifest.json"}
    steps = directory / "steps.safetensors"
    inputs = {f"step{i}.{k}_{s}": tensor_sha256(steps, f"step{i}.{k}_{s}") for i in range(STEPS) for k in ("x", "dit") for s in ("video", "audio")}
    manifest = {"files": files, "input_latents_sha256": inputs, "input_parity_with_reference_dump": input_parity(directory, dump), "reference_latent": str(reference),
                "reference_latent_sha256": sha256_file(reference)}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def input_parity(directory, dump):
    """Whether the DiT inputs of every step equal the reference's own (a dumped render): the inputs the bars are checked against. Empty without a dump."""
    out = {}
    if dump is None:
        return out
    ours, (h_ours, base_ours) = directory / "steps.safetensors", read_header(directory / "steps.safetensors")
    for step in range(STEPS):
        theirs = dump / f"step{step}" / "inputs.safetensors"
        if not theirs.exists():
            continue
        h_theirs, base_theirs = read_header(theirs)
        for stream in ("video", "audio"):
            a, b = h_ours[f"step{step}.dit_{stream}"]["data_offsets"]
            c, d = h_theirs[stream]["data_offsets"]
            out[f"step{step}.{stream}"] = sha256_file(ours, base_ours + a, base_ours + b) == sha256_file(theirs, base_theirs + c, base_theirs + d)
    return out


# ---------------------------------------------------------------- inside ComfyUI: hooks

RUN = None


def grab(x):
    return x.detach().to("cpu", copy=True)


def write_safetensors(path, tensors):
    """Writes CPU tensors in order, one at a time (a block's tensors are gigabytes, so no second in-memory copy)."""
    names = {torch.float32: "F32", torch.float64: "F64", torch.bfloat16: "BF16", torch.int32: "I32", torch.int8: "I8",
             torch.uint8: "U8", torch.float16: "F16", torch.int64: "I64"}
    header, offset = {}, 0
    for name, t in tensors.items():
        size = t.numel() * t.element_size()
        header[name] = {"dtype": names[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for t in tensors.values():
            f.write(t.contiguous().reshape(-1).view(torch.uint8).numpy())


class BlockCapture:
    """Reads one DiT block call: norm outputs, the modulated inputs, the AdaLN tables, the linears' outputs, both gated residuals."""

    def __init__(self, block):
        self.block, self.t, self.h1 = block, {}, None
        self.chunks = {"qkv_out": [], "attn_out": [], "fc1_out": []}
        self.shifts, self.gates = 0, 0

    def __enter__(self):
        import comfy.ldm.minimax.model as model
        self.model, t = model, self.t
        self.saved = (model._mod_scale_shift, model._mod_gate)

        def scale_shift(h, shift, scale, segments):
            out = self.saved[0](h, shift, scale, segments)
            self.shifts += 1
            tag = "msa" if self.shifts == 1 else "mlp"
            t["h1" if tag == "msa" else "h2"] = grab(out)
            if tag == "msa":
                self.h1 = out
            t[f"shift_{tag}"], t[f"scale_{tag}"] = grab(shift), grab(scale)
            return out

        def gate(x, g, other, segments):
            self.gates += 1
            tag = "msa" if self.gates == 1 else "mlp"
            t[f"gate_{tag}"] = grab(g)
            if tag == "msa" and not self.chunks["qkv_out"]:
                # Lean attention multiplies the qkv weight in head groups and never calls the qkv layer, so the golden is the stock
                # layer run on the same h1 (it makes the same integer sums); the hook below records its output.
                self.block.attn.qkv_proj(self.h1)
            self.h1 = None
            t["attn_proj" if tag == "msa" else "mlp_out"] = grab(other)
            out = self.saved[1](x, g, other, segments)
            if tag == "msa":
                t["x1"] = grab(out)
            return out

        def collect(name):
            return lambda module, args, out: self.chunks[name].append(grab(out))

        def attn_in(module, args):
            self.chunks["attn_out"].append(grab(args[0]))

        model._mod_scale_shift, model._mod_gate = scale_shift, gate
        block = self.block
        # Hooks return None so they only read. The norm output is copied before the next op modulates it in place; the qkv output
        # before RoPE rewrites it in place. The MLP may run in row chunks, so fc1's output is collected per call.
        self.handles = [block.norm1.register_forward_hook(lambda m, a, o: t.__setitem__("norm1_out", grab(o))),
                        block.norm2.register_forward_hook(lambda m, a, o: t.__setitem__("norm2_out", grab(o))),
                        block.attn.qkv_proj.register_forward_hook(collect("qkv_out")),
                        block.attn.out_proj.register_forward_pre_hook(attn_in),
                        block.mlp.fc1.register_forward_hook(collect("fc1_out"))]
        return self

    def __exit__(self, *exc):
        self.model._mod_scale_shift, self.model._mod_gate = self.saved
        for handle in self.handles:
            handle.remove()

    def tensors(self, x_in, x_out):
        rows = x_in.shape[0]
        out = {"x_in": x_in, **self.t, "x_out": x_out}
        for name, chunks in self.chunks.items():
            out[name] = torch.cat(chunks) if chunks else torch.zeros(0)
        if (self.shifts, self.gates) != (2, 2) or any(out[n].shape[0] != rows for n in self.chunks):
            raise RuntimeError(f"block hooks fired {self.shifts}/{self.gates} times, rows {[out[n].shape[0] for n in self.chunks]} of {rows}")
        return out


def wrap(owner, name, around):
    original = getattr(owner, name)
    setattr(owner, name, around(original))
    return lambda: setattr(owner, name, original)


class Run:
    """One captured render: everything the hooks see, written out when the sampler returns."""

    def __init__(self, out_dir):
        self.dir, self.errors = Path(out_dir), []
        self.parts = self.dir / "parts"
        self.parts.mkdir(parents=True, exist_ok=True)
        self.step, self.once, self.undo = -1, {}, []
        self.steps, self.ops_top, self.ops_parts = {}, {}, {}
        self.cond = {}

    def guard(self, what, fn, *args):
        try:
            return fn(*args)
        except Exception as error:  # a recording failure must never change the render; it is written to capture-errors.json
            self.errors.append(f"{what}: {error!r}")
            traceback.print_exc()
            print(f"[capture] {what}: {error!r}", file=sys.stderr, flush=True)

    def put(self, name, tensor):
        self.steps[f"step{self.step}.{name}"] = tensor

    def put_top(self, name, tensor):
        if self.step in OPS_STEPS:
            self.ops_top[name] = tensor

    # -- the DiT

    def install(self):
        import comfy.ldm.minimax.model as dit
        cls = dit.MiniMaxH3Model
        run = self

        def preprocess(original):
            def call(model, text_states):
                store, handles = {}, []

                def watch(name, module):
                    handles.append(module.register_forward_hook(
                        lambda m, a, o: store.update({f"{name}.in": grab(a[0]), f"{name}.out": grab(o)})))
                watch("condition", model.condition_proj)
                for lin in LINEARS:
                    watch(f"refiner0.{lin}", _attr(model.token_refiner.blocks[0], lin))
                try:
                    out = original(model, text_states)
                finally:
                    for handle in handles:
                        handle.remove()
                run.guard("text", run.take_text, text_states, out, store)
                return out
            return call

        def first(name, original):
            def call(model, payload, device):
                out = original(model, payload, device)
                if name not in run.cond:
                    run.cond[name] = grab(out) if out is not None else None
                return out
            return call

        def forward(original):
            def call(model, x, timestep, context, transformer_options={}, minimax_payload=None, *args, **kwargs):
                run.step += 1
                run.guard("inputs", lambda: (run.put("dit_video", grab(x[0])), run.put("dit_audio", grab(x[1])), run.put("timestep", grab(timestep).float())))
                run.guard("payload", run.take_payload, model, minimax_payload, transformer_options)
                out = original(model, x, timestep, context, transformer_options, minimax_payload, *args, **kwargs)
                run.guard("ops", run.finish_step)
                return out
            return call

        def time_embedding(original):
            def call(model, unique_t, device, dtype):
                out = original(model, unique_t, device, dtype)
                run.guard("t_emb", run.take_time, unique_t, out)
                return out
            return call

        def embed(original):
            def call(model, *args, **kwargs):
                out = original(model, *args, **kwargs)
                run.guard("h", lambda: run.put_top("h", grab(out)))
                return out
            return call

        def final(original):
            def call(layer, *args, **kwargs):
                out = original(layer, *args, **kwargs)
                run.guard("final", lambda: (run.put_top("final_video", grab(out[0])), run.put_top("final_audio", grab(out[1]))))
                return out
            return call

        self.undo = [wrap(cls, "preprocess_text_embeds", preprocess), wrap(cls, "_cond_video_rows", lambda o: first("cond_video", o)),
                     wrap(cls, "_cond_audio_rows", lambda o: first("cond_audio", o)), wrap(cls, "_forward", forward),
                     wrap(cls, "_time_embedding", time_embedding), wrap(cls, "_embed_and_pack", embed),
                     wrap(dit.FinalLayer, "forward", final)]

    def uninstall(self):
        for undo in reversed(self.undo):
            undo()
        self.undo = []

    def take_text(self, text_states, refined, store):
        if "text" in self.once:
            return
        self.once["text"] = grab(text_states[0])
        self.once["refiner_out"] = grab(refined[0])
        self.once["refiner_parts"] = store

    def take_payload(self, model, payload, options):
        if "payload" not in self.once:
            self.once["payload"] = payload
            self.once["shifts"] = (float(options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video)),
                                   float(options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio)))

    def take_time(self, unique_t, t_emb):
        self.put("unique_t", torch.tensor(unique_t, dtype=torch.float64))
        self.put("t_emb", grab(t_emb).float())
        self.put_top("t_emb", grab(t_emb).float())

    def tap(self, i, blocks, previous):
        def run_block(args, extra):
            inner = previous or (lambda a, e: e["original_block"](a))
            if i == OPS_BLOCKS[0]:
                self.guard("mod_segments", self.take_modulation, args)
            if self.step not in OPS_STEPS:
                return inner(args, extra)
            x_in = grab(args["img"])
            with BlockCapture(blocks[i]) as cap:
                out = inner(args, extra)
            self.guard(f"block {i}", self.write_block, i, cap, x_in, grab(out["img"] if isinstance(out, dict) else out))
            return out
        return run_block

    def take_modulation(self, args):
        segments = [[int(a), int(b), int(row)] for a, b, row in args["mod_segments"]]
        self.put("mod_segments", torch.tensor(segments, dtype=torch.int32))
        self.put_top("rope_table", grab(args["rope_freqs"]))

    def write_block(self, i, cap, x_in, x_out):
        tensors = {f"block{i}.{k}": v for k, v in cap.tensors(x_in, x_out).items()}
        path = self.parts / f"ops-step{self.step}.block{i}.safetensors"
        write_safetensors(path, tensors)
        self.ops_parts.setdefault(self.step, []).append(path)

    def finish_step(self):
        if self.step not in OPS_STEPS:
            return
        try:
            self.merge_ops()
        finally:
            for part in self.ops_parts.pop(self.step, []) + [self.parts / f"ops-step{self.step}.top.safetensors"]:
                part.unlink(missing_ok=True)
            self.ops_top = {}

    def merge_ops(self):
        top = dict(self.ops_top, refiner_out=self.once["refiner_out"], condition_in=self.once["text"],
                   **{k: v for k, v in self.once["refiner_parts"].items() if k != "condition.in"})
        top["condition_out"] = self.once["refiner_parts"]["condition.out"]
        path = self.parts / f"ops-step{self.step}.top.safetensors"
        write_safetensors(path, top)
        merge_safetensors(self.ops_parts[self.step] + [path], self.dir / f"ops-step{self.step}.safetensors")

    # -- the sampler

    def sampler_wrapper(self, executor, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
        import comfy.k_diffusion.sampling as ks
        import comfy.utils
        shapes = model_wrap.inner_model.latent_shapes
        unpack = lambda t: [u[0] for u in comfy.utils.unpack_latents(grab(t), shapes)]
        pre = {"noise": unpack(noise), "clean": unpack(latent_image), "sigmas": grab(sigmas).float(),
               "mask": unpack(denoise_mask) if denoise_mask is not None else None,
               "sampler": executor.class_obj.sampler_function.__name__.removeprefix("sample_")}
        seen = {"x": [], "denoised": [], "x_in": [], "model": [], "noise": []}
        self.once["sampler"] = (pre, seen)

        # The callback is handed the flat packed latents; CFGGuider.sample made it the one that nests them for previews.
        def watch(step, x0, x, total):
            self.guard("callback", lambda: (seen["x"].append(unpack(x)), seen["denoised"].append(unpack(x0))))
            return callback(step, x0, x, total)

        original_sampler = ks.default_noise_sampler

        def recording_sampler(x, seed=None):
            draw = original_sampler(x, seed=seed)

            def noisy(sigma, sigma_next):
                out = draw(sigma, sigma_next)
                self.guard("step noise", lambda: seen["noise"].append(unpack(out)))
                return out
            return noisy

        ks.default_noise_sampler = recording_sampler
        try:
            samples = executor(model_wrap, sigmas, extra_args, watch, noise, latent_image, denoise_mask, disable_pbar)
        finally:
            ks.default_noise_sampler = original_sampler
            self.uninstall()
        self.guard("write", self.write_all, samples, shapes)
        return samples

    def predict_wrapper(self, executor, x, timestep, model_options, seed):
        out = executor(x, timestep, model_options, seed)
        seen = self.once["sampler"][1]
        import comfy.utils
        shapes = self.once["shapes"]
        self.guard("predict", lambda: (seen["x_in"].append([u[0] for u in comfy.utils.unpack_latents(grab(x), shapes)]),
                                       seen["model"].append([u[0] for u in comfy.utils.unpack_latents(grab(out), shapes)])))
        return out

    def write_all(self, samples, shapes):
        import comfy.utils
        pre, seen = self.once["sampler"]
        final = [u[0] for u in comfy.utils.unpack_latents(grab(samples), shapes)]
        count = len(seen["x"])
        for i in range(count):
            for stream, name in enumerate(("video", "audio")):
                self.steps[f"step{i}.x_{name}"] = seen["x"][i][stream]
                self.steps[f"step{i}.x_in_{name}"] = seen["x_in"][i][stream]
                self.steps[f"step{i}.model_{name}"] = seen["model"][i][stream]
                self.steps[f"step{i}.denoised_{name}"] = seen["denoised"][i][stream]
                self.steps[f"step{i}.next_{name}"] = (seen["x"][i + 1] if i + 1 < count else [final[0], final[1]])[stream]
        write_safetensors(self.dir / "steps.safetensors", self.steps)
        write_safetensors(self.dir / "request.safetensors", self.request(pre, seen, count))
        (self.dir / "capture-errors.json").write_text(json.dumps(self.errors, indent=1))
        self.parts.rmdir()

    def request(self, pre, seen, count):
        payload, layout = self.once["payload"], self.once["payload"]["layout"]
        video, audio = seen["x"][0]
        vt, vh, vw = video.shape[1:]
        refs, keys = payload.get("refs") or [], payload.get("keyframes") or []
        grids = {"ref_img": [(1 if r["kind"] == "image" else r["latent_t"], r["latent_h"] // 2, r["latent_w"] // 2)
                             for r in refs if r["kind"] in ("image", "video", "video_audio")],
                 "cond": [(k["latent"].shape[2], (vh + 1) // 2, (vw + 1) // 2) for k in keys if k.get("latent") is not None]}
        grids["video"] = [(vt, (vh + 1) // 2, (vw + 1) // 2)]
        segments = []
        for a, b, kind in layout.segments:
            grid = grids[kind].pop(0) if kind in grids else (0, 0, 0)
            if kind in grids and grid[0] * grid[1] * grid[2] != b - a:
                raise RuntimeError(f"segment {kind} has {b - a} rows, grid {grid}")
            segments.append([a, b, KINDS.index(kind), *grid])
        text_rows = layout.segments[0][1]
        tags = payload.get("text_token_tags")
        tags = tags.reshape(-1).to(torch.uint8) if tags is not None else torch.ones(text_rows, dtype=torch.uint8)
        scalar = lambda v, dtype=torch.float32: torch.tensor(v, dtype=dtype)
        masks = pre["mask"] or [torch.zeros(0), torch.zeros(0)]
        noises = seen["noise"]
        out = {"segments": torch.tensor(segments, dtype=torch.int32), "positions": layout.position_ids.double(), "tags": tags,
               "text": self.once["text"], "cond_video": self.cond.get("cond_video", torch.zeros(0, 96)),
               "cond_audio": self.cond.get("cond_audio", torch.zeros(0, 32)),
               "visual_aug": scalar(float(payload.get("visual_cond_noise_aug", 0.999))),
               "audio_aug": scalar(float(payload.get("audio_cond_noise_aug", 1.0))),
               "video": video, "video_t": scalar(vt, torch.int32), "video_h": scalar(vh, torch.int32), "video_w": scalar(vw, torch.int32),
               "audio": audio, "audio_t": scalar(audio.shape[-1], torch.int32), "audio_scale": scalar(float(payload.get("audio_scale", 1.0))),
               "noise_video": pre["noise"][0], "noise_audio": pre["noise"][1], "clean_video": pre["clean"][0], "clean_audio": pre["clean"][1],
               "mask_video": masks[0], "mask_audio": masks[1],
               "step_noise_video": torch.stack([n[0] for n in noises]), "step_noise_audio": torch.stack([n[1] for n in noises]),
               "sigmas": pre["sigmas"], "sampler": torch.tensor(list(pre["sampler"].encode()), dtype=torch.uint8),
               "shift_video": scalar(self.once["shifts"][0]), "shift_audio": scalar(self.once["shifts"][1])}
        return {k: v.contiguous() for k, v in out.items()}


def _attr(module, dotted):
    for part in dotted.split("."):
        module = getattr(module, part)
    return module


class LabCaptureModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "out_dir": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = "lab/engine"

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def run(self, model, out_dir):
        import comfy.patcher_extension as pe
        global RUN
        run = RUN = Run(out_dir)
        m = model.clone()
        blocks = m.get_model_object("diffusion_model").blocks
        patches = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for i in OPS_BLOCKS:
            m.set_model_patch_replace(run.tap(i, blocks, patches.get(("double_block", i))), "dit", "double_block", i)
        # The shapes of the packed latents are only known once the guider has set them, so the predict wrapper reads them lazily.
        m.add_wrapper_with_key(pe.WrappersMP.SAMPLER_SAMPLE, "lab_capture",
                               lambda executor, model_wrap, *a: (run.once.__setitem__("shapes", model_wrap.inner_model.latent_shapes),
                                                                 run.sampler_wrapper(executor, model_wrap, *a))[1])
        m.add_wrapper_with_key(pe.WrappersMP.PREDICT_NOISE, "lab_capture", run.predict_wrapper)
        run.install()
        return (m,)


class LabCaptureWeights:
    """Merged weights of blocks 0 and 49, refiner block 0 and condition_proj for one LoRA list, as the render holds them."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "set_name": ("STRING", {"default": "none"}), "out_dir": ("STRING", {"default": ""})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "lab/engine"

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def run(self, model, set_name, out_dir):
        import comfy.model_management as mm
        import comfy.ops
        import nodes
        # The same loader call the graph's two LoRA nodes make (the slider's node has no CLIP, so no CLIP strength), in list order,
        # because every patch is rounded to BF16 and the order changes the bytes.
        m = model
        for lora, strength in SETS[set_name]:
            m = nodes.LoraLoader().load_lora(m, None, lora, strength, 0.0)[0]
        mm.load_models_gpu([m])
        device = mm.get_torch_device()
        dit = m.get_model_object("diffusion_model")
        tensors = {}

        def fetch(prefix, module):
            # The call the render itself makes for a linear: patches applied, requantized with the layer's own seed.
            with comfy.ops.CastBiasWeightContext(module, None, dtype=module.weight.dtype, device=device, bias_dtype=torch.bfloat16,
                                                 offloadable=True, compute_dtype=torch.bfloat16, want_requant=True) as (weight, bias):
                if hasattr(weight, "_qdata"):
                    tensors[f"{set_name}/{prefix}.weight"] = grab(weight._qdata)
                    tensors[f"{set_name}/{prefix}.weight_scale"] = grab(weight._params.scale)
                else:
                    tensors[f"{set_name}/{prefix}.weight"] = grab(weight)
                    if bias is not None:
                        tensors[f"{set_name}/{prefix}.bias"] = grab(bias)
        for b in WEIGHT_BLOCKS:
            for lin in LINEARS:
                fetch(f"blocks.{b}.{lin}", _attr(dit.blocks[b], lin))
        for lin in LINEARS:
            fetch(f"token_refiner.blocks.0.{lin}", _attr(dit.token_refiner.blocks[0], lin))
        fetch("condition_proj", dit.condition_proj)
        path = Path(out_dir) / "parts" / f"weights.{set_name}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_safetensors(path, tensors)
        mm.unload_all_models()
        return ()


NODE_CLASS_MAPPINGS = {"LabCaptureModel": LabCaptureModel, "LabCaptureWeights": LabCaptureWeights}
NODE_DISPLAY_NAME_MAPPINGS = {"LabCaptureModel": "lab · capture the render", "LabCaptureWeights": "lab · capture merged weights"}


# ---------------------------------------------------------------- the hold: our own server, one render, the weights, stop

def run_hold(out, graph):
    import asyncio
    sys.path[:0] = [str(REPO / "eval"), str(REPO / "tools" / "profile")]
    import hold
    import render as rr
    port = int(os.environ.get("H3_PORT", "8193"))
    server = f"127.0.0.1:{port}"
    comfy = Path(os.environ.get("H3_COMFY", hold.COMFY))
    inputs = Path(os.environ.get("H3_INPUT", DATA / "S1-01" / "input"))
    out.mkdir(parents=True, exist_ok=True)
    # The shared reference server must be idle; its models are freed so our own server has the whole card.
    try:
        queue = json.load(urllib.request.urlopen("http://127.0.0.1:8188/queue", timeout=3))
        if queue["queue_running"] or queue["queue_pending"]:
            raise SystemExit("the reference server's queue is not empty")
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8188/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                                      {"Content-Type": "application/json"}), timeout=30).read()
    except OSError:
        pass
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if apps:
        raise SystemExit(f"card is in use: {apps}")
    # ComfyUI imports every .py in a custom-nodes folder, and this file's folder holds other tools, so it gets a folder of its own.
    node_dir = DATA / "p01" / "nodes"
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "capture.py").unlink(missing_ok=True)
    (node_dir / "capture.py").symlink_to(Path(__file__).resolve())
    nodes = DATA / "p01" / "extra_paths.yaml"
    nodes.write_text(f"h3capture:\n  custom_nodes: |\n    {REPO / 'comfy' / 'lab'}\n    {node_dir}\n")
    env = dict(os.environ, TMPDIR=str(DATA / "tmp"), PYTHONUNBUFFERED="1")
    cmd = [str(comfy / ".venv/bin/python"), "main.py", "--use-sage-attention", "--reserve-vram", "0.5", "--enable-triton-backend",
           "--port", str(port), "--listen", "127.0.0.1", "--dont-print-server", "--disable-auto-launch",
           "--input-directory", str(inputs), "--output-directory", str(out / "outputs"),
           "--temp-directory", str(DATA / "tmp" / "comfy-temp"), "--extra-model-paths-config", str(nodes)]
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw.instant,temperature.gpu,memory.used", "--format=csv,noheader,nounits",
                            "-lms", "500"], stdout=open(out / "smi.csv", "w"))
    proc = subprocess.Popen(cmd, cwd=comfy, env=env, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        print(f"server up after {hold.wait_ready(server, proc):.0f} s", flush=True)
        api = json.load(open(REPO / "eval" / "workflow-api" / f"{graph}.json"))
        api["910"] = {"class_type": "LabCaptureModel", "_meta": {"title": "lab capture"}, "inputs": {"model": [rr.MODEL_SWITCH, 0], "out_dir": str(out)}}
        api[rr.GUIDER]["inputs"]["model"] = ["910", 0]
        api[rr.DUMP_LATENT] = {"class_type": "LabDumpLatent", "_meta": {"title": "lab dump latent"},
                               "inputs": {"latent": [rr.LATENT_SWITCH, 0], "path": str(out / "final_latent.safetensors")}}
        api[rr.SEPARATE]["inputs"]["av_latent"] = [rr.DUMP_LATENT, 0]
        events = str(out / "events.jsonl")
        res = asyncio.run(rr.render(server, api, events, "capture"))
        json.dump(res, open(out / "render.json", "w"), indent=1)
        print(f"render: wall {res['wall_s']:.1f} s", flush=True)
        # One prompt per LoRA set: a set that fails is reported and the others still land, and the render above is already safe on disk.
        for name in SETS:
            graph = {"1": {"class_type": "UNETLoader", "_meta": {"title": "m"}, "inputs": api["2"]["inputs"]},
                     "2": {"class_type": "MiniMaxChunkFeedForward", "_meta": {"title": "m"}, "inputs": {**api["3"]["inputs"], "model": ["1", 0]}},
                     "3": {"class_type": "LabCaptureWeights", "_meta": {"title": name}, "inputs": {"model": ["2", 0], "set_name": name, "out_dir": str(out)}}}
            try:
                res = asyncio.run(rr.render(server, graph, events, f"weights-{name}"))
                print(f"weights {name}: wall {res['wall_s']:.1f} s", flush=True)
            except RuntimeError as error:
                print(f"weights {name}: FAILED {str(error)[:1500]}", flush=True)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        smi.send_signal(signal.SIGINT)
        smi.wait()
    parts = out / "parts"
    done = [parts / f"weights.{name}.safetensors" for name in SETS if (parts / f"weights.{name}.safetensors").exists()]
    merge_safetensors(done, out / "weights.safetensors")
    for part in done:
        part.unlink()
    parts.rmdir()
    link = DATA / "capture" / out.name
    if not link.exists() and out.parent != link.parent:
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(os.path.relpath(out, link.parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--clip", default="crush")
    ap.add_argument("--size", choices=SIZE_TAGS, default="0.5")
    a = ap.parse_args()
    if (a.manifest or a.check) and a.reference is None:
        ap.error("--reference FILE: this GPU's undumped render's final_latent.safetensors")
    if a.run:
        run_hold(a.run, f"{a.clip}-{SIZE_TAGS[a.size]}mp")
    elif a.manifest:
        write_manifest(a.manifest, a.reference, a.dump)
    elif a.check:
        problems = check(a.check, a.reference)
        for p in problems:
            print("FAIL", p)
        if (a.check / "steps.safetensors").exists():
            print("input parity with the reference's dump (bf16):", input_parity(a.check, a.dump))
        print("capture check:", "FAILED" if problems else "ok")
        sys.exit(1 if problems else 0)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
