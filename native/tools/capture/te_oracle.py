"""FP32 text-encoder oracle: the "true" LM layers, 50-layer chain and vision tower the engine's encoder is judged against (L1 layer / final / vision bars of docs/text_encoder.md).

  <ComfyUI python> te_oracle.py [--cases crush-05mp crush-092mp] [--device cuda]      write oracles + reference-errors.json + oracle-manifest.json
  <ComfyUI python> te_oracle.py --check                                                re-read the outputs: files, hashes, shapes, errors recomputed

Inputs: R3-CAP's dumps ($H3_DATA/r3cap/<case>/text.safetensors) and the INT8 ConvRot checkpoint. Written as plain torch, no ComfyUI model classes:
  layer<L>.oracle    layer L (L in 0, 1, 48, 49) run from the dumped lm.layer<L>.in            (teacher-forced: what the L1 layer bar is)
  final.oracle       all 50 layers from lm.embeds, DeepStack added after layers 0-2             (what the final bar is)
  vision<k>.{merged,deepstack<j>}.oracle   the vision tower on vision<k>.pixels                 (reported, the reference tower is FP32 itself)
  positions          the MRoPE positions, equal to the reference function's
Math: dequantized weights (code x row scale, each 256-wide group rotated back by the Hadamard in FP64), FP32 activations and GEMMs (TF32 off),
exact causal GQA attention with FP64 scores, softmax and accumulation, positions and angles in FP64.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HOME = Path.home()
DATA = Path(os.environ.get("H3_DATA", HOME / "tela-data"))
COMFY = Path(os.environ.get("H3_COMFY", HOME / "ComfyUI"))
CHECKPOINT = COMFY / "models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results/R3-TE"
ORACLES = DATA / "R3-TE/oracle"

CASES = ("crush-05mp", "crush-092mp")
LAYERS = (0, 1, 48, 49)
HIDDEN, DEPTH, HEADS, KV_HEADS, HEAD_DIM, EPS, THETA, MROPE = 5120, 50, 64, 8, 128, 1e-6, 5e6, (24, 20, 20)
GROUP = 256
V_DIM, V_HEADS, V_DEPTH, V_EPS, V_THETA, V_GRID, DEEPSTACK_AT = 1152, 16, 27, 1e-6, 1e4, 48, (8, 16, 24)
LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

# ---------------------------------------------------------------- measures


def rel_l2(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def errors(ref, oracle, vision_rows):
    # The reference's rel L2 to the oracle over all rows and over each row group (vision rows, text rows), plus the median and 99th percentile of the per-row distance so one outlier row cannot hide behind the total.
    out = {}
    for name, rows in (("all", slice(None)), ("vision", vision_rows), ("text", ~vision_rows)):
        a, b = ref[rows].double(), oracle[rows].double()
        per_row = (a - b).norm(dim=-1) / b.norm(dim=-1)
        out[name] = {"rel_l2": rel_l2(a, b), "row_median": per_row.median().item(), "row_p99": per_row.quantile(0.99).item(), "rows": int(a.shape[0])}
    return out


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- weights


def hadamard(device):
    # ConvRot's rotation of one 256-wide group: the 4th Kronecker power of H4, normalized, regular, orthogonal and symmetric (comfy-kitchen's _build_hadamard).
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return (h / 16).to(device)


def dequantize(ckpt, name, device, rotate_back=True):
    # The INT8 rows store W rotated per 256-wide group of K (W_stored = W H^T), and the run-time activations are rotated the same way. The oracle feeds unrotated activations, so it rotates the dequantized rows back: W = W_stored H, in FP64 so the rotation adds no error of its own.
    w = ckpt.get_tensor(name + ".weight").to(device).double() * ckpt.get_tensor(name + ".weight_scale").to(device).double()
    if rotate_back:
        n, k = w.shape
        w = (w.view(n, k // GROUP, GROUP) @ hadamard(device)).view(n, k)
    return w.float()


def load_layer(ckpt, index, device, rotate_back=True):
    prefix = f"model.layers.{index}."
    weights = {name: dequantize(ckpt, prefix + name, device, rotate_back) for name in LINEARS}
    for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
        weights[name] = ckpt.get_tensor(prefix + name + ".weight").to(device).float()
    return weights


# ---------------------------------------------------------------- the LM layer


def rms(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def mrope_tables(positions):
    # Interleaved MRoPE (Qwen3-VL): every frequency takes the T position, except dims 1, 4, 7 ... below 60 that take H and dims 2, 5, 8 ... below 60 that take W. The two halves repeat, so [rows, 128] cos and sin. Angles in FP64: positions reach thousands and an FP32 argument loses 1e-4 rad.
    inv = 1.0 / THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64, device=positions.device) / HEAD_DIM)
    freqs = positions.double()[:, :, None] * inv
    mixed = freqs[0].clone()
    for axis in (1, 2):
        mixed[:, axis:MROPE[axis] * 3:3] = freqs[axis][:, axis:MROPE[axis] * 3:3]
    emb = torch.cat((mixed, mixed), dim=-1)
    return emb.cos().float(), emb.sin().float()


def rope(x, cos, sin):
    # x [rows, heads, d]; split-half rotation: (a, b) -> (a cos - b sin, b cos + a sin), the same as comfy-kitchen's apply_rope_split_half.
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    c, s = cos[:, None, :half], sin[:, None, :half]
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def attend(q, k, v, causal, chunk=256):
    # Exact attention: scores, softmax and the weighted sum all in FP64, one block of query rows at a time so the score block stays a few hundred MB. GQA: q head h reads kv head h // (heads / kv heads). Causal blocks only read the keys up to their own last row.
    rows, q_heads, d = q.shape
    kv_heads = k.shape[1]
    q = q.double().view(rows, kv_heads, q_heads // kv_heads, d)
    k, v = k.double(), v.double()
    out = torch.empty(rows, q_heads * d, dtype=torch.float32, device=q.device)
    for begin in range(0, rows, chunk):
        end = min(begin + chunk, rows)
        keys = end if causal else rows
        scores = torch.einsum("qvgd,kvd->vgqk", q[begin:end], k[:keys]) / d ** 0.5
        if causal:
            blocked = torch.arange(keys, device=q.device)[None, :] > torch.arange(begin, end, device=q.device)[:, None]
            scores = scores.masked_fill(blocked, float("-inf"))
        mixed = torch.einsum("vgqk,kvd->qvgd", scores.softmax(-1), v[:keys])
        out[begin:end] = mixed.reshape(end - begin, q_heads * d).float()
    return out


def layer(x, w, cos, sin):
    rows = x.shape[0]
    h = rms(x, w["input_layernorm"])
    q = (h @ w["self_attn.q_proj"].T).view(rows, HEADS, HEAD_DIM)
    k = (h @ w["self_attn.k_proj"].T).view(rows, KV_HEADS, HEAD_DIM)
    v = (h @ w["self_attn.v_proj"].T).view(rows, KV_HEADS, HEAD_DIM)
    q = rope(rms(q, w["self_attn.q_norm"]), cos, sin)
    k = rope(rms(k, w["self_attn.k_norm"]), cos, sin)
    x = x + attend(q, k, v, causal=True) @ w["self_attn.o_proj"].T
    h = rms(x, w["post_attention_layernorm"])
    mlp = torch.empty_like(x)
    for begin in range(0, rows, 4096):
        block = h[begin:begin + 4096]
        mlp[begin:begin + 4096] = (F.silu(block @ w["mlp.gate_proj"].T) * (block @ w["mlp.up_proj"].T)) @ w["mlp.down_proj"].T
    return x + mlp


# ---------------------------------------------------------------- positions


def picture_runs(input_ids):
    # The dump marks every picture row with input id -1; each run of -1 is one picture span (first row, rows).
    runs, begin = [], None
    for i, value in enumerate(input_ids.tolist() + [0]):
        if value == -1 and begin is None:
            begin = i
        elif value != -1 and begin is not None:
            runs.append((begin, i - begin))
            begin = None
    return runs


def mrope_positions(rows, runs, grids):
    # Text rows count up one by one. A picture span starts at the running count p: its T position is p, its H and W positions are p + merged row and p + merged column; the text after it resumes at p + max(merged rows, merged columns).
    positions = torch.zeros(3, rows, dtype=torch.int64)
    cursor, row = 0, 0
    for (begin, count), grid in zip(runs, grids):
        positions[:, row:begin] = torch.arange(cursor, cursor + begin - row)
        cursor += begin - row
        merged_h, merged_w = int(grid[0, 1]) // 2, int(grid[0, 2]) // 2
        assert count == merged_h * merged_w, (count, merged_h, merged_w)
        index = torch.arange(count)
        positions[0, begin:begin + count] = cursor
        positions[1, begin:begin + count] = cursor + index // merged_w
        positions[2, begin:begin + count] = cursor + index % merged_w
        cursor += max(merged_h, merged_w)
        row = begin + count
    positions[:, row:] = torch.arange(cursor, cursor + rows - row)
    return positions


def reference_positions(rows, runs, grids):
    # ComfyUI's own function on embeds_info rebuilt from the dump; the only place the oracle imports ComfyUI.
    # ComfyUI parses sys.argv when imported; --cpu keeps its model manager off the GPU.
    sys.path.insert(0, str(COMFY))
    import comfy.options
    comfy.options.enable_args_parsing()
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
    sys.argv = argv
    info = [{"type": "image", "index": begin, "size": count, "extra": {"grid": grid}} for (begin, count), grid in zip(runs, grids)]
    return qwen2vl_mrope_position_ids(info, rows, "cpu").to(torch.int64)


# ---------------------------------------------------------------- the vision tower


def layer_norm(x, name, weights, eps=V_EPS):
    return F.layer_norm(x, (x.shape[-1],), weights[name + ".weight"], weights[name + ".bias"], eps)


def vision_position_embedding(table, grid_h, grid_w):
    # The bilinear interpolation of the 48 x 48 table onto the picture's patch grid, in FP64 (the reference builds it from FP32 indices and weights), then permuted into the patches' merge order (2 x 2 blocks).
    def axis(count):
        idx = torch.linspace(0, V_GRID - 1, count, dtype=torch.float64, device=table.device)
        low = idx.floor().long()
        return low, (low + 1).clamp(max=V_GRID - 1), idx - low
    (h0, h1, dh), (w0, w1, dw) = axis(grid_h), axis(grid_w)
    corner = lambda hi, wi, weight: table[(hi[:, None] * V_GRID + wi[None, :]).flatten()] * weight.flatten()[:, None]
    pos = (corner(h0, w0, (1 - dh)[:, None] * (1 - dw)[None]) + corner(h0, w1, (1 - dh)[:, None] * dw[None])
           + corner(h1, w0, dh[:, None] * (1 - dw)[None]) + corner(h1, w1, dh[:, None] * dw[None]))
    return pos.view(grid_h // 2, 2, grid_w // 2, 2, -1).permute(0, 2, 1, 3, 4).reshape(grid_h * grid_w, -1)


def vision_rope_tables(grid_h, grid_w, device):
    # 2D RoPE: the first half of the 72 dims rotates by the patch's row, the second half by its column (18 frequencies each, theta 1e4), rows and columns listed in the 2 x 2 merge order.
    inv = 1.0 / V_THETA ** (torch.arange(0, V_DIM // V_HEADS // 2, 2, dtype=torch.float64, device=device) / (V_DIM // V_HEADS // 2))
    rows = (torch.arange(grid_h // 2, device=device)[:, None, None, None] * 2 + torch.arange(2, device=device)[None, None, :, None]).expand(grid_h // 2, grid_w // 2, 2, 2).reshape(-1)
    cols = (torch.arange(grid_w // 2, device=device)[None, :, None, None] * 2 + torch.arange(2, device=device)[None, None, None, :]).expand(grid_h // 2, grid_w // 2, 2, 2).reshape(-1)
    freqs = torch.cat((rows[:, None] * inv, cols[:, None] * inv), dim=-1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().float(), emb.sin().float()


def vision_tower(ckpt, pixels, grid, device):
    w = {name[len("visual."):]: ckpt.get_tensor(name).to(device) for name in ckpt.keys() if name.startswith("visual.")}
    for name in w:
        w[name] = w[name].float()
    grid_h, grid_w = int(grid[0, 1]), int(grid[0, 2])
    x = pixels.to(device).float() @ w["patch_embed.proj.weight"].view(V_DIM, -1).T + w["patch_embed.proj.bias"]
    x = x + vision_position_embedding(w["pos_embed.weight"].double(), grid_h, grid_w).float()
    cos, sin = vision_rope_tables(grid_h, grid_w, device)
    merge_dim = V_DIM * 4
    deepstack = []
    for i in range(V_DEPTH):
        p = f"blocks.{i}."
        h = layer_norm(x, p + "norm1", w)
        q, k, v = (h @ w[p + "attn.qkv.weight"].T + w[p + "attn.qkv.bias"]).view(x.shape[0], 3, V_HEADS, -1).unbind(1)
        attn = attend(rope(q, cos, sin), rope(k, cos, sin), v, causal=False)
        x = x + attn @ w[p + "attn.proj.weight"].T + w[p + "attn.proj.bias"]
        h = layer_norm(x, p + "norm2", w)
        x = x + F.gelu(h @ w[p + "mlp.linear_fc1.weight"].T + w[p + "mlp.linear_fc1.bias"], approximate="tanh") @ w[p + "mlp.linear_fc2.weight"].T + w[p + "mlp.linear_fc2.bias"]
        if i in DEEPSTACK_AT:
            m = f"deepstack_merger_list.{DEEPSTACK_AT.index(i)}."
            h = F.layer_norm(x.view(-1, merge_dim), (merge_dim,), w[m + "norm.weight"], w[m + "norm.bias"], V_EPS)
            deepstack.append(F.gelu(h @ w[m + "linear_fc1.weight"].T + w[m + "linear_fc1.bias"]) @ w[m + "linear_fc2.weight"].T + w[m + "linear_fc2.bias"])
    h = layer_norm(x, "merger.norm", w).view(-1, merge_dim)
    merged = F.gelu(h @ w["merger.linear_fc1.weight"].T + w["merger.linear_fc1.bias"]) @ w["merger.linear_fc2.weight"].T + w["merger.linear_fc2.bias"]
    return merged, deepstack


# ---------------------------------------------------------------- the run


def read_dump(case, device):
    path = DATA / "r3cap" / case / "text.safetensors"
    with safe_open(str(path), "pt", device="cpu") as f:
        return {name: f.get_tensor(name) for name in f.keys() if not name.startswith(("pic", "vision"))}, path


def read_vision(case, k):
    with safe_open(str(DATA / "r3cap" / case / "text.safetensors"), "pt", device="cpu") as f:
        return {name.split(".", 1)[1]: f.get_tensor(name) for name in f.keys() if name.startswith(f"vision{k}.")}


def prepare_case(case, device):
    dump, _ = read_dump(case, device)
    rows = dump["lm.embeds"].shape[0]
    mask = dump["lm.visual_pos_mask"].bool()
    runs = picture_runs(dump["lm.input_ids"])
    assert [list(r) for r in runs] == dump["lm.image_spans"].tolist(), "picture runs differ from lm.image_spans"
    grids = [read_vision(case, k)["grid_thw"] for k in range(len(runs))]
    mine = mrope_positions(rows, runs, grids)
    theirs = reference_positions(rows, runs, grids)
    assert torch.equal(mine, theirs), "positions differ from the reference function"
    assert torch.equal(mine, dump["lm.position_ids"]), "positions differ from the dump"
    cos, sin = mrope_tables(dump["lm.position_ids"].to(device))
    deepstack = [dump[f"lm.deepstack{j}"].to(device) for j in range(3)]
    print(f"{case}: {rows} rows ({int(mask.sum())} vision), positions equal to the reference function and the dump", flush=True)
    return {"dump": dump, "rows": rows, "mask": mask, "runs": runs, "grids": grids, "positions": dump["lm.position_ids"], "cos": cos, "sin": sin, "deepstack": deepstack}


def run_layers(ckpt, cases, device, max_layers, results, tensors):
    state = {c: {"oracle": cases[c]["dump"]["lm.embeds"].to(device), "nods": cases[c]["dump"]["lm.embeds"].to(device)} for c in cases}
    for c in cases:
        results[c] |= {"layer": {}, "cumulative": {}}
        embeds, first = cases[c]["dump"]["lm.embeds"], cases[c]["dump"]["lm.layer0.in"]
        assert torch.equal(embeds, first), f"{c}: lm.layer0.in is not lm.embeds"
    started = time.time()
    for i in range(max_layers):
        w = load_layer(ckpt, i, device)
        for c, case in cases.items():
            dump, mask = case["dump"], case["mask"]
            cos, sin, vis = case["cos"], case["sin"], mask.to(device)
            for variant in ("oracle", "nods"):
                state[c][variant] = layer(state[c][variant], w, cos, sin)
            if i in LAYERS:
                reference = dump[f"lm.layer{i}.out"]
                out = layer(dump[f"lm.layer{i}.in"].to(device), w, cos, sin)
                tensors[c][f"layer{i}.oracle"] = out.cpu()
                results[c]["layer"][str(i)] = errors(reference.to(device), out, vis)
                results[c]["cumulative"][str(i)] = errors(reference.to(device), state[c]["oracle"], vis)
            if i < 3:
                state[c]["oracle"][vis] += case["deepstack"][i]
        if i == 0:
            results["breaks"] = {}
            bad = load_layer(ckpt, 0, device, rotate_back=False)
            for c, case in cases.items():
                out = layer(case["dump"]["lm.layer0.in"].to(device), bad, case["cos"], case["sin"])
                results["breaks"][c] = {"layer0_without_unrotation": errors(case["dump"]["lm.layer0.out"].to(device), out, case["mask"].to(device))}
            del bad
        print(f"layer {i} done, {time.time() - started:.1f} s", flush=True)
    return state


def run_final(cases, state, results, tensors, device):
    for c, case in cases.items():
        vis = case["mask"].to(device)
        states = case["dump"]["Prompt.states"].to(device)
        tensors[c]["final.oracle"] = state[c]["oracle"].cpu()
        results[c]["final"] = errors(states, state[c]["oracle"], vis)
        results["breaks"][c]["final_without_deepstack"] = {
            "reference_vs_broken_oracle": errors(states, state[c]["nods"], vis),
            "broken_oracle_vs_oracle": errors(state[c]["nods"], state[c]["oracle"], vis)}
        # The dump's Prompt.states are the layer-49 output rounded to BF16: a check that the dump's own files agree, not part of the bars.
        results[c]["states_vs_layer49_out"] = rel_l2(states.cpu(), case["dump"]["lm.layer49.out"])


def run_vision(ckpt, cases, device, results, tensors):
    for c, case in cases.items():
        results[c]["vision"] = {}
        ref_all, orc_all = [], []
        for k in range(len(case["runs"])):
            data = read_vision(c, k)
            merged, deepstack = vision_tower(ckpt, data["pixels"], data["grid_thw"], device)
            entry = {"merged": rel_l2(data["merged"].to(device), merged)}
            tensors[c][f"vision{k}.merged.oracle"] = merged.cpu()
            ref_all.append(data["merged"].to(device).flatten()); orc_all.append(merged.flatten())
            for j, feature in enumerate(deepstack):
                entry[f"deepstack{j}"] = rel_l2(data[f"deepstack{j}"].to(device), feature)
                tensors[c][f"vision{k}.deepstack{j}.oracle"] = feature.cpu()
                ref_all.append(data[f"deepstack{j}"].to(device).flatten()); orc_all.append(feature.flatten())
            results[c]["vision"][f"vision{k}"] = entry
            print(f"{c} vision{k}: " + " ".join(f"{n} {v:.2e}" for n, v in entry.items()), flush=True)
        results[c]["vision_total"] = rel_l2(torch.cat(ref_all), torch.cat(orc_all))
        # The LM input check: the dump's lm.embeds vision rows and lm.deepstack are the towers' merged and DeepStack outputs concatenated in picture order.
        vis = case["mask"]
        merged_all = torch.cat([read_vision(c, k)["merged"] for k in range(len(case["runs"]))])
        assert torch.equal(case["dump"]["lm.embeds"][vis], merged_all), "lm.embeds vision rows are not the towers' merged rows"


def write(cases, results, tensors, device, checkpoint_sha):
    ORACLES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": {"path": CHECKPOINT.name, "bytes": CHECKPOINT.stat().st_size, "sha256": checkpoint_sha}, "files": {}}
    for c, case in cases.items():
        tensors[c]["positions"] = case["positions"]
        path = ORACLES / f"{c}.safetensors"
        save_file({n: t.contiguous() for n, t in tensors[c].items()}, str(path))
        _, dump_path = read_dump(c, device)
        manifest["files"][c] = {"path": str(path.relative_to(DATA)), "sha256": sha256_file(path), "bytes": path.stat().st_size,
                                "tensors": {n: [str(t.dtype), list(t.shape)] for n, t in tensors[c].items()},
                                "dump": {"path": str(dump_path.relative_to(DATA)), "sha256": sha256_file(dump_path)}}
    results["meta"] = {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "torch": torch.__version__, "python": platform.python_version(),
                       "tf32": False, "attention": "fp64 scores/softmax/accumulate", "hadamard": "fp64", "date": time.strftime("%Y-%m-%d %H:%M"),
                       "definition": "rel_l2 = ||reference - oracle|| / ||oracle||, per row group; row_median and row_p99 are over per-row distances"}
    (RESULTS / "reference-errors-detail.json").write_text(json.dumps(results, indent=1))
    # The bar file R3-TE reads: per case, per test, the reference's rel L2 to the oracle over all rows, the vision rows and the text rows. The vision tower has no text rows: its number is over every picture's merged and DeepStack features.
    flat = {}
    for c in cases:
        r = results[c]
        flat[c] = {f"layer{i}": {g: r["layer"][str(i)][g]["rel_l2"] for g in ("all", "vision", "text")} for i in LAYERS}
        flat[c]["final"] = {g: r["final"][g]["rel_l2"] for g in ("all", "vision", "text")}
        flat[c]["vision"] = {"all": r["vision_total"], "vision": r["vision_total"], "text": None}
    (RESULTS / "reference-errors.json").write_text(json.dumps(flat, indent=1))
    (RESULTS / "oracle-manifest.json").write_text(json.dumps(manifest, indent=1))


def check():
    # Re-reads what the run wrote: every file's hash, the shape of every tensor against the dump, finite values, and the reference's errors recomputed from the saved oracles against the JSON.
    manifest = json.loads((RESULTS / "oracle-manifest.json").read_text())
    results = json.loads((RESULTS / "reference-errors-detail.json").read_text())
    problems = []
    for c, entry in manifest["files"].items():
        path = DATA / entry["path"]
        if sha256_file(path) != entry["sha256"]:
            problems.append(f"{c}: sha256 of {path.name} differs from the manifest")
        if sha256_file(DATA / entry["dump"]["path"]) != entry["dump"]["sha256"]:
            problems.append(f"{c}: the dump changed since the oracle was written")
        dump, _ = read_dump(c, "cpu")
        rows, mask = dump["lm.embeds"].shape[0], dump["lm.visual_pos_mask"].bool()
        with safe_open(str(path), "pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if [str(t.dtype), list(t.shape)] != entry["tensors"][name]:
                    problems.append(f"{c}: {name} is {t.dtype}{list(t.shape)}, manifest says {entry['tensors'][name]}")
                if t.is_floating_point() and not torch.isfinite(t).all():
                    problems.append(f"{c}: {name} has non-finite values")
                if name.endswith(".oracle") and (name.startswith(("layer", "final"))) and list(t.shape) != [rows, HIDDEN]:
                    problems.append(f"{c}: {name} shape {list(t.shape)} is not [{rows}, {HIDDEN}]")
                if name == "positions" and not torch.equal(t, dump["lm.position_ids"]):
                    problems.append(f"{c}: positions differ from the dump")
                reference = {"final.oracle": "Prompt.states"}.get(name, "lm." + name.replace(".oracle", ".out") if name.startswith("layer") else None)
                if reference:
                    recomputed = errors(dump[reference], t, mask)["all"]["rel_l2"]
                    saved = (results[c]["final"] if name == "final.oracle" else results[c]["layer"][name[5:name.index(".")]])["all"]["rel_l2"]
                    if abs(recomputed - saved) > 1e-6 * max(1.0, saved):
                        problems.append(f"{c}: {name} error {recomputed:.8f} differs from the saved {saved:.8f}")
    for p in problems:
        print("FAIL", p)
    print("check:", "FAILED" if problems else "ok", f"({sum(len(e['tensors']) for e in manifest['files'].values())} tensors)")
    sys.exit(1 if problems else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--parts", nargs="+", default=["layers", "vision"], choices=["layers", "vision"])
    ap.add_argument("--max-layers", type=int, default=DEPTH, help="stop the layer pass early (a smoke test): writes nothing")
    ap.add_argument("--checkpoint-sha256", default=None, help="the checkpoint's hash, computed once on the CPU")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = {c: prepare_case(c, a.device) for c in a.cases}
    results, tensors = {c: {"positions": "equal to the reference function and the dump"} for c in cases}, {c: {} for c in cases}
    with safe_open(str(CHECKPOINT), "pt", device="cpu") as ckpt:
        if "layers" in a.parts:
            state = run_layers(ckpt, cases, a.device, a.max_layers, results, tensors)
            if a.max_layers == DEPTH:
                run_final(cases, state, results, tensors, a.device)
        if "vision" in a.parts:
            run_vision(ckpt, cases, a.device, results, tensors)
    if a.max_layers != DEPTH or set(a.parts) != {"layers", "vision"} or set(a.cases) != set(CASES):
        print(json.dumps(results, indent=1))
        return
    write(cases, results, tensors, a.device, a.checkpoint_sha256)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
