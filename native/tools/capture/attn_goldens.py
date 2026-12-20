# Attention goldens: the FP64 oracle's answers and every reference kernel's outputs and errors, on S1-01's dumps and on
# stress inputs. Run with the ComfyUI venv python, one stage at a time:
#   cases    CPU   the small file the C++ oracle test reads (torch FP64 SDPA is its truth)
#   oracle   CPU   FP64 attention on sampled query rows of every dumped case and stress input
#   refs     GPU   re-run Lean's Sage / Spark / all-exact Spark / comfy-kitchen on the same tensors, save outputs, errors
#   hashes   CPU   sha256 manifest of every golden file
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.attention import SDPBackend, sdpa_kernel

H3_DATA = os.environ.get("H3_DATA", ".")
DUMPS = os.path.join(H3_DATA, "S1-01/h5-dumps/crush05-dump/dump")
MANIFEST = os.path.join(H3_DATA, "S1-01/published/dumps.json")
DATA = os.path.join(H3_DATA, "pattn1/goldens")
SPARK = os.environ.get("H3_SPARK", os.path.expanduser("~/ComfyUI/custom_nodes/ComfyUI-Spark-H3"))
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../results/S1-03")

HEADS, DIM, CHUNK = 56, 128, 8
SCALE = DIM ** -0.5
BLOCKS = (0, 1, 24, 49)
# The dumps hold q, k, v only at steps 0 (dense, Lean's Sage) and 2, 5 (Spark); steps 1 and 3 are input/output only.
CASES = [("dense", 0, b) for b in BLOCKS] + [("spark", s, b) for s in (2, 5) for b in BLOCKS]
QUERIES = 1024
STRESS_QUERIES = 512
STRESS_ROWS = {"long_real": 172032, "long_noise": 172032, "sink12": 32768}
STRESS_CONDITIONING = 4096  # exact rows after the video rows, for Spark's all-exact call
SINK_ROWS = (0, 9, 4101, 20000)
ARMS = {"dense": ("sage_lean", "kitchen_int8"), "spark": ("spark", "spark_all_exact"),
        "stress": ("sage_lean", "spark_all_exact", "kitchen_int8")}
REFERENCE = {"dense": "sage_lean", "spark": "spark"}


def name_of(kind, step, block):
    return f"{kind}_s{step}_b{block}"


def dump_path(step, block):
    return f"{DUMPS}/step{step}/block{block}.safetensors"


def sample_rows(count, queries):
    # One query row per equal bucket, placed inside it by integer arithmetic: every region of the packed rows is
    # covered in proportion and the choice is the same on every machine and numpy version.
    edges = (np.arange(queries + 1, dtype=np.int64) * count) // queries
    width = edges[1:] - edges[:-1]
    return (edges[:-1] + (np.arange(queries, dtype=np.int64) * 2654435761 + 12345) % width).astype(np.int32)


def sha256_bytes(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ inputs

class Inputs:
    """q, k, v of one attention call, held in one layout. `hnd` is [H, S, 128]; `bthd` is [1, S, H, 128] (what Spark takes)."""

    def __init__(self, q, k, v, layout, heads, video_tokens=None, permutations=None):
        if layout == "hnd":  # raw tensors are [1, H, S, 128]
            self.primary = tuple(t[0, :heads].contiguous() for t in (q, k, v))
        else:  # raw tensors are [1, S, H, 128]
            self.primary = tuple(t[:, :, :heads].contiguous() for t in (q, k, v))
        self.layout = layout
        self.rows = self.primary[0].shape[1]  # [H, S, 128] and [1, S, H, 128] both have S second
        self.video_tokens = video_tokens
        self.permutations = permutations  # (query, key) [1, H, video_tokens] int32, or None

    @property
    def hnd(self):
        return self.primary if self.layout == "hnd" else tuple(t[0].permute(1, 0, 2) for t in self.primary)

    @property
    def bthd(self):
        return self.primary if self.layout == "bthd" else tuple(t.transpose(0, 1)[None].contiguous() for t in self.primary)

    def to(self, device):
        self.primary = tuple(t.to(device) for t in self.primary)
        if self.permutations:
            self.permutations = tuple(t.to(device) for t in self.permutations)
        return self


def load_dump(kind, step, block, heads):
    with safe_open(dump_path(step, block), "pt", device="cpu") as f:
        q, k, v, o = (f.get_tensor(n) for n in ("q", "k", "v", "attn_core"))
        if kind == "dense":
            return Inputs(q, k, v, "hnd", heads), o[:, :heads]
        meta = json.loads(f.metadata()["spark_layout"])
        perms = tuple(f.get_tensor(n)[:, :heads] for n in ("query_permutation", "key_permutation"))
        return Inputs(q, k, v, "bthd", heads, meta["video_tokens"], perms), o[:, :, :heads]


def make_stress(name):
    rows = STRESS_ROWS[name]
    video = rows - STRESS_CONDITIONING
    g = torch.Generator().manual_seed(1)
    if name == "long_real":
        # Real value statistics at a Sage-FP8-breaking length: one head of block 24 (dense dump, k already
        # centred) repeated to 172,032 rows.
        x, _ = load_dump("dense", 0, 24, 18)
        index = torch.arange(rows) % x.rows
        q, k, v = (t[17][index] for t in x.hnd)
    else:
        q, k, v = (torch.randn(rows, DIM, generator=g) for _ in range(3))
        if name == "sink12":
            # Four keys that every query likes: q = noise + 1 and the sink keys are 1.1 in every channel, so their
            # logit is about 12 while a typical key sits near 0. Their weight is ~6e-6 of the sinks', below e4m3's smallest
            # value even after the 2^8 scale, and about 8 % of the softmax mass: a kernel that flushes the rest is visibly wrong.
            q = q + 1.0
            k[list(SINK_ROWS)] = 1.1
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    k = (k.float() - k.float().mean(0, keepdim=True)).bfloat16()  # what Lean hands Sage
    q, k, v = (t[None, None] for t in (q, k, v))
    return Inputs(q, k, v, "hnd", 1, video)


# ------------------------------------------------------------------------------------------------ oracle and errors

def oracle_slice(q, k, v, rows):
    # Textbook FP64 softmax attention for the sampled query rows against every key, one head at a time.
    r = torch.from_numpy(rows).long()
    out = torch.empty(q.shape[0], len(rows), DIM, dtype=torch.float64)
    for h in range(q.shape[0]):
        scores = (q[h, r].double() @ k[h].double().T) * SCALE
        out[h] = torch.softmax(scores, dim=-1) @ v[h].double()
    return out


def entry(out, ref, mask):
    diff = out.double() - ref
    if mask is not None:
        diff, ref = diff[:, mask], ref[:, mask]
    rel = (diff.flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).tolist()
    peak = diff.abs().flatten(1).amax(dim=1).tolist()
    return {"rel_l2": rel, "max_abs": peak, "rel_l2_median": float(np.median(rel)), "rel_l2_max": max(rel), "max_abs_max": max(peak),
            "rows": int(mask.sum()) if mask is not None else diff.shape[1]}


def errors(out, ref, rows, video_tokens):
    result = {"all": entry(out, ref, None)}
    if video_tokens:
        sparse = torch.from_numpy(rows < video_tokens).to(ref.device)
        result["sparse_rows"], result["exact_rows"] = entry(out, ref, sparse), entry(out, ref, ~sparse)
    return result


def run_oracle(heads, only):
    torch.set_num_threads(16)
    os.makedirs(DATA, exist_ok=True)
    for kind, step, block in CASES:
        name = name_of(kind, step, block)
        if only and name not in only:
            continue
        x, dumped = load_dump(kind, step, block, heads)
        rows = sample_rows(x.rows, QUERIES)
        ref = oracle_slice(*x.hnd, rows)
        save_file({"rows": torch.from_numpy(rows), "oracle": ref}, f"{DATA}/{name}.oracle.safetensors")
        dumped_hnd = dumped[0] if kind == "dense" else dumped[0].permute(1, 0, 2)
        err = entry(dumped_hnd[:, torch.from_numpy(rows).long()], ref, None)
        print(name, "dumped attn_core vs oracle: rel L2 median %.3e max %.3e, max abs %.3e" % (err["rel_l2_median"], err["rel_l2_max"], err["max_abs_max"]), flush=True)
    for stress in STRESS_ROWS:
        if only and stress not in only:
            continue
        x = make_stress(stress)
        rows = sample_rows(x.rows, STRESS_QUERIES)
        save_file({"q": x.hnd[0][None], "k": x.hnd[1][None], "v": x.hnd[2][None]}, f"{DATA}/stress_{stress}.inputs.safetensors")
        save_file({"rows": torch.from_numpy(rows), "oracle": oracle_slice(*x.hnd, rows)}, f"{DATA}/stress_{stress}.oracle.safetensors")
        print(stress, "written", flush=True)


# ------------------------------------------------------------------------------------------------ reference kernels

def sage_lean(x):
    # Lean Attention's call: eight heads at a time, q and v as strided views of one [S, 3, 8, 128] buffer, k a
    # separate contiguous tensor with its mean already out (the dumps hold it that way).
    from sageattention import sageattn_qk_int8_pv_fp16_triton as sage
    q, k, v = x.hnd
    out = torch.empty_like(q)
    for h in range(0, q.shape[0], CHUNK):
        n = min(CHUNK, q.shape[0] - h)
        buf = torch.empty(x.rows, 3, n, DIM, dtype=q.dtype, device=q.device)
        buf[:, 0], buf[:, 2] = q[h:h + n].transpose(0, 1), v[h:h + n].transpose(0, 1)
        qc, _, vc = buf.unbind(1)
        kc = k[h:h + n].transpose(0, 1).contiguous()
        out[h:h + n] = sage(qc.transpose(0, 1)[None], kc.transpose(0, 1)[None], vc.transpose(0, 1)[None], tensor_layout="HND", smooth_k=False)[0]
    return out


def spark_call(x, topk, permutations):
    sys.path.insert(0, SPARK)
    from spark_h3_kitchen.backends.cuda import spark_attn
    blocks, first_sink = (x.rows + 63) // 64, x.video_tokens // 64
    query, key = permutations or (None, None)
    return spark_attn(*x.bthd, tail_granularity="query", video_tokens=x.video_tokens, anchor_dtype=torch.float32, topk_ratio=topk, tau=1.0,
                      sink_blocks=[first_sink, blocks], sink_q=[first_sink, blocks], query_permutation=query, key_permutation=key,
                      query_inverse=None, force_local_blocks=None, reweight=True, video_start=0)[0].permute(1, 0, 2)


def spark(x):
    # The workflow's setting (top 20 % of video key blocks, reblock plan from the render's own dump) driven through spark_attn exactly as comfy_kitchen_spark_attention does.
    return spark_call(x, 0.2, x.permutations)


def spark_all_exact(x):
    return spark_call(x, 1.0, None)


def kitchen_int8(x):
    import comfy_kitchen
    return comfy_kitchen.int8_attention(*(t[None].contiguous() for t in x.hnd))[0]


def torch_float32(x):
    # Only for --dry: tests the file and error plumbing on the CPU, where the real kernels cannot run.
    return F.scaled_dot_product_attention(*(t[None].float() for t in x.hnd), scale=SCALE)[0].bfloat16()


KERNELS = {"sage_lean": sage_lean, "spark": spark, "spark_all_exact": spark_all_exact, "kitchen_int8": kitchen_int8}


def dump_layout(out, kind):
    return out[None] if kind == "dense" else out.permute(1, 0, 2)[None].contiguous()


def run_case(name, kind, x, dumped, oracle, dry, again, previous):
    rows = oracle["rows"].numpy()
    rows_dev = oracle["rows"].long().to(x.hnd[0].device)
    ref = oracle["oracle"].to(x.hnd[0].device)
    record = {"rows": x.rows, "queries": len(rows), "video_tokens": x.video_tokens, "arms": {}}
    record["arms"]["oracle_bf16"] = errors(ref.bfloat16(), ref, rows, x.video_tokens)
    saved = {"rows": oracle["rows"]}
    for arm in ARMS[kind]:
        kernel = torch_float32 if dry else KERNELS[arm]
        try:
            out = kernel(x)
            if out.is_cuda:
                torch.cuda.synchronize()
        except Exception as error:  # a stress arm the kernel refuses is a result, not a crash
            record["arms"][arm] = {"error": repr(error)}
            print(name, arm, "FAILED", repr(error), flush=True)
            continue
        record["arms"][arm] = errors(out[:, rows_dev], ref, rows, x.video_tokens)
        record["arms"][arm]["sha256"] = sha256_bytes(out)
        if previous is not None:
            record["arms"][arm]["same_as_first_run"] = previous["arms"][arm]["sha256"] == record["arms"][arm]["sha256"]
        saved[f"arm_{arm}"] = out[:, rows_dev].cpu()
        if arm == REFERENCE.get(kind):
            saved["out"] = dump_layout(out, kind).cpu()
            if dumped is not None:
                same = torch.equal(saved["out"], dumped)
                record["reference_bit_equal_to_dump"] = same
                if not same:
                    delta = (saved["out"].float() - dumped.float()).abs()
                    record["reference_vs_dump"] = {"differing_fraction": float((delta > 0).float().mean()), "max_abs": float(delta.max())}
        e = record["arms"][arm]["all"]
        print(name, arm, "rel L2 median %.3e max %.3e, max abs %.3e" % (e["rel_l2_median"], e["rel_l2_max"], e["max_abs_max"]), "same_as_dump=" + str(record.get("reference_bit_equal_to_dump")), flush=True)
    if not again:
        save_file(saved, f"{DATA}/{name}.ref.safetensors")
    return record


def machine_facts(dry):
    facts = {"torch": torch.__version__, "python": sys.version.split()[0]}
    for package in ("sageattention", "triton", "comfy_kitchen", "safetensors", "numpy"):
        try:
            facts[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            facts[package] = None
    if not dry:
        facts["gpu"] = torch.cuda.get_device_name()
        facts["cc"] = list(torch.cuda.get_device_capability())
        facts["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return facts


def run_refs(heads, only, dry, again, smoke, out_json):
    device = "cpu" if dry else "cuda"
    manifest = {f["path"]: f["sha256"] for f in json.load(open(MANIFEST))["files"]}
    report = {"meta": {**machine_facts(dry), "scale": SCALE, "queries": QUERIES, "stress_queries": STRESS_QUERIES, "heads": heads,
                       "oracle": "float64 softmax(q kT * 128^-0.5) v on the sampled query rows against every key; dense k is Lean's mean-centred bf16 k",
                       "error": "per head: rel L2 = |out - oracle| / |oracle| and max abs, over the sampled rows x 128",
                       "dump_sha256": {}}, "cases": {}, "stress": {}}
    previous = json.load(open(out_json)) if again else None
    cases = [(name_of(*c), c) for c in CASES]
    if smoke:
        cases = cases[:1] + [c for c in cases if c[1][0] == "spark"][:1]
    for name, (kind, step, block) in cases:
        if only and name not in only:
            continue
        x, dumped = load_dump(kind, step, block, heads)
        report["meta"]["dump_sha256"][name] = manifest.get(dump_path(step, block))
        oracle = load_file(f"{DATA}/{name}.oracle.safetensors")
        oracle["oracle"] = oracle["oracle"][:heads]
        record = run_case(name, kind, x.to(device), dumped.contiguous(), oracle, dry, again or smoke, previous and previous["cases"][name])
        report["cases"][name] = {"kind": kind, "step": step, "block": block, **record}
        if smoke and not report["cases"][name].get("reference_bit_equal_to_dump"):
            print("SMOKE FAILED: reference replay is not bit-equal to the dump:", name, report["cases"][name].get("reference_vs_dump"), flush=True)
            json.dump(report, open(out_json + ".smoke", "w"), indent=1)
            sys.exit(3)
        del x, dumped
    if smoke:
        print("smoke ok", flush=True)
        return
    for stress in STRESS_ROWS:
        if only and stress not in only:
            continue
        t = load_file(f"{DATA}/stress_{stress}.inputs.safetensors")
        x = Inputs(t["q"], t["k"], t["v"], "hnd", 1, STRESS_ROWS[stress] - STRESS_CONDITIONING).to(device)
        oracle = load_file(f"{DATA}/stress_{stress}.oracle.safetensors")
        report["stress"][stress] = run_case(f"stress_{stress}", "stress", x, None, oracle, dry, again, previous and previous["stress"][stress])
    json.dump(report, open(out_json + (".again" if again else ""), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ the C++ oracle test's file

def write_oracle_cases(path):
    # Three shapes for oracle::exact, each with torch's FP64 SDPA (math backend) as the truth. File: int32 magic,
    # int32 cases; per case int32 rows, int32 queries (0 = all rows), float64 scale, int32 query rows, then float64
    # q, k, v [rows, 128] and the expected output [queries or rows, 128]. Inputs are bf16 values held in float64.
    g = torch.Generator().manual_seed(7)
    with safe_open(dump_path(0, 0), "pt", device="cpu") as f:
        real = [f.get_slice(n)[0, 17, 2000:3000, :] for n in ("q", "k", "v")]  # text, sheet and sound rows of a real head
    noise = [torch.randn(129, DIM, generator=g).bfloat16() for _ in range(3)]
    sink = [torch.randn(777, DIM, generator=g) for _ in range(3)]
    sink[0] = sink[0] + 1.0
    sink[1][[3, 100, 500, 776]] = 1.1
    sink = [t.bfloat16() for t in sink]
    shuffled = torch.randperm(777, generator=g)[:100].int()
    cases = [(real, SCALE, None), (noise, SCALE, None), (sink, 0.085, shuffled)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        np.array([0x41544E31, len(cases)], dtype=np.int32).tofile(f)
        for (q, k, v), scale, queries in cases:
            q, k, v = (t.double() for t in (q, k, v))
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None], scale=scale)[0, 0]
            if queries is not None:
                expected = expected[queries.long()]
            own = oracle_slice_scaled(q, k, v, queries, scale)
            gap = ((own - expected).norm() / expected.norm()).item()
            assert gap < 1e-12, f"the script's own FP64 oracle disagrees with torch SDPA by {gap}"
            np.array([q.shape[0], 0 if queries is None else len(queries)], dtype=np.int32).tofile(f)
            np.array([scale], dtype=np.float64).tofile(f)
            if queries is not None:
                queries.numpy().astype(np.int32).tofile(f)
            for t in (q, k, v, expected):
                t.contiguous().numpy().tofile(f)
            print("case rows", q.shape[0], "queries", None if queries is None else len(queries), "script oracle vs torch SDPA", gap)


def oracle_slice_scaled(q, k, v, queries, scale):
    r = torch.arange(q.shape[0]) if queries is None else queries.long()
    return torch.softmax((q[r] @ k.T) * scale, dim=-1) @ v


# ------------------------------------------------------------------------------------------------ manifest

def write_hashes():
    files = {}
    for item in sorted(os.scandir(DATA), key=lambda e: e.name):
        if item.is_file():
            files[item.name] = {"bytes": item.stat().st_size, "sha256": sha256_file(item.path)}
    json.dump({"dir": DATA, "files": files}, open(f"{RESULTS}/golden-hashes.json", "w"), indent=1)
    print(len(files), "files hashed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cases", "oracle", "refs", "hashes"))
    ap.add_argument("--heads", type=int, default=HEADS)
    ap.add_argument("--only", default="", help="comma list of case names")
    ap.add_argument("--dry", action="store_true", help="refs on the CPU with torch attention instead of the kernels (plumbing test)")
    ap.add_argument("--again", action="store_true", help="refs: recompute and compare sha256 with the first run's json; writes nothing but <json>.again")
    ap.add_argument("--smoke", action="store_true", help="refs: the first dense and first Spark case only; abort unless the replays are bit-equal to the dumps")
    ap.add_argument("--json", default=f"{RESULTS}/reference-errors.json")
    a = ap.parse_args()
    only = {s for s in a.only.split(",") if s}
    torch.manual_seed(0)
    if a.stage == "cases":
        write_oracle_cases(f"{DATA}/oracle_cases.bin")
    elif a.stage == "oracle":
        run_oracle(a.heads, only)
    elif a.stage == "refs":
        run_refs(a.heads, only, a.dry, a.again, a.smoke, a.json)
    else:
        write_hashes()


if __name__ == "__main__":
    main()
