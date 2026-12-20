# The reference's own metric factors for the reblock planner's L1 test (native/tests/l1/kernels_attn_reblock.cpp), on the S1-01 dumps.
# Runs Spark-H3's code on the GPU the way comfyui_reblock_plan.py calls it: q at the Hilbert-midpoint rows, per head the
# Cholesky factor of the ridged second moment. Writes, per case, under $H3_DATA/pS2-02-3/factors/:
#   samples    int32 the sparse rows of the sample (an independent Python port of Spark's Hilbert midpoints)
#   factor8    BF16  the reference run in batches of 8 heads, as its head chunks are (cuBLAS and cuSOLVER round by batch)
#   factor56   BF16  the same in one batch of 56
#   factor_f32 FP32  factor8 before the BF16 cast
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SPARK = os.environ.get("H3_SPARK", os.path.expanduser("~/ComfyUI/custom_nodes/ComfyUI-Spark-H3"))
DATA = os.environ.get("H3_DATA", ".")
sys.path.insert(0, SPARK)
from h3_sparse_attention.mahalanobis_kmeans import batched_noncentered_metric_factor  # noqa: E402


def hilbert_distances(c, bits):
    v = c.astype(np.int64).copy()
    q = 1 << (bits - 1)
    while q > 1:
        mask = q - 1
        for axis in range(3):
            high = (v[:, axis] & q) != 0
            v[high, 0] ^= mask
            low = ~high
            exchange = (v[low, 0] ^ v[low, axis]) & mask
            v[low, 0] ^= exchange
            v[low, axis] ^= exchange
        q >>= 1
    v[:, 1] ^= v[:, 0]
    v[:, 2] ^= v[:, 1]
    exchange = np.zeros(v.shape[0], np.int64)
    q = 1 << (bits - 1)
    while q > 1:
        exchange[(v[:, 2] & q) != 0] ^= q - 1
        q >>= 1
    v ^= exchange[:, None]
    d = np.zeros(v.shape[0], np.int64)
    for bit in range(bits - 1, -1, -1):
        for axis in range(3):
            d = (d << 1) | ((v[:, axis] >> bit) & 1)
    return d


def sample_rows(n):
    """Spark's metric rows on the flat grid (1, 1, n): n // 64 uniform midpoints of the 3-D Hilbert order."""
    loc = np.arange(n)
    coords = np.stack([np.zeros(n, np.int64), np.zeros(n, np.int64), loc], -1)
    order = loc[np.argsort(hilbert_distances(coords, max(1, (n - 1).bit_length())), kind="stable")]
    count = n // 64
    positions = np.minimum(np.floor((np.arange(count, dtype=np.float64) + 0.5) * n / count).astype(np.int64), n - 1)
    return order[positions]


dumps5 = f"{DATA}/S1-01/h5-dumps/crush05-dump/dump"
dumps9 = f"{DATA}/S1-01/h3-nsys/crush092-nsys/dump"
cases = [(f"crush05-step{s}-block{b}", f"{dumps5}/step{s}/block{b}.safetensors", 16500) for s in (2, 5) for b in (0, 1, 24, 49)]
cases.append(("crush092-step2-block0", f"{dumps9}/step2/block0.safetensors", 26026))
out = f"{DATA}/pS2-02-3/factors"
os.makedirs(out, exist_ok=True)
for name, path, n in cases:
    rows = sample_rows(n)
    with safe_open(path, "pt") as f:
        q = f.get_tensor("q")[0, :n]
    sample = q[torch.from_numpy(rows)].permute(1, 0, 2).contiguous().cuda()  # [56, count, 128] BF16, as the planner gets it
    index = torch.arange(sample.shape[1], device="cuda")
    f56 = batched_noncentered_metric_factor(sample, index, ridge_epsilon=1e-3)
    f8 = torch.cat([batched_noncentered_metric_factor(sample[h:h + 8], index, ridge_epsilon=1e-3) for h in range(0, 56, 8)])
    torch.cuda.synchronize()
    print(name, "batch 8 vs 56: BF16 entries differing", int((f8.bfloat16() != f56.bfloat16()).sum()), flush=True)
    save_file({"samples": torch.from_numpy(rows.astype(np.int32)), "factor8": f8.bfloat16().cpu().contiguous(),
               "factor56": f56.bfloat16().cpu().contiguous(), "factor_f32": f8.cpu().contiguous()}, f"{out}/{name}.safetensors")
