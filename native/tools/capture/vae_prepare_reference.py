# The reference's own error for the encoder's prepare pass: comfy-kitchen's group_norm_silu_pad3d (the kernel
# CausalConv3d.forward calls) against an FP64 oracle on the clips tests/l0/kernels_conv_prepare.cpp builds, same shapes
# and the same generator, so the test can hold our error to the larger of FP16 rounding and this one. Run in the lead's
# hold with the ComfyUI venv:  .venv/bin/python vae_prepare_reference.py <out.json> [small]
import json, sys
import numpy as np
import torch
import torch.nn.functional as F
import comfy_kitchen as ck

GROUPS, EPS = 32, 1e-6
MASK = (1 << 64) - 1


# (name, n, d, h, w, c, is_norm, pad = (left, right, top, bottom, front), seed): the test's list, the ones kitchen runs
SAME, DOWN, SHEET = (1, 1, 1, 1, 2), (0, 1, 0, 1, 2), (1, 1, 1, 1, 0)
CASES = [
    ("tile", 2, 3, 20, 18, 64, True, SAME, 11),
    ("frame", 2, 1, 12, 12, 128, True, SHEET, 12),
    ("tail-1024", 1, 3, 9, 13, 1024, True, SAME, 15),
    ("level-5", 2, 5, 16, 16, 1024, True, SAME, 16),
    ("level-3", 2, 5, 32, 32, 512, True, SAME, 17),
    ("level-2", 2, 9, 64, 64, 256, True, SAME, 18),
    ("level-1", 2, 17, 128, 128, 256, True, SAME, 19),
    ("sheet", 2, 1, 256, 256, 128, True, SHEET, 21),
    ("level-0", 1, 17, 256, 256, 128, True, SAME, 23),
]


def mix(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def unit(seed, index):
    # splitmix64 of seed + (index + 1) * golden, top 24 bits: the test's `unit`, bit for bit (uint64 arithmetic wraps)
    z = np.uint64(seed & MASK) + (np.asarray(index, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    return (mix(z) >> np.uint64(40)).astype(np.float64) * (2.0 / 16777216.0) - 1.0


def clip(seed, n, d, h, w, c):
    # the test's Oracle constructor: per-channel offset and spread, per-frame gain, one outlier in 4096 growing with the frame
    ch = np.arange(c)
    offset = 20.0 * unit(seed + 3, ch) * np.where(ch % 31 == 0, 10.0, 1.0)
    spread = 0.1 + 1.5 * (unit(seed + 4, ch) + 1.0)
    gamma = (1.0 + 0.7 * unit(seed + 1, ch)).astype(np.float32).astype(np.float16)
    beta = (0.5 * unit(seed + 2, ch)).astype(np.float32).astype(np.float16)
    rows = h * w
    frames = np.empty((n * d, rows, c), dtype=np.float16)
    for f in range(n * d):
        i = np.uint64(f * rows * c) + np.arange(rows * c, dtype=np.uint64)
        gain = 1.0 + 0.3 * ((f * 7) % 5)
        v = np.tile(offset, rows) + np.tile(spread, rows) * gain * (unit(seed, 3 * i) + unit(seed, 3 * i + np.uint64(1)) + unit(seed, 3 * i + np.uint64(2)))
        outlier = mix(np.uint64((seed + 5) & MASK) + i) % np.uint64(4096) == 0
        v = np.where(outlier, np.tile(offset, rows) + (v - np.tile(offset, rows)) * (1 + f) * 12.0, v)
        frames[f] = np.clip(v, -60000.0, 60000.0).astype(np.float32).astype(np.float16).reshape(rows, c)
    return frames.reshape(n, d, h, w, c), gamma, beta


def oracle(x, gamma, beta, pad):
    # FP64: per-frame GroupNorm and SiLU of the FP16 values, reflected at the sides, zero frames in front; [n, d + front, h', w', c]
    n, d, h, w, c = x.shape
    left, right, top, bottom, front = pad
    z = x.double().reshape(n * d, h, w, c).permute(0, 3, 1, 2)
    z = F.silu(F.group_norm(z, GROUPS, gamma.double(), beta.double(), EPS))
    z = F.pad(z, (left, right, top, bottom), mode="reflect").permute(0, 2, 3, 1)
    z = z.reshape(n, d, *z.shape[1:])
    return torch.cat([torch.zeros(n, front, *z.shape[2:], dtype=z.dtype, device=z.device), z], dim=1)


def main():
    out, is_small = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "small"
    results = {}
    for name, n, d, h, w, c, is_norm, pad, seed in CASES:
        if is_small and n * d * h * w * c > 4_000_000:
            continue
        frames, gamma, beta = clip(seed, n, d, h, w, c)
        x = torch.from_numpy(frames).cuda()
        want = oracle(x, torch.from_numpy(gamma).cuda(), torch.from_numpy(beta).cuda(), pad)
        # kitchen takes [n, c, d, h, w] in channels_last_3d: the permuted view of NDHWC memory is exactly that
        got = ck.group_norm_silu_pad3d(x.permute(0, 4, 1, 2, 3), torch.from_numpy(gamma).cuda(), torch.from_numpy(beta).cuda(), GROUPS, EPS,
                                       pad, silu=True)
        got = got.permute(0, 2, 3, 4, 1).double()
        norm = want.square().sum()
        rounded = want.half().double()
        results[name] = {
            "kitchen_rel_l2": float(((got - want).square().sum() / norm).sqrt()),
            "floor_rel_l2": float(((rounded - want).square().sum() / norm).sqrt()),
        }
        print(name, results[name], flush=True)
        del x, want, got, rounded
        torch.cuda.empty_cache()
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
