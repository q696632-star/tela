## Summary

<!-- Fixes #... / Refs #... -->
<!-- 1-2 sentences stating what changed and why. -->

## Reproducible CLI & Parameters

<!-- GPU model + exact tela render or tela serve command (--checkpoint, --quant, --lora, --size, --frames, --seed). -->

GPU: `<e.g. RTX 4090 24 GB / RTX PRO 6000>`

```bash
tela render \
  --checkpoint <file.safetensors> --quant <dit=...> --lora <spec|none> \
  --size <WxH|Xmp> --frames <N> --seed <N> \
  --prompt <text|@file> -o out.mp4
```

## Before vs After Proof / Benchmarks

<!-- Identical seed, size, frames, quant mode, and GPU.
     Visual/feature PRs: attach Before vs After renders (PNG/GIF/MP4) + timing table below.
     Kernel/precision PRs: replace or extend with your L0 GPU numerical parity table. -->

| Metric | Before (`main`) | After (PR) | Delta |
|---|---:|---:|---:|
| Total | | | |
| DiT | | | |
| Encode | | | |
| Decode | | | |

## Pre-PR Checklist

- [ ] Signed the [CLA](https://github.com/sfumato-ai/tela/blob/main/CLA.md) (or ready to sign on the CLA bot comment)
- [ ] `python3 scripts/perf_lint.py --strict` passes (`0` issues)
- [ ] `python3 scripts/style_scan.py . --include-tests --strict` passes (`0` issues)
- [ ] `python3 scripts/check_spills.py build --strict-hot` passes (`0` hot spills — required for `.cu`/`.cuh` changes)
- [ ] `ctest --test-dir build -L cpu --output-on-failure` passes (+ relevant L0 GPU tests for CUDA changes)
- [ ] Audited with [BIG_CHIEF_UNSLOP](https://github.com/sfumato-ai/tela/blob/main/docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](https://github.com/sfumato-ai/tela/blob/main/docs/CODING_STYLE.md) (zero prose/stale comments, crisp zero-stutter names, zero dead wrappers, clean git tree)
- [ ] Third-party dependencies remain permissively licensed and documented in [THIRD_PARTY_NOTICES.txt](https://github.com/sfumato-ai/tela/blob/main/THIRD_PARTY_NOTICES.txt) (if applicable)
