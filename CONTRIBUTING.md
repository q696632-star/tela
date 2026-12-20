# Contributing to Tela

Thank you for contributing to **Tela**! Both **human contributors and AI coding agents** must follow this workflow on their own branch before opening a pull request or requesting review.

## Read First

1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — single source of truth for C++20/CUDA architecture, Code Judo, layer boundaries, RAII, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — required for kernel, memory, or performance changes (`[tela:perf]`, `perf_lint.py`, `nsys`, `ncu`).
3. **[AGENTS.md](AGENTS.md)** — House personas and runbook index.
4. **[docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)** — full Canonical Visual Gate contract (required for any Visual PR).

## Pre-PR Loop (On Your Branch)

### Step 0 — Spec & 3 House Auditors (Before Coding)
For any new capability, architectural change, or new model family, lock the spec BEFORE coding by running the 3 House Auditors in parallel: **[Simplicity](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)**, **[Maintainability](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)**, and **[Extensibility](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)**.

### Step 1 — Scope & Model-Agnostic Placement
Ensure the change earns its long-term maintenance cost (no one-off scripts, duplicate knobs, or untestable legacy GPUs). Follow **[docs/CODING_STYLE.md](docs/CODING_STYLE.md) §2** and the **Rule of Two** (1 model → `models/<family>/`; 2+ models or general capability → shared layer):

| Change Type | Placement & Contract |
| :--- | :--- |
| **Shared capability** (LoRA, ControlNet, steering/dials, samplers, caching, spectral/token accel, shared encoders/VAEs) | Put parameterized math/kernels/loaders in `models/common/`, `models/<component>/` (e.g. `qwen3vl/`, `wan_vae/`), `nn/`, `plan/`, `kernels/`, `lora/`, or `engine/` (shared CLI flags in `engine/options.{h,cpp}`; zero hardcoded H3 constants). When gated by model capability, add a narrow `ModelSpec` bool (`engine/pipeline.h`, default `false`; expose in `apps/tela/render_spec.cpp` if surfaced in `GET /v1/models` capabilities JSON) and fail fast (`parse::ValidationError` / `std::runtime_error`) when unsupported. Add a synthetic or second-schema `-L cpu` test in `native/tests/`. |
| **Family-only option / wiring** | Live in `models/<family>/` (`OptionDef` / `Options::extra`, `config.h`, `prompt_format.{h,cpp}`, thin checkpoint hooks). Zero edits to `core/`, `models/common/`, `engine/engine.cpp`, or `apps/tela/`. |
| **New model family** | Self-contained `models/<family>/` (family-only CUDA kernels in `models/<family>/kernels/`; zero edits to `kernels/` or `nn/` unless Rule-of-Two promotion applies) + **1** registration entry in `engine/registry.cpp` + explicit `CMakeLists.txt` target (`target_link_libraries(tela_<family> PUBLIC tela_engine_util)`, `target_include_directories(tela_<family> SYSTEM PRIVATE third_party)`, `TELA_STATIC`, `tela_apply_warnings(tela_<family>)`, linked into `tela_engine_deps`; zero `GLOB_RECURSE`). Zero edits to `core/`, `models/common/`, `engine/engine.cpp`, or `apps/tela/`. Add a `-L cpu` probe/validation test (e.g. `seedvr2_probe_and_validation`) and register new CUDA kernels per Step 4 below. |

- **C ABI contract (Shared Capabilities & New Families):** Route new knobs through `tela_open`/`tela_set` string options (`OptionDef`/`Options::extra`) with zero C ABI edits. For non-breaking additive C ABI (preserving `TELA_ABI_VERSION`), add new `TELA_API` functions and/or new structs + `tela_<struct>_bytes()` in `native/include/tela/engine.h` + `native/src/engine/c_api.cpp`; never reorder, remove, or grow existing C structs in-place without bumping `TELA_ABI_VERSION` and escalating to maintainers.

### Step 2 — Build & Local Gates

```bash
# 1. Fail-fast static style, hot-path lint, self-tests & ComfyUI tests (< 3 s; matches CI lint job)
python3 scripts/premerge_gate.py --mode lint

# 2. Full Release build (-j4: nvcc uses 2-4 GB RAM/TU; CUDA 12.8+ for compute_120, auto-enables
#    sm_120f/sm_120a on tela_kernels_120a; include 75 when editing sm_75-capable kernels — sm_75 is supported for self-builds per README.md; release fatbins stay 86;89;120)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTELA_TESTS=ON -DTELA_WARNINGS_AS_ERRORS=ON -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build --parallel 4

# 3. Single-command pre-merge gate:
#    --mode cpu : lint + 0-skip ctest -L cpu (CUDA_VISIBLE_DEVICES="", incl. c_abi_smoke/abi_exports/fuzz_corpus_replay/engine_serve) + 5x ctest -L mt
#    --mode gpu : cpu + check_spills --strict-hot + ctest -L l0 + CUDA sanitizers
python3 scripts/premerge_gate.py --build build --mode cpu
python3 scripts/premerge_gate.py --build build --mode gpu

# 4. Standalone GPU sanitizers & SASS spill baseline (when iterating on CUDA kernels or GPU runtime)
python3 scripts/check_cuda_sanitizers.py --build build                  # memcheck+synccheck+racecheck across all -L l0 tests (--full adds initcheck + --leak-check full; --filter <regex>)
python3 scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json

# 5. Host sanitizers (when editing parsers, HTTP server, C ABI, RAII, or concurrency)
cmake -S native -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTELA_TESTS=ON -DTELA_SANITIZER=asan
cmake --build build-asan --parallel 4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:protect_shadow_gap=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  CUDA_VISIBLE_DEVICES="" ctest --test-dir build-asan -L cpu --output-on-failure

cmake -S native -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTELA_TESTS=ON -DTELA_SANITIZER=tsan
cmake --build build-tsan --parallel 4
TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 \
  CUDA_VISIBLE_DEVICES="" ctest --test-dir build-tsan -L mt --repeat until-fail:5 --output-on-failure

# 6. Roofline & memory profiling (when touching CUDA kernels, precision, loaders, or pipeline)
ctest --test-dir build -L bench -V --output-on-failure      # prints Silicon Ceilings & Cold-L2 % SOL (test_kernels_roofline + family harnesses; labeled `bench`, not `l0`)
python3 scripts/profile_mem.py --repeat 2 -- <cmd>          # Linux: host RAM, warm SSD writes, 0.00 MiB VRAM leak
```

- **Fast dev iteration:** Build narrow targets (`cmake --build build --parallel 4 --target tela-cli test_<touched>`; `tela-cli` builds `./build/tela`) and run `python3 scripts/check_cuda_sanitizers.py --build build --filter <regex>` (or `--fast` for `sanitizer_fast`-labeled L0 tests). Note: `l0` is a CTest label, not a CMake target — run `cmake --build build --parallel 4` before running `check_cuda_sanitizers.py` or `premerge_gate.py --mode gpu`.
- **Windows MSVC checklist:** Keep `#ifdef _WIN32` strictly inside `core/os*`, route file I/O through `os::open_file_write()`/`os::atomic_replace()`, avoid VLAs/POSIX headers, and keep C++20 `/W4`-clean.
- **Optional (H3 `--ref-tokens codec` only):** Build the patched LGPL-2.1+ FFmpeg 5.1 gazer and rebuild before testing:
  ```bash
  scripts/build_codec_gazer.sh "$HOME/.cache/tela/codec_gazer"
  cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTELA_TESTS=ON -DTELA_WARNINGS_AS_ERRORS=ON -DTELA_CODEC_GAZER_ROOT="$HOME/.cache/tela/codec_gazer"
  cmake --build build --parallel 4
  H3_REQUIRE_CODEC_GAZER=1 ctest --test-dir build -L cpu --output-on-failure
  ```

### Step 3 — `BIG_CHIEF_UNSLOP` on Your Own Branch
When triggered (see **[BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)**), run `BIG_CHIEF_UNSLOP` on your branch and resolve all `BUG` / `CUT` / structural blockers before opening or finalizing the PR.

### Step 4 — `ROOFLINE_WARLORD` (Mandatory for `.cu`/`.cuh` Kernels)
When adding or editing CUDA/PTX kernels, run **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** alongside Step 2's CUDA gates (Cold-L2 CUDA Graph `% SOL` via `test_kernels_roofline` or a `bench`-labeled family Cold-L2 roofline harness, and ensuring new multi-warp L0 tests pass `python3 scripts/check_cuda_sanitizers.py --build build`).

### Step 5 — Canonical Visual Gate & PR Proof
Required for any **Visual** PR as classified in **[GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md#visual-vs-non-visual-classification-fail-closed)** (full SSOT in **[FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)**):
- **H3 / Spark-capable video:** Run the `1 s` fast gate (`--frames 22`, never `--frames 25`, appended after copied scene flags) across all 4 canonical scenes with **BOTH `--spark off` (appended last) AND `--spark on --spark-min-rows 0`** (`--quant dit=int8 --quant text=int8` + any quant/feature mode touched by the PR; pass `--encode-cache off` if touching text-encoder/tokenizer/prompt/codec).
- **Non-Spark video / upscalers / stills:** Omit unsupported `--spark` and `--quant text=...`; run a `1 s` native-FPS canonical clip on that family's inputs (or standalone `tela render -i <clip|still> --upscaler <alias>[:quant=int8|bf16] --seed <n>`, or `--frames 1` PNGs for stills) + PyTorch reference parity proof for any new model family.
- **Normalize & watch actual `.mp4`s:** Normalize via `ffmpeg -y -i in.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart -c:a aac out.mp4`, **watch every actual `.mp4` directly** (never PNG strips alone), and inspect start (`f0`), mid, and end 1:1 native face/detail crops.
- **PR description only (NEVER commit media, NEVER use `/gh-check`):** Never commit `.mp4` or `.png` files to git, and external contributors **never** publish to the maintainer-only local `/gh-check` server — drag-and-drop `< 10 MB` normalized `.mp4`s / PNGs + 1:1 crops directly into the PR description (or link public HuggingFace URLs).
- Explicitly note any proprietary LoRA or supported GPU architecture (`sm_86`/`sm_89`/`sm_120`) you lack so maintainers run the missing matrix leg.

## Open PR & Land

1. **Open a ready PR:** Draft PRs are not reviewed; mark **Ready for Review** once Steps 0–5 pass.
2. **Sign the CLA:** Tela is dual-licensed under **Business Source License 1.1** ([LICENSE](LICENSE)) and Commercial Licenses. Reply once to the CLA Assistant bot comment:
   ```text
   I have read the CLA Document and I hereby sign the CLA
   ```
3. **Branch ownership:** Push all review fixes to your own branch. Maintainers do not push commits onto external forks uninvited.
4. **How PRs land:** **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** scores every PR (`0–10`) and routes PRs via its 4-outcome Escalation Matrix.

## Required PR Shape

1. **Summary & linked issue:** What changed, why, and `Fixes #...` / `Refs #...`.
2. **Reproducible CLI & hardware:** Exact `tela render` / `tela serve` commands (`--checkpoint`, `--quant`, `--lora`, `--size`, `--frames`, `--seed`, or `--upscaler`) and GPU model.
3. **Apples-to-apples Before vs After proof** *(or PyTorch reference parity for new model families)*: Identical seed, size, frames, quant, cache state, and GPU — timing table (`Total`, `DiT`, `Encode`, `Decode`) + PR-embedded `.mp4`s/PNGs & 1:1 crops (visual PRs) or L0 numerical parity & roofline table (kernel/precision PRs).

## Third-Party Dependencies

Do not statically link GPL/LGPL code or vendor non-commercial code. New third-party dependencies must be permissively licensed (MIT, BSD, or Apache-2.0) and recorded in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
