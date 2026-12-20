# MiniMax-H3 Task: Text-to-Image (`t2i`)

> Prompt format, checkpoint catalog & model quirks: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Generate a still image (`.png`, `.jpg`, `.jpeg`, `.webp`) from text alone — from fast 2 MP drafts up to native 16.82 MP (`4736x3552` / `3552x4736`) stills using the 2D Image VAE.

## Pick your mode

| Goal | Checkpoint | Schedule | Typical Size | Notes |
|---|---|---|---|---|
| **Native 16.82 MP T2I (recommended)** | `minimax-h3-image-int4.safetensors` (`-nvfp4` on Blackwell) | Auto 6-step `euler`, `cfg=1.0` | `3552x4736` / `4736x3552` (default `16mp`) | Image-only model; auto-loads 2D Image VAE; add `--spark on` at `>= 8 MP` |
| **Zero-shot 4–8 MP Ref2VA still** | `minimax-h3-ref2va-int4.safetensors` (or INT8 oracle) | `25` steps `euler`, `--shift 3/3` | `1728x2368` (4 MP) or `2432x3328` (8 MP) | No LoRA needed; add `--spark on` at `>= 8 MP` |
| **Fast 2 MP 6-step draft** | `minimax-h3-ref2va-int4.safetensors` + Pika LoRA | 6-step `lcm` (Pika knots) | `1216x1664` | Fastest layout check |

## Exact CLI recipes

### 1. Native 16.82 MP text-to-image (`MiniMax-H3-Image`)

`minimax-h3-image-int4.safetensors` auto-sets `dit=w4a8`, 6-step PDD Euler, `cfg=1.0`, `16mp` default size, and `--image-vae auto` (prefers `ostris_h3_image_vae_fp16.safetensors`, falls back to `minimax_h3_image_vae_fp16.safetensors`).

```bash
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --spark on \
  --size 4736x3552 --seed 42 \
  --prompt "Overcast morning street view of a quiet Tokyo bakery storefront, wet asphalt reflections, 35mm documentary photograph, deep focus." \
  -o /abs/tokyo_bakery_16mp.png
```

On Blackwell (`sm_120`/`sm_121`), swap to `minimax-h3-image-nvfp4.safetensors` (auto `dit=nvfp4`; add `--quant dit=nvfp4a8` for higher fidelity or `--quant attn=fp4` for peak speed).

### 2. Zero-shot 4–8 MP T2I (25-step base Euler)

Use `--shift 3/3` for base stills (not `6/3` or `12/3`).

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --sampler euler --steps 25 --shift 3/3 --cfg 1.0 \
  --size 2432x3328 --frames 1 --seed 1494 \
  --prompt "Overcast courtyard fountain in Milan, worn limestone, 28mm documentary photograph, deep focus." \
  -o /abs/courtyard_8mp.png
```

### 3. Saving into a folder (`-o dir/`) & `--name` templates

Missing output directories are **auto-created**. A trailing `/` (or existing directory) expands `--name` (or `$TELA_OUTPUT_NAME`, default `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`). `H3-Image` always auto-sets `--frames 1`, and ending either `-o` or `--name` with `.png`/`.jpg`/`.jpeg`/`.webp` also auto-sets `--frames 1`; pass `--frames 1` explicitly on video checkpoints (`Ref2VA`/`FL2VA`) whenever `-o` is a folder or omitted and `--name` has no image extension (passing `--frames 1` on `H3-Image` is harmless and explicit).

- **Supported `--name` tokens:** `%date:yyyy-MM-dd%` (tokens: `yyyy`/`yy`/`MM`/`dd`/`HH`/`hh`/`mm`/`ss`), `%time:HHmmss%`, `%counter%` (starts at `1`, default 5-digit `00001`, filename only — never in a `/` subfolder — increments per matching prefix before `%counter%`, so put varying tokens like `%seed%` after `%counter%`), `%prompt%` (reads resolved text including `@file`, strips `<...>` tags; or `%prompt:32%`), `%guide%` (omitted cleanly with collapsed separators when no guide is present), `%ref%` (first `--ref` stem), `%seed%` (actual random integer when `--seed -1`), `%model%` (checkpoint stem), `%quant%` (active DiT quant tag), `%w%`, `%h%`, `%frames%`, plus relative `/` subfolders (no leading `/` or `..`).
- **Formats & collisions:** Omitting an extension in `--name` auto-appends `.png` (lossless); end `--name` with `.jpg` (`ffmpeg -q:v 2`) or `.webp` (`libwebp -quality 95`) for compressed stills. Existing files never overwrite (`stem_00001.ext`) unless `TELA_OVERWRITE=1`.

## Concrete examples

- **Batch-friendly folder output with custom `.jpg` naming and random seed (`--seed -1`):**
  ```bash
  tela render \
    --checkpoint minimax-h3-image-int4.safetensors --spark on \
    --size 3552x4736 --frames 1 --seed -1 \
    --name "%date:yyyy-MM-dd%/%counter:4%_s%seed%.jpg" \
    --prompt "Quiet Venetian canal at overcast dawn, wet stone steps, 35mm film." \
    -o /abs/stills_out/
  ```
- **Fast 2 MP 6-step draft still (Ref2VA + Pika `:branch`):**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --size 1216x1664 --seed -1 \
    --prompt "Minimalist ceramic vase on a linen tablecloth by a north-facing window, 35mm." \
    -o /abs/draft_2mp.png
  ```

## Gotchas & hard limits

- **`H3-Image` is strictly single-frame.** Passing `--frames > 1` with `minimax-h3-image-*` fails fast.
- **Keep `--image-vae auto` enabled.** `--image-vae` accepts `auto` (prefers `ostris_h3_image_vae_fp16.safetensors` for crisper high-res detail, falls back to `minimax_h3_image_vae_fp16.safetensors`), `off`/`none`, or an explicit VAE filename/path. Passing `--image-vae off` forces the 3D Video VAE decoder, which creates visible 16-pixel patch seams on high-resolution stills.
- **Default `--size` when omitted:** `16mp` on `H3-Image`, `0.92mp` on `Ref2VA`, at `1:1` aspect ratio for pure T2I. Explicit `WxH` must be positive multiples of 32.
- **Saving to `-o /abs/dir/` on video checkpoints (`Ref2VA`/`FL2VA`):** Pass `--frames 1` (or end `--name` with `.png`/`.jpg`/`.webp`), otherwise `tela` renders 73 video frames. `H3-Image` always auto-sets `--frames 1`.
- **Audio is disabled automatically** on `--frames 1` or image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`).
