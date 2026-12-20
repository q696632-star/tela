# MiniMax-H3 Task: Reusable Latent Modules (`refmod`)

> Prompt format, reference behavior & Viggle Remake rules: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Pre-encode a character sheet, face, prop, video clip, or voice clip **once** into a portable `.safetensors` latent module (`tela refmod`), then reuse it across renders, aspect ratios, `Viggle Remake` swaps, `--facefix` passes, and `--shots` storyboards at **0 ms VAE ref-encode time**. Compatible with `ComfyUI-MiniMaxH3Mod` (`v1`–`v5`).

## Pick your mode

| Task | Command | Output Format |
|---|---|---|
| **Bake a single character / prop / voice RefMod** | `tela refmod --ref /abs/face.png:1mp -o hero` | `v4` single-item `.safetensors` in `$TELA_MODELS/refmods/hero.safetensors` |
| **Bake a multi-item bundle (2–256 items)** | `tela refmod --ref /abs/face.png:1mp --ref /abs/voice.wav -o hero_av` | `v5` multi-item bundle `.safetensors` |
| **Use a RefMod during `tela render`** | `--refmod hero` or `--refmod hero:0.85:2` | Stacks with other `--refmod` and raw `--ref` entries |

## Exact CLI recipes

### 1. Build a RefMod (`tela refmod`)

```bash
# Bare -o saves to $TELA_MODELS/refmods/hero.safetensors
tela refmod \
  --ref /abs/face.png:1mp \
  --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" \
  -o hero
```

All `tela refmod` flags:

| Flag | Default | Values & Notes |
|---|---|---|
| `--ref <path>[:<size>]` | required (repeatable) | Image (`:WxH` or `:Xmp`), video (`:Xmp`), or audio (no `:size`). Rejects `:w<spec>`. |
| `-o <name\|path>` | required | Bare name writes to `$TELA_MODELS/refmods/<name>.safetensors` (never writes to `$COMFYUI_MODELS`). Explicit path writes there directly. |
| `--name <label>` | output stem | Human-readable label stored in RefMod metadata |
| `--concept <type>` | `voice` (audio) / `generic` (visual) | Metadata tag only (alias `--concept-type`: `character`, `style`, `object`, `voice`). Applies to all items if set on a bundle; omit to keep `voice`/`generic` per item. |
| `--description <text>` | empty | Short description embedded in metadata |
| `--retention <val>` | `1.0` | Float in `[0, 1]` or preset: `fully_preserved` (`1.0`), `partially_preserved` (`0.7`), `attribute_transfer` (`0.4`), `weak_reference` (`0.15`). Applied to all items (`effective_strength = strength * retention`). |
| `--mask <path>` | off | Plain RGB image path only (NO `:invert`/`:grow`/`:feather` modifiers; ignores PNG alpha). **White (`255`) = keep foreground sharp, Black (`0`) = blur/attenuate background** (opposite of inpaint `--mask`). Safely skipped on audio items in a `v5` bundle. |
| `--max-seconds <sec>` | `30.0` | Max duration cap for audio refs |
| `--frames <N>` | all | Max frame cap for video refs |
| `--size <WxH\|Xmp>` | auto | Default megapixel target for `--ref` items that omit `:size` |
| `--dtype <type>` | `f32` | Latent storage dtype: `f32` (`fp32`), `f16` (`fp16`), or `bf16` |
| `--models <dir>` / `--device <N>` | multi-root / `0` | Model root override and CUDA GPU index |

### 2. Render with `--refmod`

Syntax: `--refmod <name|path>[:strength[:copies]]` (repeatable).
- `strength` in `[0, 1]` (default `1.0`; multiplied by each item's `retention` to soften **both** visual and audio latents in the module).
- `copies` in `1..10` (default `1`; duplicates every item `copies` times to boost conditioning weight).
- Pass `--refmod none` or `--refmod off` to clear active RefMods.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --refmod hero:1.0:1 --size 736x1024 --frames 73 --audio generate --seed 42 \
  --prompt @/abs/hero_walk_prompt.txt -o /abs/hero_walk.mp4
```

## Concrete examples

- **Bake separate visual + voice `v4` RefMods so you can tune visual strength without softening voice:**
  ```bash
  tela refmod --ref /abs/hero_sheet.png:1mp --concept character --dtype bf16 -o hero_vis
  tela refmod --ref /abs/hero_voice.wav --concept voice --dtype bf16 -o hero_voice

  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --refmod hero_vis:0.8:2 --refmod hero_voice:1.0:1 \
    --size 736x1312 --frames 107 --audio generate --seed 42 \
    --prompt @/abs/hero_speech_prompt.txt -o /abs/hero_speaking.mp4
  ```
- **`Viggle Remake` character swap with zero raw PNG sheets (`0 ms` sheet encode):**
  ```bash
  tela render --preset viggle-remake \
    --checkpoint viggle-remake-swap-int4.safetensors \
    --ref /abs/source.mp4:0.28mp --refmod hero_vis --size 0.57mp --frames 90 --seed 104 \
    --prompt @/abs/remake_swap_prompt.txt -o /abs/remake_refmod.mp4
  ```
- **Load an existing `ComfyUI-MiniMaxH3Mod` `.safetensors` file directly by path:**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --refmod /abs/ComfyUI/models/minimax_refmods/hero_v3.safetensors:0.9:1 \
    --size 736x1024 --frames 73 --audio generate --seed 42 \
    --prompt @/abs/hero_prompt.txt -o /abs/hero.mp4
  ```

## Gotchas & hard limits

- **No `:w<spec>` or `:prompt` on `tela refmod --ref`.** Window scoping and prompt-only guidance apply only to `tela render --ref` (`refmod` needs VAE latents).
- **Write root is always `$TELA_MODELS/refmods/`.** Bare `-o name` writes to `$TELA_MODELS/refmods/<name>.safetensors` (never `$COMFYUI_MODELS`). Bare `--refmod name` searches `$TELA_MODELS/refmods/` first, then `$COMFYUI_MODELS/refmods/`.
- **Required VAEs & low-memory footprint:** `tela refmod` loads only `minimax_h3_video_vae_int8_convrot.safetensors` (image/video refs) and/or `minimax_h3_audio_vae_fp32.safetensors` (audio refs) — no DiT or Qwen3-VL — so it fits in `< 4 GB` VRAM without needing `--vram-budget` and skips raw ref VAE encoding during low-memory `tela render` runs.
- **Audio items inside `v5` bundles:** Auto-skipped when audio is disabled (`--frames 1`, `H3-Image`, or `--audio none`). For `viggle-remake` swaps (`audio=forced`), bake a visual-only `v4` RefMod rather than a `v5` audio+video bundle.
- **Default `--size` for `--refmod`-only renders (no raw `--ref`):** `0.92mp` at `16:9` for video (`1:1` for stills) unless `--size` is passed explicitly.
- **Inside `--shots @storyboard.json`:** Each shot can override CLI `--refmod` with `"refmod": "hero"` or `"refmod": ["hero_vis:1.0:1", "jacket:0.8"]`, or clear it with `"refmod": "none"`.
