# MiniMax-H3 Task: Image-to-Image, Face-Ref Stills & Still Inpainting (`i2i`)

> Prompt format, reference indexing, checkpoint catalog & model quirks: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Generate a new still conditioned on one or more reference images (`--ref`), repaint a masked region of an existing still while locking untouched pixels (`--canvas` + `--mask`), refine a still with partial `--denoise`, or sharpen a face via still `--facefix`.

## Pick your mode

| Goal | Mechanism | Key Flags |
|---|---|---|
| **Native 16.82 MP face-ref / multi-ref still** | `MiniMax-H3-Image` | `--checkpoint minimax-h3-image-int4.safetensors --spark on --ref face.png:640x768 --size 3552x4736` |
| **4–8 MP zero-shot Ref2VA still** | Base `Ref2VA` 25-step Euler | `--sampler euler --steps 25 --shift 3/3 --ref face.png:640x768 --frames 1` |
| **Localized still inpainting (pixel-locked outside mask)** | Latent canvas + RGB luminance mask | `--canvas photo.png --mask edit_mask.png:grow=8:feather=12 --denoise 0.85 --frames 1` |
| **Still `--facefix` crop-and-paste** | Union-bbox crop render + feather paste | `--canvas portrait.png --mask face_mask.png:grow=16:feather=12 --facefix --denoise 0.65 --frames 1` |
| **Whole-image light refinement (no mask)** | Partial latent re-denoise | `--canvas draft.png --denoise 0.55 --frames 1` |

## Exact CLI recipes

### 1. Native 16.82 MP face-ref portrait (`MiniMax-H3-Image`)

Passing `:WxH` (e.g. `:640x768`) or `:Xmp` on an image `--ref` sets a pixel-area cap and scales **down only** while preserving the image's exact aspect ratio (never upscaling, stretching, or cropping). Omitting `:size` on `H3-Image --ref` scales the short edge to `1024..2048` px (`1024` px for Qwen3-VL) for maximum detail; `:640x768` (~0.47 MP) is a fast aspect-preserving token cap with near-identical face fidelity.

```bash
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --spark on \
  --ref /abs/face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt @/abs/portrait_prompt.txt -o /abs/portrait_16mp.png
```

### 2. Multi-ref still (product + surface, or character + outfit)

Pass repeatable `--ref <image>[:WxH|:Xmp]` flags (indexed 1-based in CLI order; see [`../../models/minimax-h3.md`](../../models/minimax-h3.md)).

```bash
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --spark on \
  --ref /abs/perfume_bottle.png:512x512 --ref /abs/travertine_plinth.png:768x768 \
  --size 1728x2368 --seed 77 \
  --prompt "Studio macro photograph of the glass bottle from <Picture 1> resting on the stone plinth from <Picture 2>, crisp window shadows, 90mm lens." \
  -o /abs/perfume_4mp.png
```

### 3. Localized still inpainting (`--canvas` + `--mask`)

**`--mask` contract:** `tela` reads **RGB luminance** (`0.299R + 0.587G + 0.114B`), **ignoring PNG alpha**. White (`255`) = regenerate; Black (`0`) = keep pixel-exact outside the feather band; Gray (`1..254`) = soft blend (auto-enables `--diff-diffusion auto`). Inline modifiers always run in fixed order: **1. `:invert` (`:inv`) → 2. `:grow=<px>` → 3. `:feather=<px>`**.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --canvas /abs/portrait.png --mask /abs/jacket_mask.png:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --frames 1 --seed 42 \
  --prompt "Tailored dark crimson wool coat matching the cool overcast window light." \
  -o /abs/portrait_coat_edit.png
```

### 4. Still `--facefix` crop-and-paste

Crops the mask bounding box with context padding, renders the crop at `--size` (or at least `0.26 MP`), and feathers it seamlessly onto `--canvas`.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --canvas /abs/portrait.png --mask /abs/face_mask.png:grow=16:feather=12 --facefix \
  --denoise 0.65 --ref /abs/face_sheet.png:0.92mp --frames 1 --seed 42 \
  --prompt "Sharp natural skin texture and eyes matching <Picture 1>." \
  -o /abs/portrait_facefix.png
```

## Concrete examples

- **Full-INT8 reference oracle still at 4 MP (`--quant dit=int8 --quant text=int8`):**
  ```bash
  tela render \
    --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
    --quant dit=int8 --quant text=int8 --spark on \
    --sampler euler --steps 25 --shift 3/3 --cfg 1.0 \
    --ref /abs/face.png:640x768 --size 1728x2368 --frames 1 --seed 1494 \
    --prompt "Natural overcast daylight portrait of <Picture 1> inside a stone courtyard, candid 35mm photo." \
    -o /abs/oracle_4mp.png
  ```
- **Light whole-still refinement without a mask (`--denoise 0.55`):**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --canvas /abs/draft.png --denoise 0.55 --frames 1 --seed 99 \
    --prompt "Crisp 35mm candid photograph, fine fabric weave and natural skin texture." \
    -o /abs/refined.png
  ```

## Gotchas & hard limits

- **Stills reject `--ref <video>`, `--first-frame`, `--last-frame`, and `--pins`.**
- **PNG alpha is ignored on `--mask`.** Always supply a black-and-white / grayscale RGB mask; a transparent PNG with black RGB reads as all-black (no edits applied).
- **`--mask` and `--denoise < 1.0` both require `--canvas`.** `--facefix` requires both `--canvas` and `--mask`.
- **Default `--size` when omitted:** Inherits `--canvas` dimensions (rounded to multiples of 32) for inpainting, or matches the first `--ref` image's aspect ratio at `16mp` (`H3-Image`) / `0.92mp` (`Ref2VA`).
- **Saving into a folder (`-o /abs/dir/`):** `H3-Image` and any `-o`/`--name` ending in `.png`/`.jpg`/`.jpeg`/`.webp` auto-set `--frames 1`; pass `--frames 1` explicitly on video checkpoints (`Ref2VA`/`FL2VA`) when `-o` is a folder/omitted and `--name` has no image extension. Missing directories are auto-created; see [`t2i.md`](t2i.md) for `--name` tokens and `.jpg`/`.webp` output.
- **Keep `--image-vae auto`** (`auto`, `off`/`none`, or explicit VAE path) so the 2D Image VAE (`ostris_h3_image_vae_fp16.safetensors`, fallback `minimax_h3_image_vae_fp16.safetensors`) decodes cleanly without 3D patch-grid seams.
