# RefMods: Freezing a Visual Concept in Latent Space

A LoRA modifies model weights to teach a network a new subject. Training one takes hundreds of gradient steps and produces a checkpoint that only works with one backbone.

A **RefMod** takes a different route. It leaves every weight in the diffusion transformer untouched. Instead, it freezes the exact latent tokens the 3D Video VAE produces for an image, video clip, or audio track into a small `.safetensors` file, typically `200` to `550 KB`. You encode a character sheet once in under a second and reuse that single file across any resolution, aspect ratio, edit mask, or multi-shot storyboard at `0.0 ms` of VAE reference encoding time.

`tela` supports RefMods natively through `tela refmod` and `tela render --refmod`, with full format compatibility with [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod).

---

## 1. What a RefMod Actually Is

Picture what happens every time you pass a raw image with `--ref dama_sheet.png` into [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3).

1. `tela` loads the 2.4B 3D Video VAE encoder onto the GPU.
2. The encoder compresses the RGB pixels down by `16×` spatially into a compact 24-channel latent grid of shape `[1, 24, T, H_lat, W_lat]`. For a single image, `T = 1`.
3. The diffusion transformer (DiT) splits that grid into `2×2` patches. Each patch becomes one visual token covering `32×32` source pixels.
4. The original PNG pixels are thrown away. The DiT never looks at RGB pixels at all; it only attends to those latent tokens.

When you run ten prompts with the same character sheet, you repeat steps 1 and 2 ten times to produce the exact same array of floating-point numbers.

A RefMod stops that repetition at the source. `tela refmod` runs the Video VAE encoder once, writes the `[1, 24, T, H_lat, W_lat]` tensor plus a small JSON header into `$TELA_MODELS/refmods/<name>.safetensors`, and exits. For our `3328×2496` *La Dama* turnaround sheet encoded at `:1.0mp`, the result is a `[1, 24, 1, 56, 74]` FP32 tensor:

```text
3328 × 2496 RGB PNG (8.1 MB)
        │
        ▼   3D Video VAE encode once (650.8 ms on RTX 4090)
[1, 24, 1, 56, 74] latent grid  =  1,036 DiT tokens  =  389 KB .safetensors
        │
        ▼   Every future render: 0.0 ms VAE ref-encode
```

Because the file holds the latent tensor itself, you never need the original PNG at render time, and you never load the Video VAE encoder unless the render also has a `--first-frame`, `--canvas`, or guide video.

---

## 2. The 3D RoPE Resolution Question

A natural question comes up immediately: if `la_dama_1mp.safetensors` stores a `56 × 74` latent grid (a roughly 4:3 shape), does that lock your outputs to 4:3? Do you need to bake a separate 16:9 file for widescreen and a 9:16 file for vertical video?

**No. You bake a RefMod once and reuse it at any output resolution or aspect ratio.**

The exact same `389 KB` `la_dama_1mp.safetensors` generated both the `1344×768` widescreen 16:9 Venice clip and the `864×1184` vertical 9:16 Milan Café edit in the showcase below. To see why that works cleanly without stretching or distortion, look at how MiniMax-H3 assigns 3D Rotary Position Embeddings (RoPE) in [`native/src/models/h3/pack.cpp`](../native/src/models/h3/pack.cpp).

Every token in the DiT sequence carries a 3D coordinate `(t, y, x)`:

```text
Time axis t ───────────────────────────────────────────────────────────────────▶

  [ Text tokens ]   [ RefMod 1 ]        [ RefMod 2 ]        [ Target Audio + Video ]
   t = 0 .. L-1      t = t_r1            t = t_r2            t = t_out .. t_out + T
   y = 0, x = 0      (y_r1, x_r1)        (y_r2, x_r2)        (y_out, x_out)
                     own aspect grid     own aspect grid     any output aspect grid
```

```mermaid
flowchart LR
  Text["Text Prompt<br/>t = 0..L-1"] --> RM1["RefMod 1 (la_dama_1mp)<br/>t = t_r1 · 56x74 latent"]
  RM1 --> RM2["RefMod 2 (vanellope)<br/>t = t_r2 · 44x16x16 latent"]
  RM2 --> Out["Target Video + Audio<br/>t = t_out · 16:9 or 9:16"]
```

Now zoom in on the spatial coordinates `(y, x)` of any visual frame with latent height `H` and width `W`. MiniMax-H3 normalizes both axes by the geometric mean `sqrt(H · W)`:

```text
r_h = H / sqrt(H · W) = sqrt(H / W)
r_w = W / sqrt(H · W) = sqrt(W / H)

y_i = ( i * (r_h / n_h) + (1 - r_h) / 2 ) * 32       for i = 0 .. n_h - 1
x_j = ( j * (r_w / n_w) + (1 - r_w) / 2 ) * 32       for j = 0 .. n_w - 1
```

Notice the invariant hiding inside those two lines: `r_h · r_w = 1` for every rectangle, no matter how many pixels it has. Every frame is mapped onto a unit-area rectangle centered at `(16, 16)` in RoPE space, whether it is a `56 × 74` RefMod, a `48 × 84` widescreen 16:9 video, or a `74 × 54` vertical 9:16 video.

- Along time `t`, each RefMod sits in its own earlier slice right before the target video, never colliding with target frames.
- Across space `(y, x)`, self-attention lets every target patch attend freely to every RefMod patch using relative 3D RoPE angles, regardless of whether the target grid has a different height, width, or aspect ratio.

### What Bake-Time Resolution Actually Controls

If bake-time size does not constrain your output aspect ratio, what does passing `--ref sheet.png:1.0mp` versus `:0.5mp` to `tela refmod` actually change?

It controls the **detail budget** frozen inside the file: how many `32×32`-pixel patch tokens describe the subject, and how many conditioning tokens get prepended to every DiT step.

| Baked Asset | Bake Spec / Source | Latent Shape `[C, T, H, W]` | DiT Tokens | File Size | Trade-Off |
|---|---|---|---:|---:|---|
| `character_05mp.safetensors` | `--ref sheet.png:0.5mp` | `[24, 1, 40, 52]` | `520` | `~195 KB` | Fastest attention; ideal for simple props or distant subjects |
| `la_dama_1mp.safetensors` | `--ref sheet.png:1.0mp` | `[24, 1, 56, 74]` | `1,036` | `389 KB` | Crisp facial identity, jewelry, and fabric weave across 1.0 MP renders |
| `vanellope_example.safetensors` | ComfyUI `500`-step pooled `v2` | `[24, 44, 16, 16]` | `2,816` | `529 KB` | Multi-view animated character distilled from 4 images + 3 videos |

A `1.0mp` image RefMod adds `1,036` tokens to a `1344×768` 73-frame sequence of roughly `18,000` target tokens, which is about 5% extra sequence length and practically free under Spark-H3 sparse attention.

---

## 3. How Strength Control Works Geometrically

Suppose you want `la_dama_1mp` at 50% strength so the model keeps her wardrobe palette and silhouette while changing lighting or facial expression freely.

The naive impulse is to scale the latent tensor:

```text
z_naive = s * z
```

Try that in a 3D Video VAE latent space and the output degrades into flat gray mud. Why? Because the valid latents learned by the VAE do not fill all of `R^(24 × H × W)` uniformly; they live near a curved manifold with tight channel means and variances. Shrinking a latent vector toward the origin pulls it off that manifold rather than making the visual concept softer.

To stay on the manifold, `tela` follows the exact geometric weakening method introduced by [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) in [`native/src/models/h3/refmod.cpp`](../native/src/models/h3/refmod.cpp):

1. Compute a spatially low-pass blurred copy `blur(z)` by area-averaging each `[H, W]` channel plane down by a factor of `8` (`sh = max(1, H / 8)`, `sw = max(1, W / 8)`) and bilinearly upsampling back to `[H, W]`. For audio RefMods, `blur_audio` applies the same `8×` average pool and linear upsample along the 1D time axis.
2. Interpolate linearly between the sharp latent and the low-pass blurred latent:

```text
z' = s * z + (1 - s) * blur(z)
```

Think of `blur(z)` as a smooth, low-frequency sibling of `z` that still sits on the VAE manifold. It preserves local channel statistics, dominant colors, and coarse layout while erasing fine edges, facial micro-geometry, and fabric weave.

```text
s = 1.00  (fully_preserved)      Sharp latent z: tight face, hairline, jewelry, and wardrobe lock
s = 0.70  (partially_preserved)  Softens fine texture; freer lighting, camera angle, and expression
s = 0.40  (attribute_transfer)   Borrows color palette, costume cues, and mood without strict face lock
s = 0.15  (weak_reference)       Broad chromatic and compositional hint only
```

Two additional controls build directly on the same on-manifold interpolation:

| Control | How It Works | Effect |
|---|---|---|
| Spatial mask (`tela refmod --mask mask.png`) | Downsamples the grayscale mask onto `[H, W]` and blends `z' = m · z + (1 - m) · blur(z)` per latent cell | Foreground subject stays sharp while masked background turns into soft on-manifold context |
| Temporal curves (`retention`, `frame_curve`) | Modulates `s(t)` across a multi-frame video or audio RefMod using 5 directions and 11 easing shapes | Fades a reference concept in at the start, middle, or end of a clip |

At render time, attach strength and optional token copies directly to the `--refmod` argument:

```bash
--refmod la_dama_1mp              # strength 1.0, 1 copy
--refmod la_dama_1mp:0.70         # on-manifold blur weakening at s = 0.70
--refmod vanellope_example:0.85   # upstream ComfyUI v2 RefMod at s = 0.85
--refmod la_dama_1mp:1.0:2        # repeat the RefMod tokens 2x (1..10 copies) for heavier pull
```

---

## 4. File Format & `ComfyUI-MiniMaxH3Mod` Interoperability

Bare names resolve inside `$TELA_MODELS/refmods/` (`~/.tela/models/refmods/` by default; `.safetensors` is appended automatically). Passing a relative or absolute path loads or saves directly at that path.

`tela` reads and writes the exact `.safetensors` schema defined by [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod):

| Format | Trigger in `tela refmod` | Tensor Key(s) & Shape | Metadata Key | Interop |
|---|---|---|---|---|
| **Single (`v1`–`v4`)** | 1 `--ref` input (writes `v4`) | `latent`: `[1, 24, T, H, W]` visual or `[1, 32, 2, T]` audio | `__metadata__.refmod_meta` (or sidecar `.json`) | Reads ComfyUI `v1`–`v4` (`F32`/`F16`/`BF16`) including pooled `v2` video RefMods |
| **Bundle (`v5`)** | 2 to 256 `--ref` inputs (writes `v5`) | `ref_0` .. `ref_N-1` (mixed image, video, and audio items) | `__metadata__.refmod_meta` with `"kind": "bundle"` and `"members": [...]` | 1:1 compatible with `ComfyUI-MiniMaxH3Mod` v5 bundles |

Files baked with `tela refmod` drop straight into ComfyUI's `models/refmods/` folder. Community RefMods published for `ComfyUI-MiniMaxH3Mod`, such as [`mods/vanellope_example.safetensors`](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod/blob/main/mods/vanellope_example.safetensors), drop straight into `~/.tela/models/refmods/` with zero conversion.

```bash
# Bake a single 1.0 MP character RefMod (writes v4 to ~/.tela/models/refmods/la_dama_1mp.safetensors)
tela refmod \
  --ref dama_sheet_final.png:1.0mp \
  --name "La Dama (1.0 MP)" \
  --concept character \
  -o la_dama_1mp

# Bake a multi-item v5 bundle (character sheet + voice clip, stored in FP16)
tela refmod \
  --ref dama_sheet_final.png:1.0mp \
  --ref dama_voice.wav \
  --name "La Dama Character + Voice" \
  --dtype f16 \
  -o la_dama_bundle
```

Optional bake flags on `tela refmod`: `--mask <path>` (blur background), `--concept <type>`, `--description <text>`, `--retention <0..1|fully_preserved|partially_preserved|attribute_transfer|weak_reference>`, and `--dtype f32|f16|bf16`.

---

## 5. Four 1.0 MP Production Recipes

All four recipes below were measured on an idle RTX 4090 using `tela v0.4.27`, the 11.8 GB `minimax-h3-ref2va-int4.safetensors` checkpoint (`--quant dit=w4a8`, `--spark on`, 50/50 blocks resident, `heap_parks=0`), and the single `389 KB` `la_dama_1mp.safetensors` baked once in `650.8 ms`.

Click any preview GIF to open the full 1.0 MP MP4 with 32 kHz stereo AAC audio on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).

### Recipe 1 · Pure 1.0 MP Character Consistency (16:9 Widescreen)

Zero raw `--ref` images are passed. `la_dama_1mp.safetensors` feeds `1,036` pre-encoded tokens straight into the DiT at `0.0 ms` of VAE reference encoding time.

| Input Sheet (Baked Once · `389 KB`) | 1.0 MP Output · Venice Canal (`1344×768`, 73 f + audio) |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_sheet_final.jpg" height="215" alt="La Dama input character sheet">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png)<br>Baked once in `650.8 ms` → `la_dama_1mp.safetensors` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_refmod_1mp_venice.gif" height="215" alt="La Dama 1.0 MP pure RefMod Venice canal">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_refmod_1mp_venice.mp4)<br>Total **`24.4 s`** · DiT `19.9 s` · `0.0 ms` ref-encode |

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod la_dama_1mp \
  --size 1344x768 --frames 73 --audio generate --seed 42 \
  --prompt "A Renaissance Italian noblewoman walking along a sunlit Venetian canal promenade as a gondolier glides past on emerald water, 35mm cinema lens, ambient canal water and Venetian bells." \
  -o dama_refmod_1mp_venice.mp4
```

### Recipe 2 · 1.0 MP Localized Video Inpaint + Same RefMod (9:16 Vertical)

Here we reuse the **exact same** `389 KB` `la_dama_1mp.safetensors` on a vertical `864×1184` clip. First we animate a Milan piazza café still (`56` frames, `Total 22.1 s`). Next we paint a static mask covering only the white ermine's path (`6.8%` of the frame, `feather=16` px) and run `--canvas` + `--mask` + `--refmod la_dama_1mp` to swap the ermine for a ginger tabby kitten while locking La Dama and the piazza untouched.

Outside the 16 px feather band, the edited video matches the original frame-by-frame at **`42.60 dB`** mean PSNR (`41.50 dB` worst frame across all 56 frames). PSNR measures pixel similarity in decibels where higher is closer; above `38 dB` looks visually identical and `42` to `44 dB` is the H.264 CRF 16 re-encode floor. Inside the mask, PSNR drops to `10.64 dB`, confirming the ermine is fully replaced by the kitten.

| Base 1.0 MP Clip (`864×1184`, 56 f) | Surgical Mask (`6.8%` area, `feather=16`) | Inpainted Output (`--canvas` + `--refmod`) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_base.gif" height="230" alt="Base Milan cafe 1.0 MP clip">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_base.mp4)<br>Total `22.1 s` · white ermine on marble table | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/overlay_ermine.jpg" height="230" alt="Mask overlay covering ermine path">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/overlay_ermine.jpg)<br>Red region edited · La Dama 100% outside | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_edit.gif" height="230" alt="Inpainted ginger kitten output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_edit.mp4)<br>Total **`24.3 s`** · **`42.60 dB`** outside mask |

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas dama_cafe_1mp_base.mp4 --mask mask_ermine.png:feather=16 --denoise 1.0 \
  --refmod la_dama_1mp \
  --size 864x1184 --frames 56 --audio generate --seed 42 \
  --prompt "A Renaissance Italian noblewoman raising a white porcelain espresso cup at a golden-hour Milan piazza cafe table beside a fluffy ginger tabby kitten blinking curiously on the marble tabletop." \
  -o dama_cafe_1mp_edit.mp4
```

### Recipe 3 · 1.0 MP Multi-RefMod Stacking + `ComfyUI-MiniMaxH3Mod` Compatibility

Pass `--refmod` multiple times to put two independent subjects in the same scene. Here `tela` stacks our `389 KB` `v4` image RefMod `la_dama_1mp` (`1,036` tokens) with upstream [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod)'s `529 KB` `v2` pooled video RefMod [`vanellope_example.safetensors`](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod/blob/main/mods/vanellope_example.safetensors) at strength `0.85` (`2,816` tokens) for `3,852` total RefMod tokens and `0.0 ms` of VAE reference encoding.

| Stacked 1.0 MP Output · `la_dama_1mp` + `vanellope_example:0.85` (`1344×768`, 73 f + audio) |
|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_vanellope_1mp_stack.gif" width="480" alt="La Dama and Vanellope meeting at an Italian piazza gelato stand">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_vanellope_1mp_stack.mp4)<br>Total **`33.5 s`** · DiT `29.0 s` · `3,852` tokens (`v4` tela + `v2` ComfyUI) · `0.0 ms` ref-encode |

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod la_dama_1mp --refmod vanellope_example.safetensors:0.85 \
  --size 1344x768 --frames 73 --audio generate --seed 42 \
  --prompt "A Renaissance Italian noblewoman in a burgundy velvet and slate-blue brocade gown with a thin black forehead headband and black pearl necklace standing beside a cheerful animated cartoon girl with dark hair full of colorful candy sprinkles wearing a mint green hoodie at a sunlit Italian piazza gelato stand, both smiling and chatting warmly together as the noblewoman hands her a pistachio gelato cone, 35mm cinema lighting, shallow depth of field, ambient Italian piazza chatter and fountain water." \
  -o dama_vanellope_1mp_stack.mp4
```

### Recipe 4 · 1.0 MP Multi-Shot Storyboard (`--shots @storyboard.json`)

Pass `--shots @storyboard.json` to render a multi-scene cut in a single `tela` process with zero checkpoint reloads, zero heap parks, and warm Qwen3-VL prefix reuse on shot 2. Setting `"chain": false` on shot 2 triggers a clean hard cut from Venice to Milan while `la_dama_1mp` keeps the subject's face, headband, necklace, and gown locked across both locations.

| 1.0 MP 2-Shot Cut · Venice Canal → Milan Piazza Café (`1344×768`, 146 f / 6.1 s + audio) |
|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_2shot_1mp.gif" width="480" alt="La Dama 2-shot 1.0 MP storyboard Venice to Milan cafe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_2shot_1mp.mp4)<br>Shot 1 `29.6 s` + Shot 2 `29.5 s` (`59.0 s` render) · `0` weight reloads · `0` heap parks · `0.0 ms` ref-encode |

```json
[
  {
    "prompt": "A Renaissance Italian noblewoman in a burgundy velvet and slate-blue brocade gown with a thin black forehead headband and black pearl necklace walking along a sunlit Venetian canal stone promenade as a gondolier glides past on emerald water, warm afternoon sunlight, 35mm cinema lens, gentle canal water lapping and distant Venetian bells.",
    "frames": 73,
    "seed": 42,
    "refmod": ["la_dama_1mp"]
  },
  {
    "prompt": "The same Renaissance Italian noblewoman in her burgundy velvet and slate-blue brocade gown with a thin black forehead headband and black pearl necklace seated at a marble bistro table in a golden-hour Milan piazza cafe, lifting a white porcelain espresso cup with a gentle smile, warm late-afternoon rim light, 35mm cinema lens, soft Italian cafe ambience and clinking porcelain.",
    "frames": 73,
    "seed": 77,
    "chain": false,
    "refmod": ["la_dama_1mp"]
  }
]
```

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --shots @storyboard_dama_1mp.json \
  --size 1344x768 --audio generate \
  -o dama_2shot_1mp.mp4
```

---

## 6. Performance Summary & Current Limits

Measured on RTX 4090 (`dit=w4a8`, `--spark on`, `50/50` blocks resident, `heap_parks=0`):

| Task | Output Resolution | Frames / Duration | RefMod Tokens | VAE Ref-Encode | DiT Time | Total Render |
|---|---|---:|---:|---:|---:|---:|
| **1 · Pure RefMod (Venice, 16:9)** | `1344×768` (`0.98 MP`) | `73 f` (`3.0 s`) | `1,036` | `0.0 ms` | `19.9 s` | **`24.4 s`** |
| **2 · Localized Inpaint + RefMod (Milan, 9:16)** | `864×1184` (`0.98 MP`) | `56 f` (`2.3 s`) | `1,036` | `0.0 ms` | `14.4 s` | **`24.3 s`** |
| **3 · Stacked `v4` + ComfyUI `v2` (Piazza, 16:9)** | `1344×768` (`0.98 MP`) | `73 f` (`3.0 s`) | `3,852` | `0.0 ms` | `29.0 s` | **`33.5 s`** |
| **4 · 2-Shot Storyboard (Venice → Milan, 16:9)** | `1344×768` (`0.98 MP`) | `146 f` (`6.1 s`) | `1,036` / shot | `0.0 ms` | `50.0 s` | **`59.0 s`** |

**Viggle Remake + `--refmod`:** Passing `--refmod <name>` with `--preset viggle-remake` works directly with zero raw character sheet PNG (`0.0 ms` sheet encode) — [`geometry.cpp`](../native/src/models/h3/geometry.cpp), [`codecs.cpp`](../native/src/models/h3/codecs.cpp), and [`pack.cpp`](../native/src/models/h3/pack.cpp) count visual RefMods cleanly alongside `--ref` sheets. Example: `tela render --preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 --ref source.mp4:0.28mp --refmod la_dama_1mp --size 0.57mp --prompt @prompt.txt -o swap.mp4`.
