# MiniMax-H3 Task: Text-to-Video + Audio & Talking-Head Speech (`t2v`)

> Prompt format, mandatory speech syntax, `17k + 5` frame cadence & official knots: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Generate a brand-new video with synchronized 32 kHz stereo audio or talking-head speech from text alone (`FL2VA`, `AnyFlow 2.0 T2VA`, `FastH3 Omni`, or decoder-free `pi-H3 1.5`).

## Pick your mode

| Mode | Checkpoint / Preset | Schedule | Best For |
|---|---|---|---|
| **25-step Base `FL2VA` + Speech** | `minimax-h3-fl2va-int4.safetensors` (or INT8) | `euler`, `--steps 25 --shift 6/3` | Highest T2V & talking-head speech quality; 50/50 resident up to 25 s |
| **8-step LightX2V Turbo `FL2VA`** | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + LightX2V LoRA | `euler`, `--shift 6/3`, 8-step knots | Fast high-res T2V (`:branch` if using INT4 FL2VA) |
| **4-step Apache-2.0 `AnyFlow 2.0 T2VA`** | `--preset anyflow2-t2va` + FL2VA `--checkpoint` | Auto 4-step `euler`, `shift=12/3` (`--steps 6`/`8` supported) | Fastest Apache-2.0 T2V + audio |
| **2/4-step Decoder-Free `pi-H3 1.5` DWD** | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + `--dwd-adapter` | `piflow`, `--steps 4 --shift 12/3` | Zero Video VAE decode overhead (single-pass INT8/BF16 only) |
| **8-step `FastH3 Omni`** | `fasth3_omniref_8step_pruned_int8_convrot.safetensors` | Auto 32-bin PDD `euler`, `--steps 8 --shift 6/3` | Fast native video + audio PDD checkpoint |

## Exact CLI recipes

### 1. 25-step Base `FL2VA` T2V + synchronized speech (15 s)

Combine `--spark on` and `--step-cache tea` to speed up 25-step base renders cleanly. Write spoken scripts in `@/abs/speech_prompt.txt` following [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

```bash
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --sampler euler --steps 25 --shift 6/3 --cfg 1.0 \
  --size 736x1312 --frames 362 --audio generate --seed -1 \
  --prompt @/abs/speech_prompt.txt -o /abs/t2v_speech_15s.mp4
```

### 2. 8-step LightX2V Turbo `FL2VA` T2V

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @/abs/t2v_prompt.txt -o /abs/t2v_8step.mp4
```

*(Append `:branch` to the LightX2V LoRA if using `minimax-h3-fl2va-int4.safetensors`.)*

### 3. 4-step `AnyFlow 2.0 T2VA` (`--preset anyflow2-t2va`)

`anyflow2-t2va` has no default checkpoint — always pass `--checkpoint`. On INT4/NVFP4 checkpoints, pass `--lora none` first to clear the preset's `:fold` entry before adding `:branch`.

```bash
# INT8 base (folds LoRA at 0 ms overhead)
tela render --preset anyflow2-t2va \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @/abs/t2v_prompt.txt -o /abs/anyflow2_t2v.mp4

# INT4 base (--lora none clears preset :fold first; optional --steps 6)
tela render --preset anyflow2-t2va \
  --checkpoint minimax-h3-fl2va-int4.safetensors \
  --lora none --lora anyflow2_h3_t2va_33b_4step_bf16.safetensors:1.0:branch \
  --steps 6 --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @/abs/t2v_prompt.txt -o /abs/anyflow2_t2v_int4.mp4
```

### 4. Decoder-free `pi-H3 1.5` 4-step DWD (0 Video VAE) & `FastH3 Omni`

```bash
# pi-H3 1.5 DWD (INT8/BF16 FL2VA base, single-pass only; works with --steps 2, 4, or 8)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --spark on \
  --sampler piflow --steps 4 --shift 12/3 --cfg 1.0 \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --audio generate --seed 3003 \
  --prompt @/abs/coastal_prompt.txt -o /abs/amalfi_dwd.mp4

# FastH3 Omni 8-step PDD (auto-detects 32-bin video_out + audio_out heads)
tela render \
  --checkpoint fasth3_omniref_8step_pruned_int8_convrot.safetensors --spark on \
  --size 736x1312 --frames 73 --steps 8 --shift 6/3 \
  --audio generate --seed 42 --prompt @/abs/omni_prompt.txt -o /abs/fasth3_omni.mp4
```

*(For `pi-H3 1.5` with the Video VAE instead of DWD, replace `--dwd-adapter ...` with `--lora pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors`.)*

## Concrete examples

- **Fast 5-second widescreen ambient T2V (`124 f` = `5.2 s`) with lossless CRF:**
  ```bash
  tela render \
    --checkpoint minimax-h3-fl2va-int4.safetensors --spark on \
    --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:branch \
    --sampler euler --cfg 1.0 --shift 6/3 \
    --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
    --size 1280x704 --frames 124 --audio generate --crf 12 --seed 7 \
    --prompt @/abs/rainy_street_prompt.txt -o /abs/rainy_street.mp4
  ```
- **Convert an upstream AnyFlow 2.0 `.pt` checkpoint to `tela` `.safetensors`:**
  ```bash
  python3 scripts/convert_anyflow2.py upstream_anyflow2_t2va.pt \
    "$TELA_MODELS/loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors"
  ```

## Gotchas & hard limits

- **Never run 6-step `lcm` with `--lora none`.** Undistilled base checkpoints need `--sampler euler --steps 25` (or `32` with `--cfg 4.5`) and `--shift 6/3`.
- **Default `--size` for pure T2V when omitted:** `0.92mp` (~720p, multiples of 32) at `16:9`.
- **DWD (`--dwd-adapter`) requires an INT8/BF16 base checkpoint and single-pass rendering** (fails on INT4/NVFP4 or with `--window-frames`).
- **MP4 encoding defaults:** `libx264` `--crf 16` (`0` = lossless, `0..51`) and `--pix-fmt yuv420p` (`yuv444p` for full chroma).
- **For clips longer than VRAM allows in single-pass**, see [`long-video.md`](long-video.md); for tight VRAM/RAM budgets, see [`../low-vram-ram.md`](../low-vram-ram.md).
