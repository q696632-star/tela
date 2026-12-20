#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from plot_common import (
    BG_PAPER,
    C_INT8,
    C_LIMIT,
    C_NVFP4,
    C_W4A8,
    DOWN_ARROW,
    EDGE_INT8,
    EDGE_NVFP4,
    EDGE_W4A8,
    KNOTS_PDD,
    KNOTS_PIKA,
    add_header_footer,
    add_plate_border,
    apply_theme,
    canonical_prompt,
    git_short_rev,
    gpu_lock,
    load_json,
    query_gpu_info,
    resolve_asset,
    run_tela_render,
    save_figure,
    save_json,
    style_axes,
    wait_gpu_idle,
    warm_file,
)


def _run_modality_arm(
    tela_bin: Path,
    models_dir: Path,
    out_dir: Path,
    tag: str,
    ckpt: Path,
    base_args: list[str],
    common_te: list[str],
    ext: str,
    runs: int,
    env: dict[str, str],
) -> dict[str, Any]:
    warm_s = warm_file(ckpt)
    trials: list[dict[str, Any]] = []
    for run_idx in range(runs):
        out_path = out_dir / f"{tag}_r{run_idx}.{ext}"
        rec = run_tela_render(
            tela_bin,
            models_dir,
            ["--checkpoint", str(ckpt), *base_args, *common_te],
            out_path,
            env=env,
            poll_ms=100,
        )
        out_path.unlink(missing_ok=True)
        rec["run"] = run_idx
        trials.append(rec)
    warm = trials[-1]
    return {
        "dit_s": round(warm["dit_s"], 2),
        "wall_s": round(warm["wall_s"], 2),
        "decode_s": round(warm["decode_s"], 2),
        "ready_s": warm["ready_s"],
        "peak_vram_gib": warm["peak_vram_gib"],
        "ckpt_warm_s": warm_s,
        "trials": trials,
    }


def run_bench(args: argparse.Namespace) -> None:
    tela_bin = Path(args.tela_bin).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir else None
    out_json = Path(args.out_json).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = work_dir / "out"
    cache_dir = work_dir / "cache"
    prompt_dir = work_dir / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)

    dama_sheet = resolve_asset("dama_sheet", assets_dir)
    crush_guide = resolve_asset("guide_crush_3s", assets_dir)
    cara_face = resolve_asset("cara_face", assets_dir)
    milan_img = resolve_asset("dama_milan_cafe", assets_dir)

    prompts: dict[str, tuple[Path, int]] = {}
    for key in ("crush", "cara_bed_whisper", "ig_03_golden_hallway_cara", "milan_cafe_i2v"):
        text, seed = canonical_prompt(key)
        p_path = prompt_dir / f"{key}.txt"
        p_path.write_text(text, encoding="utf-8")
        prompts[key] = (p_path, seed)

    pika_lora = "pika_h3_flex_ref2va_v1_bf16.safetensors"
    common_te = [
        "--text-encoder", args.text_encoder,
        "--quant", f"text={args.text_quant}",
        "--encode-cache", "on",
        "--preview", "auto",
    ]
    env = {"TELA_MODELS": str(models_dir), "TELA_CACHE": str(cache_dir)}
    diff_dir = models_dir / "diffusion_models"

    with gpu_lock():
        wait_gpu_idle()
        gpu = query_gpu_info()
        data: dict[str, Any] = {
            "commit": git_short_rev(),
            "gpu": gpu,
            "attention_mode": "dense (--spark off)",
            "modalities": {},
        }

        crush_p, crush_seed = prompts["crush"]
        ref2va_base = [
            "--quant", "vae-video-dec=int8",
            "--knots", KNOTS_PIKA,
            "--spark", "off",
            "--ref", f"{dama_sheet}:0.92mp",
            "--ref", str(crush_guide),
            "--size", "0.92mp",
            "--frames", "73",
            "--audio", "forced",
            "--seed", str(crush_seed),
            "--prompt", f"@{crush_p}",
        ]
        data["modalities"]["ref2va_3s_dense"] = {
            "int8": _run_modality_arm(tela_bin, models_dir, out_dir, "ref2va_int8", diff_dir / "minimax_h3_ref2va_pruned_int8_convrot.safetensors", ["--quant", "dit=int8", "--lora", f"{pika_lora}:1.0:fold", *ref2va_base], common_te, "mp4", args.runs, env),
            "w4a8": _run_modality_arm(tela_bin, models_dir, out_dir, "ref2va_w4a8", diff_dir / "minimax-h3-ref2va-int4.safetensors", ["--quant", "dit=w4a8", "--lora", f"{pika_lora}:1.0:branch", *ref2va_base], common_te, "mp4", args.runs, env),
            "nvfp4": _run_modality_arm(tela_bin, models_dir, out_dir, "ref2va_nvfp4", diff_dir / "minimax-h3-ref2va-nvfp4.safetensors", ["--quant", "dit=nvfp4", "--lora", f"{pika_lora}:1.0:branch", *ref2va_base], common_te, "mp4", args.runs, env),
        }
        save_json(out_json, data)

        t2v_p, t2v_seed = prompts["cara_bed_whisper"]
        t2v_base = [
            "--quant", "vae-video-dec=int8",
            "--lora", "none",
            "--knots", KNOTS_PIKA,
            "--spark", "off",
            "--size", "736x1312",
            "--frames", "73",
            "--audio", "generate",
            "--seed", str(t2v_seed),
            "--prompt", f"@{t2v_p}",
        ]
        data["modalities"]["t2v_3s_dense"] = {
            "int8": _run_modality_arm(tela_bin, models_dir, out_dir, "t2v_int8", diff_dir / "minimax_h3_fl2va_pruned_int8_convrot.safetensors", ["--quant", "dit=int8", *t2v_base], common_te, "mp4", args.runs, env),
            "w4a8": _run_modality_arm(tela_bin, models_dir, out_dir, "t2v_w4a8", diff_dir / "minimax-h3-fl2va-int4.safetensors", ["--quant", "dit=w4a8", *t2v_base], common_te, "mp4", args.runs, env),
            "nvfp4": _run_modality_arm(tela_bin, models_dir, out_dir, "t2v_nvfp4", diff_dir / "minimax-h3-fl2va-nvfp4.safetensors", ["--quant", "dit=nvfp4", *t2v_base], common_te, "mp4", args.runs, env),
        }
        save_json(out_json, data)

        still_p, still_seed = prompts["ig_03_golden_hallway_cara"]
        still_base = [
            "--image-vae", "auto",
            "--lora", "none",
            "--sampler", "euler",
            "--cfg", "1.0",
            "--knots", KNOTS_PDD,
            "--spark", "off",
            "--ref", f"{cara_face}:640x768",
            "--size", "3552x4736",
            "--frames", "1",
            "--audio", "none",
            "--seed", str(still_seed),
            "--prompt", f"@{still_p}",
        ]
        data["modalities"]["still_16mp_dense"] = {
            "int8": _run_modality_arm(tela_bin, models_dir, out_dir, "still_int8", diff_dir / "minimax_h3_image_pruned_int8_convrot.safetensors", ["--quant", "dit=int8", *still_base], common_te, "png", args.runs, env),
            "w4a8": _run_modality_arm(tela_bin, models_dir, out_dir, "still_w4a8", diff_dir / "minimax-h3-image-int4.safetensors", ["--quant", "dit=w4a8", *still_base], common_te, "png", args.runs, env),
            "nvfp4": _run_modality_arm(tela_bin, models_dir, out_dir, "still_nvfp4", diff_dir / "minimax-h3-image-nvfp4.safetensors", ["--quant", "dit=nvfp4", *still_base], common_te, "png", args.runs, env),
        }
        save_json(out_json, data)

        i2v_p, i2v_seed = prompts["milan_cafe_i2v"]
        i2v_base = [
            "--quant", "vae-video-dec=int8",
            "--lora", "none",
            "--knots", KNOTS_PIKA,
            "--spark", "off",
            "--ref", f"{milan_img}:736x1024",
            "--size", "736x1024",
            "--frames", "73",
            "--audio", "generate",
            "--seed", str(i2v_seed),
            "--prompt", f"@{i2v_p}",
        ]
        data["modalities"]["i2v_3s_dense"] = {
            "int8": _run_modality_arm(tela_bin, models_dir, out_dir, "i2v_int8", diff_dir / "minimax_h3_ref2va_pruned_int8_convrot.safetensors", ["--quant", "dit=int8", *i2v_base], common_te, "mp4", args.runs, env),
            "w4a8": _run_modality_arm(tela_bin, models_dir, out_dir, "i2v_w4a8", diff_dir / "minimax-h3-ref2va-int4.safetensors", ["--quant", "dit=w4a8", *i2v_base], common_te, "mp4", args.runs, env),
            "nvfp4": _run_modality_arm(tela_bin, models_dir, out_dir, "i2v_nvfp4", diff_dir / "minimax-h3-ref2va-nvfp4.safetensors", ["--quant", "dit=nvfp4", *i2v_base], common_te, "mp4", args.runs, env),
        }
        save_json(out_json, data)
    print(f"Saved benchmark JSON: {out_json}")


def render_plot(in_json: Path, out_png: Path) -> None:
    import matplotlib.patches as mpatches
    import numpy as np
    from matplotlib.gridspec import GridSpec

    plt = apply_theme()
    raw = load_json(in_json)
    mods = raw.get("modalities", raw)
    commit = raw.get("commit", raw.get("git_commit", "main"))

    labels = [
        "Ref2VA 3 s · 0.92 MP\n(736×1312 · 73 f · 6-st Dense)",
        "T2V 3 s + Audio · FL2VA\n(736×1312 · 73 f · 6-st Dense)",
        "16.82 MP Still · H3-Image\n(3552×4736 · 6-st PDD Dense)",
        "I2V 3 s + Audio · La Dama\n(736×1024 · 73 f · 6-st Dense)",
    ]
    keys = ("ref2va_3s_dense", "t2v_3s_dense", "still_16mp_dense", "i2v_3s_dense")

    i8_t = [float(mods[k]["int8"]["dit_s"]) for k in keys]
    w4_t = [float(mods[k]["w4a8"]["dit_s"]) for k in keys]
    nv_t = [float(mods[k]["nvfp4"]["dit_s"]) for k in keys]

    i8_v = [float(mods[k]["int8"]["peak_vram_gib"]) for k in keys]
    w4_v = [float(mods[k]["w4a8"]["peak_vram_gib"]) for k in keys]
    nv_v = [float(mods[k]["nvfp4"]["peak_vram_gib"]) for k in keys]

    fig = plt.figure(figsize=(15.4, 6.6), facecolor=BG_PAPER)
    gs = GridSpec(1, 2, width_ratios=[1.15, 0.95], wspace=0.14, left=0.155, right=0.978, top=0.735, bottom=0.145)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    style_axes(
        ax1,
        grid_axis="x",
        title="(a) Apples-to-Apples Dense Compute Speed (INT8 vs W4A8 vs NVFP4)",
        xlabel=f"DiT Compute Time, seconds ({DOWN_ARROW} lower is better)",
    )
    style_axes(
        ax2,
        grid_axis="x",
        title="(b) Peak VRAM Footprint (NVFP4 & W4A8 Save 7–8 GiB)",
        xlabel=f"Peak GPU VRAM, GiB · 100 ms nvidia-smi ({DOWN_ARROW} lower is better)",
    )

    y = np.arange(len(labels))[::-1] * 1.18
    bh = 0.27
    offs = (bh + 0.03, 0.0, -(bh + 0.03))
    max_t = max(max(i8_t), max(w4_t), max(nv_t))

    for idx in range(len(labels)):
        yi = y[idx]
        t_vals = (i8_t[idx], w4_t[idx], nv_t[idx])
        v_vals = (i8_v[idx], w4_v[idx], nv_v[idx])
        cols = (C_INT8, C_W4A8, C_NVFP4)
        edges = (EDGE_INT8, EDGE_W4A8, EDGE_NVFP4)
        for b_i, (tv, vv, off, col, ec) in enumerate(zip(t_vals, v_vals, offs, cols, edges)):
            yb = yi + off
            ax1.barh(yb, tv, height=bh, color=col, edgecolor=ec, linewidth=0.7, zorder=3)
            t_lbl = f"{tv:.2f} s" if b_i == 0 else f"{tv:.2f} s ({i8_t[idx] / tv:.2f}×)"
            ax1.text(tv + max_t * 0.015, yb, t_lbl, va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)

            ax2.barh(yb, vv, height=bh, color=col, edgecolor=ec, linewidth=0.7, zorder=3)
            if b_i == 0:
                v_lbl = f"{vv:.1f} GiB"
            else:
                pct = (vv / i8_v[idx] - 1.0) * 100.0
                v_lbl = f"{vv:.1f} GiB ({pct:.0f}%)"
            ax2.text(vv + 0.4, yb, v_lbl, va="center", ha="left", fontsize=7.8, fontweight="bold", color=col)

    ax2.axvline(16.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
    ax2.text(16.0, y[0] + 0.56, "16 GiB GPU", ha="center", va="bottom", fontsize=7.2, color="#475569", fontweight="bold")
    ax2.axvline(24.0, color=C_LIMIT, linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
    ax2.text(24.35, y[-1] - 0.05, "24 GiB\nceiling", ha="left", va="center", fontsize=7.4, color=C_LIMIT, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_ylim(y[-1] - 0.58, y[0] + 0.78)
    ax1.set_xlim(0, max_t * 1.35)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(0, 31.2)
    ax2.set_xticks([0, 6, 12, 16, 20, 24])
    ax2.set_xticklabels(["0", "6", "12", "16", "20", "24 GiB"], fontsize=8.2)

    leg_handles = [
        mpatches.Patch(facecolor=C_INT8, edgecolor=EDGE_INT8, label="tela INT8 Oracle (21.0 GB · Dense)"),
        mpatches.Patch(facecolor=C_W4A8, edgecolor=EDGE_W4A8, label="tela Calib W4A8 (11.8 GB · Universal)"),
        mpatches.Patch(facecolor=C_NVFP4, edgecolor=EDGE_NVFP4, label="tela Calib NVFP4 (12.8 GB · Blackwell sm_120)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.55, 0.848), ncol=3, fontsize=8.1, frameon=True)

    add_header_footer(
        fig,
        title="Blackwell RTX PRO 6000 (sm_120) · Speed & Peak VRAM Across Modalities (INT8 vs W4A8 vs NVFP4)",
        subtitle="Rented NVIDIA RTX PRO 6000 Blackwell (sm_120, CUDA 12.9) · Identical Dense attention (--spark off), prompts, seeds, and VAEs · Zero mixed GPUs, zero estimates.",
        footer_left="Conservative dense floor (--spark off on all three modes; enabling --spark on further accelerates video and 16.82 MP stills). NVFP4 uses SmoothQuant + AWQ + rank-32 SVDQuant + Four Over Six.",
        footer_right=f"sfumato-ai/tela ({commit}) · Blackwell sm_120",
    )
    add_plate_border(fig)
    save_figure(fig, out_png)
    print(f"Saved plot: {out_png} ({out_png.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark and plot Blackwell sm_120 4-modality INT8 vs W4A8 vs NVFP4.")
    ap.add_argument("--bench", action="store_true", help="Run Blackwell GPU benchmark and write JSON.")
    ap.add_argument("--plot", type=Path, help="Render 300-DPI PNG from benchmark JSON.")
    ap.add_argument("--out-json", type=Path, default=Path("metrics_blackwell_nvfp4.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/assets/fig_blackwell_nvfp4.png"))
    ap.add_argument("--tela-bin", default="tela")
    ap.add_argument("--models-dir", default="/vol/models")
    ap.add_argument("--assets-dir", default="/vol/assets")
    ap.add_argument("--text-encoder", default="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    ap.add_argument("--text-quant", default="nvfp4a8")
    ap.add_argument("--work-dir", default="/tmp/tela_bench_blackwell")
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    if not args.bench and not args.plot:
        ap.error("Specify --bench and/or --plot <json>")
    if args.bench:
        run_bench(args)
    if args.plot:
        render_plot(args.plot, args.out_png)


if __name__ == "__main__":
    main()
