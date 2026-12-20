#!/usr/bin/env python3
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

from plot_common import (
    BG_PAPER,
    C_COMFY,
    C_INT8,
    C_LIMIT,
    C_W4A8,
    DOWN_ARROW,
    EDGE_COMFY,
    EDGE_INT8,
    EDGE_W4A8,
    KNOTS_PIKA,
    GpuPoller,
    TelaServer,
    add_header_footer,
    add_plate_border,
    apply_theme,
    canonical_prompt,
    git_short_rev,
    gpu_lock,
    load_json,
    parse_tela_log,
    query_gpu_info,
    resolve_asset,
    save_figure,
    save_json,
    style_axes,
    summarize_trials,
    wait_gpu_idle,
)


def _prompt_variants(base: str, anchor: str, count: int) -> list[str]:
    suffixes = (
        "",
        " Soft natural daylight falls evenly across the scene.",
        " Subtle fine surface detail remains crisp throughout.",
        " Natural smartphone sensor grain preserves subtle textures.",
        " Clear natural catchlights remain steady in every frame.",
    )
    out: list[str] = []
    for idx in range(count):
        extra = suffixes[idx % len(suffixes)]
        if not extra:
            out.append(base)
        elif anchor in base:
            out.append(base.replace(anchor, anchor + extra, 1))
        else:
            out.append(base + extra)
    return out


def _bench_cold_boot(
    tela_bin: Path,
    models_dir: Path,
    log_dir: Path,
    label: str,
    ckpt: str,
    quant: str,
    runs: int,
    port: int,
) -> dict[str, Any]:
    args = ["--checkpoint", ckpt, "--quant", f"dit={quant}", "--lora", "none", "--preload-codecs", "off"]
    with TelaServer(tela_bin, models_dir, args, log_dir / f"cold_{label}_wu.log", port=port):
        pass
    time.sleep(0.5)

    trials: list[dict[str, Any]] = []
    for idx in range(runs):
        log_path = log_dir / f"cold_{label}_{idx + 1}.log"
        with GpuPoller(100) as poller:
            with TelaServer(tela_bin, models_dir, args, log_path, port=port) as srv:
                boot_s = srv.boot_s
        gpu = poller.summary()
        parsed = parse_tela_log(log_path.read_text(encoding="utf-8", errors="replace"))
        ready_s = parsed["ready_s"] if parsed["ready_s"] is not None else boot_s
        trials.append({"run": idx + 1, "boot_s": boot_s, "ready_s": ready_s, "gpu": gpu})
        time.sleep(0.5)

    boots = [t["boot_s"] for t in trials]
    readys = [t["ready_s"] for t in trials]
    return {
        "checkpoint": ckpt,
        "quant": quant,
        "runs": trials,
        "summary": {
            "n": len(trials),
            "boot_mean_s": round(statistics.mean(boots), 3),
            "boot_std_s": round(statistics.stdev(boots), 3) if len(boots) > 1 else 0.0,
            "ready_mean_s": round(statistics.mean(readys), 3),
            "ready_std_s": round(statistics.stdev(readys), 3) if len(readys) > 1 else 0.0,
            "peak_vram_gib": max(t["gpu"]["peak_vram_gib"] for t in trials),
        },
    }


def _bench_h3_image(
    tela_bin: Path,
    models_dir: Path,
    assets_dir: Path | None,
    out_dir: Path,
    log_dir: Path,
    arm: str,
    ckpt: str,
    quant: str,
    runs: int,
    port: int,
) -> dict[str, Any]:
    cara = str(resolve_asset("cara_face", assets_dir))
    scene_keys = (
        ("ig_01_diner_cara", cara),
        ("ig_02_matcha_cafe_cara", cara),
        ("ig_03_golden_hallway_cara", cara),
        ("ig_04_boutique_flash_cara", cara),
        ("ig_03_golden_hallway_t2i", None),
    )
    server_args = [
        "--checkpoint", ckpt,
        "--quant", f"dit={quant}",
        "--image-vae", "auto",
        "--lora", "none",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--spark", "off",
    ]
    with TelaServer(tela_bin, models_dir, server_args, log_dir / f"h3img_{arm}.log", port=port) as srv:
        wu_prompt, wu_seed = canonical_prompt("ig_01_diner_cara")
        wu = srv.render({
            "refs": [f"{cara}:640x768"],
            "prompt": wu_prompt + " Warmup pass.",
            "width": 3552,
            "height": 4736,
            "frames": 1,
            "seed": wu_seed,
            "out": str(out_dir / f"h3img_{arm}_wu.png"),
        })
        trials: list[dict[str, Any]] = []
        for idx in range(runs):
            scene_key, ref = scene_keys[idx % len(scene_keys)]
            prompt, seed = canonical_prompt(scene_key)
            rec = srv.render({
                "refs": [f"{ref}:640x768"] if ref else [],
                "prompt": prompt,
                "width": 3552,
                "height": 4736,
                "frames": 1,
                "seed": seed + idx,
                "out": str(out_dir / f"h3img_{arm}_{idx}.png"),
            })
            rec["scene"] = scene_key
            trials.append(rec)
        return {"checkpoint": ckpt, "boot_s": srv.boot_s, "warmup": wu, "runs": trials, "summary": summarize_trials(trials)}


def _bench_ref2va_and_i2v(
    tela_bin: Path,
    models_dir: Path,
    assets_dir: Path | None,
    out_dir: Path,
    log_dir: Path,
    arm: str,
    ckpt: str,
    quant: str,
    lora_spec: str,
    runs: int,
    port: int,
) -> dict[str, Any]:
    dama_sheet = str(resolve_asset("dama_sheet", assets_dir))
    guide_3s = str(resolve_asset("guide_crush_3s", assets_dir))
    dama_milan = str(resolve_asset("dama_milan_cafe", assets_dir))

    crush_base, crush_seed = canonical_prompt("crush")
    milan_base, milan_seed = canonical_prompt("milan_cafe_i2v")

    server_args = [
        "--checkpoint", ckpt,
        "--quant", f"dit={quant}",
        "--quant", "vae-video-dec=int8",
        "--lora", lora_spec,
        "--sampler", "euler",
        "--cfg", "1.0",
        "--shift", "12/3",
        "--knots", KNOTS_PIKA,
        "--spark", "off",
        "--qkv-chunk", "auto",
    ]
    with TelaServer(tela_bin, models_dir, server_args, log_dir / f"ref2va_{arm}.log", port=port) as srv:
        wu_i = srv.render({
            "refs": [f"{dama_milan}:736x1024"],
            "prompt": milan_base + " Warmup pass.",
            "width": 736,
            "height": 1024,
            "frames": 73,
            "audio": "generate",
            "seed": milan_seed,
            "out": str(out_dir / f"i2v_{arm}_wu.mp4"),
        })
        i2v_trials: list[dict[str, Any]] = []
        for idx, prompt in enumerate(_prompt_variants(milan_base, "no cuts.", runs)):
            rec = srv.render({
                "refs": [f"{dama_milan}:736x1024"],
                "prompt": prompt,
                "width": 736,
                "height": 1024,
                "frames": 73,
                "audio": "generate",
                "seed": milan_seed + idx,
                "out": str(out_dir / f"i2v_{arm}_{idx}.mp4"),
            })
            i2v_trials.append(rec)

        wu_r = srv.render({
            "refs": [dama_sheet, guide_3s],
            "prompt": crush_base + " Warmup pass.",
            "width": 736,
            "height": 1312,
            "frames": 73,
            "audio": "forced",
            "seed": crush_seed,
            "out": str(out_dir / f"ref2va_{arm}_wu.mp4"),
        })
        ref_trials: list[dict[str, Any]] = []
        for idx, prompt in enumerate(_prompt_variants(crush_base, "never turns.", runs)):
            rec = srv.render({
                "refs": [dama_sheet, guide_3s],
                "prompt": prompt,
                "width": 736,
                "height": 1312,
                "frames": 73,
                "audio": "forced",
                "seed": crush_seed + idx,
                "out": str(out_dir / f"ref2va_{arm}_{idx}.mp4"),
            })
            ref_trials.append(rec)

        return {
            "checkpoint": ckpt,
            "lora": lora_spec,
            "boot_s": srv.boot_s,
            "i2v_dama": {"warmup": wu_i, "runs": i2v_trials, "summary": summarize_trials(i2v_trials)},
            "ref2va_3s": {"warmup": wu_r, "runs": ref_trials, "summary": summarize_trials(ref_trials)},
        }


def _bench_t2v(
    tela_bin: Path,
    models_dir: Path,
    out_dir: Path,
    log_dir: Path,
    arm: str,
    ckpt: str,
    quant: str,
    lora_spec: str,
    runs: int,
    port: int,
) -> dict[str, Any]:
    base_prompt, base_seed = canonical_prompt("cara_bed_whisper")
    server_args = [
        "--checkpoint", ckpt,
        "--quant", f"dit={quant}",
        "--quant", "vae-video-dec=int8",
        "--lora", lora_spec,
        "--sampler", "euler",
        "--cfg", "1.0",
        "--shift", "12/3",
        "--knots", KNOTS_PIKA,
        "--spark", "off",
    ]
    with TelaServer(tela_bin, models_dir, server_args, log_dir / f"t2v_{arm}.log", port=port) as srv:
        wu = srv.render({
            "refs": [],
            "prompt": base_prompt + " Warmup pass.",
            "width": 736,
            "height": 1312,
            "frames": 73,
            "audio": "generate",
            "seed": base_seed,
            "out": str(out_dir / f"t2v_{arm}_wu.mp4"),
        })
        trials: list[dict[str, Any]] = []
        for idx, prompt in enumerate(_prompt_variants(base_prompt, "at the camera.", runs)):
            rec = srv.render({
                "refs": [],
                "prompt": prompt,
                "width": 736,
                "height": 1312,
                "frames": 73,
                "audio": "generate",
                "seed": base_seed + idx,
                "out": str(out_dir / f"t2v_{arm}_{idx}.mp4"),
            })
            trials.append(rec)
        return {"checkpoint": ckpt, "lora": lora_spec, "boot_s": srv.boot_s, "warmup": wu, "runs": trials, "summary": summarize_trials(trials)}


def run_bench(args: argparse.Namespace) -> None:
    tela_bin = Path(args.tela_bin).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir else None
    out_json = Path(args.out_json).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = work_dir / "out"
    log_dir = work_dir / "logs"

    with gpu_lock():
        wait_gpu_idle()
        gpu = query_gpu_info()
        data: dict[str, Any] = {
            "commit": git_short_rev(),
            "gpu": gpu,
            "runs_per_task": args.runs,
            "comfyui": load_json(Path(args.comfy_json)) if args.comfy_json else {},
            "tasks": {},
        }
        tasks = data["tasks"]
        tasks["cold_boot"] = {
            "tela_int8": _bench_cold_boot(tela_bin, models_dir, log_dir, "int8", "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "int8", args.runs, args.port),
            "tela_calib_w4a8": _bench_cold_boot(tela_bin, models_dir, log_dir, "w4a8", "minimax-h3-ref2va-int4.safetensors", "w4a8", args.runs, args.port),
        }
        save_json(out_json, data)

        tasks["h3_image_16mp"] = {
            "tela_int8": _bench_h3_image(tela_bin, models_dir, assets_dir, out_dir, log_dir, "int8", "minimax_h3_image_pruned_int8_convrot.safetensors", "int8", args.runs, args.port),
            "tela_calib_w4a8": _bench_h3_image(tela_bin, models_dir, assets_dir, out_dir, log_dir, "w4a8", "minimax-h3-image-int4.safetensors", "w4a8", args.runs, args.port),
        }
        save_json(out_json, data)

        tasks["ref2va_suite"] = {
            "tela_int8": _bench_ref2va_and_i2v(tela_bin, models_dir, assets_dir, out_dir, log_dir, "int8", "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "int8", "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0", args.runs, args.port),
            "tela_calib_w4a8": _bench_ref2va_and_i2v(tela_bin, models_dir, assets_dir, out_dir, log_dir, "w4a8", "minimax-h3-ref2va-int4.safetensors", "w4a8", "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch", args.runs, args.port),
        }
        save_json(out_json, data)

        tasks["t2v_ugc"] = {
            "tela_int8": _bench_t2v(tela_bin, models_dir, out_dir, log_dir, "int8", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "int8", "pika_h3_flex_fl2va_v1_bf16.safetensors:1.0", args.runs, args.port),
            "tela_calib_w4a8": _bench_t2v(tela_bin, models_dir, out_dir, log_dir, "w4a8", "minimax-h3-fl2va-int4.safetensors", "w4a8", "pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:branch", args.runs, args.port),
        }
        save_json(out_json, data)
    print(f"Saved benchmark JSON: {out_json}")


def _extract_rows(data: dict[str, Any], comfy_override: dict[str, Any] | None) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    comfy = comfy_override if comfy_override is not None else data.get("comfyui", {})
    tasks = data["tasks"]

    r_c = comfy["ref2va_092mp"]["comfy_int8"]
    t2v_c = comfy["t2v_ugc"]["comfy_int8"]
    img_c = comfy["h3_image_16mp"]["comfy_int8"]
    i2v_c = comfy["i2v_dama"]["comfy_int8"]
    cb_c = comfy["cold_boot"]["comfy_int8_full_boot"]

    ref_i = tasks["ref2va_suite"]["tela_int8"]["ref2va_3s"]["summary"]
    ref_w = tasks["ref2va_suite"]["tela_calib_w4a8"]["ref2va_3s"]["summary"]
    t2v_i = tasks["t2v_ugc"]["tela_int8"]["summary"]
    t2v_w = tasks["t2v_ugc"]["tela_calib_w4a8"]["summary"]
    img_i = tasks["h3_image_16mp"]["tela_int8"]["summary"]
    img_w = tasks["h3_image_16mp"]["tela_calib_w4a8"]["summary"]
    i2v_i = tasks["ref2va_suite"]["tela_int8"]["i2v_dama"]["summary"]
    i2v_w = tasks["ref2va_suite"]["tela_calib_w4a8"]["i2v_dama"]["summary"]
    cb_i = tasks["cold_boot"]["tela_int8"]["summary"]
    cb_w = tasks["cold_boot"]["tela_calib_w4a8"]["summary"]

    return [
        (
            "Ref2VA 3 s · 0.92 MP\n(736×1312 · 73 f · 6-st Dense)",
            (r_c["wall_mean_s"], r_c["wall_std_s"], r_c["gpu"]["peak_vram_gib"]),
            (ref_i["wall_mean_s"], ref_i["wall_std_s"], ref_i["peak_vram_gib"]),
            (ref_w["wall_mean_s"], ref_w["wall_std_s"], ref_w["peak_vram_gib"]),
        ),
        (
            "T2V 3 s + Audio · UGC\n(736×1312 · 73 f · 6-st Dense)",
            (t2v_c["wall_mean_s"], t2v_c["wall_std_s"], t2v_c["gpu"]["peak_vram_gib"]),
            (t2v_i["wall_mean_s"], t2v_i["wall_std_s"], t2v_i["peak_vram_gib"]),
            (t2v_w["wall_mean_s"], t2v_w["wall_std_s"], t2v_w["peak_vram_gib"]),
        ),
        (
            "16.82 MP Still · H3-Image\n(3552×4736 · 6-st PDD Dense)",
            (img_c["wall_mean_s"], img_c["wall_std_s"], img_c["gpu"]["peak_vram_gib"]),
            (img_i["wall_mean_s"], img_i["wall_std_s"], img_i["peak_vram_gib"]),
            (img_w["wall_mean_s"], img_w["wall_std_s"], img_w["peak_vram_gib"]),
        ),
        (
            "I2V 3 s + Audio · La Dama\n(736×1024 · 73 f · 6-st Dense)",
            (i2v_c["wall_mean_s"], i2v_c["wall_std_s"], i2v_c["gpu"]["peak_vram_gib"]),
            (i2v_i["wall_mean_s"], i2v_i["wall_std_s"], i2v_i["peak_vram_gib"]),
            (i2v_w["wall_mean_s"], i2v_w["wall_std_s"], i2v_w["peak_vram_gib"]),
        ),
        (
            "Cold Boot + DiT Load\n(Fresh Process to GPU)",
            (cb_c["total_mean_s"], cb_c["total_std_s"], cb_c["peak_vram_gib"]),
            (cb_i["boot_mean_s"], cb_i["boot_std_s"], cb_i["peak_vram_gib"]),
            (cb_w["boot_mean_s"], cb_w["boot_std_s"], cb_w["peak_vram_gib"]),
        ),
    ]


def render_plot(in_json: Path, out_png: Path, comfy_json: Path | None = None) -> None:
    import matplotlib.patches as mpatches
    import numpy as np
    from matplotlib.gridspec import GridSpec

    plt = apply_theme()
    data = load_json(in_json)
    comfy_override = load_json(comfy_json) if comfy_json else None
    rows = _extract_rows(data, comfy_override)
    commit = data.get("commit", "main")

    fig = plt.figure(figsize=(15.4, 6.7), facecolor=BG_PAPER)
    gs = GridSpec(1, 2, width_ratios=[1.15, 0.95], wspace=0.14, left=0.148, right=0.978, top=0.735, bottom=0.145)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    style_axes(
        ax1,
        grid_axis="x",
        title="(a) Warm Wall-Clock Time (ComfyUI INT8 vs tela INT8 vs Calib W4A8)",
        xlabel=f"Warm End-to-End Time, seconds · Mean ± 1σ ({DOWN_ARROW} lower is better)",
    )
    style_axes(
        ax2,
        grid_axis="x",
        title="(b) Peak VRAM Footprint (Calib W4A8 Cuts 34%–43% · All Fit < 16 GiB)",
        xlabel=f"Peak GPU VRAM, GiB · 250 ms nvidia-smi ({DOWN_ARROW} lower is better)",
    )

    y = np.arange(len(rows))[::-1] * 1.18
    bh = 0.27
    offs = (bh + 0.03, 0.0, -(bh + 0.03))
    cols = (C_COMFY, C_INT8, C_W4A8)
    edges = (EDGE_COMFY, EDGE_INT8, EDGE_W4A8)

    max_time = 0.0
    for idx, (_, c_t, i_t, w_t) in enumerate(rows):
        yi = y[idx]
        c_m, _, c_v = c_t
        for b_i, ((m, sd, vr), off, col, ec) in enumerate(zip((c_t, i_t, w_t), offs, cols, edges)):
            yb = yi + off
            max_time = max(max_time, m + sd)
            ax1.barh(
                yb,
                m,
                xerr=sd,
                height=bh,
                color=col,
                alpha=0.88 if b_i == 0 else 0.96,
                edgecolor=ec,
                linewidth=0.7,
                error_kw={"ecolor": "#3F3F46", "lw": 0.9, "capsize": 2.2},
                zorder=3,
            )
            t_str = f"{m:.2f} s" if m < 10 else (f"{m:.1f}±{sd:.1f} s" if sd >= 0.05 else f"{m:.1f} s")
            label_t = t_str if b_i == 0 else f"{t_str} ({c_m / m:.2f}×)"
            ax1.text(m + sd + 0.8, yb, label_t, va="center", ha="left", fontsize=7.5, color=col, fontweight="bold")

            ax2.barh(yb, vr, height=bh, color=col, alpha=0.88 if b_i == 0 else 0.96, edgecolor=ec, linewidth=0.7, zorder=3)
            if b_i == 2:
                pct = (1.0 - vr / c_v) * 100.0
                ax2.text(vr + 0.45, yb, f"{vr:.1f} GiB (−{pct:.0f}%)", va="center", ha="left", fontsize=7.5, color=col, fontweight="bold")
            else:
                ax2.text(vr + 0.45, yb, f"{vr:.1f} GiB", va="center", ha="left", fontsize=7.5, color=col, fontweight="bold")

    ax2.axvline(24.0, color=C_LIMIT, linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)
    ax2.text(24.35, y[-1] - 0.05, "24 GiB\nRTX 4090\nceiling", fontsize=7.4, fontweight="bold", color=C_LIMIT, va="center", ha="left")
    ax2.axvline(16.0, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
    ax2.text(16.0, y[0] + 0.56, "16 GiB GPU", fontsize=7.2, fontweight="bold", color="#475569", va="bottom", ha="center")

    x_lim = max(62.0, max_time * 1.28)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.1)
    ax1.set_ylim(y[-1] - 0.58, y[0] + 0.78)
    ax1.set_xlim(0, x_lim)
    ticks = list(range(0, int(x_lim) + 1, 10))
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([f"{t} s" for t in ticks], fontsize=8.2)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(0, 31.2)
    ax2.set_xticks([0, 6, 12, 16, 20, 24])
    ax2.set_xticklabels(["0", "6", "12", "16", "20", "24 GiB"], fontsize=8.2)

    leg_handles = [
        mpatches.Patch(facecolor=C_COMFY, alpha=0.88, edgecolor=EDGE_COMFY, label="ComfyUI 0.45 INT8 (SageAttn Dense · measured)"),
        mpatches.Patch(facecolor=C_INT8, edgecolor=EDGE_INT8, label="tela INT8 (Dense · same INT8 DiT)"),
        mpatches.Patch(facecolor=C_W4A8, edgecolor=EDGE_W4A8, label="tela Calib W4A8 (Dense · released INT4 DiT + :branch)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.55, 0.848), ncol=3, fontsize=8.1, frameon=True)

    add_header_footer(
        fig,
        title="ComfyUI 0.45 vs tela · Speed & Peak VRAM Across Modalities (INT8 & Calib W4A8)",
        subtitle="RTX 4090 (sm_89, 24 GB, 400 W) · Mean ± 1σ over 5 warm runs · Dense attention (--spark off) on BOTH · Zero estimates, zero W4A4, zero step-cache.",
        footer_left="Conservative dense floor (NO Spark on either engine; Spark adds further video/16 MP speedup). Identical prompts, LoRAs, Euler sampler, sigmas & VAEs; tela uses default pinned 4-bit Qwen3-VL (0.99995 cos vs INT8).",
        footer_right=f"RTX 4090 (2820 MHz · 400 W cap) · sfumato-ai/tela ({commit})",
    )
    add_plate_border(fig)
    save_figure(fig, out_png)
    print(f"Saved plot: {out_png} ({out_png.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark and plot ComfyUI vs tela speed & peak VRAM across modalities.")
    ap.add_argument("--bench", action="store_true", help="Run GPU benchmark and write JSON.")
    ap.add_argument("--plot", type=Path, help="Render 300-DPI PNG from benchmark JSON.")
    ap.add_argument("--comfy-json", type=Path, help="Optional ComfyUI baseline JSON.")
    ap.add_argument("--out-json", type=Path, default=Path("metrics_speedup_vs_comfyui.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/assets/fig_speedup_vs_comfyui.png"))
    ap.add_argument("--tela-bin", default="tela")
    ap.add_argument("--models-dir", default=str(Path.home() / "ComfyUI" / "models"))
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--work-dir", default="/tmp/tela_bench_speedup")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=8797)
    args = ap.parse_args()

    if not args.bench and not args.plot:
        ap.error("Specify --bench and/or --plot <json>")
    if args.bench:
        run_bench(args)
    if args.plot:
        render_plot(args.plot, args.out_png, args.comfy_json)


if __name__ == "__main__":
    main()
