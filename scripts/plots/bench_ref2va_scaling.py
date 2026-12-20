#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
    TelaServer,
    add_header_footer,
    add_plate_border,
    apply_theme,
    canonical_prompt,
    git_short_rev,
    gpu_lock,
    load_json,
    query_gpu_info,
    resolve_asset,
    save_figure,
    save_json,
    style_axes,
    summarize_trials,
    wait_gpu_idle,
)


def _bench_duration_arm(
    tela_bin: Path,
    models_dir: Path,
    dama_sheet: str,
    guides: dict[str, str],
    out_dir: Path,
    log_dir: Path,
    arm: str,
    ckpt: str,
    quant: str,
    lora_spec: str,
    spark: str,
    runs_3s: int,
    port: int,
) -> dict[str, Any]:
    prompt_base, seed_base = canonical_prompt("crush")
    server_args = [
        "--checkpoint", ckpt,
        "--quant", f"dit={quant}",
        "--quant", "vae-video-dec=int8",
        "--lora", lora_spec,
        "--sampler", "euler",
        "--cfg", "1.0",
        "--shift", "12/3",
        "--knots", KNOTS_PIKA,
        "--spark", spark,
        "--qkv-chunk", "auto",
    ]
    out: dict[str, Any] = {"checkpoint": ckpt, "lora": lora_spec, "spark": spark}
    with TelaServer(tela_bin, models_dir, server_args, log_dir / f"scaling_{spark}_{arm}.log", port=port) as srv:
        out["boot_s"] = srv.boot_s
        wu = srv.render({
            "refs": [dama_sheet, guides["3s"]],
            "prompt": prompt_base + " Warmup pass.",
            "width": 736,
            "height": 1312,
            "frames": 73,
            "audio": "forced",
            "seed": seed_base,
            "out": str(out_dir / f"scaling_{spark}_{arm}_wu.mp4"),
        })
        plan = (("ref2va_3s", "3s", 73, runs_3s), ("ref2va_5s", "5s", 124, 2), ("ref2va_10s", "10s", 243, 1))
        for key, dur_k, frames, count in plan:
            if dur_k not in guides:
                continue
            trials: list[dict[str, Any]] = []
            for idx in range(count):
                prompt = prompt_base if idx == 0 else prompt_base.replace("never turns.", f"never turns. Pass {idx + 1}.", 1)
                rec = srv.render({
                    "refs": [dama_sheet, guides[dur_k]],
                    "prompt": prompt,
                    "width": 736,
                    "height": 1312,
                    "frames": frames,
                    "audio": "forced",
                    "seed": seed_base + idx,
                    "out": str(out_dir / f"scaling_{spark}_{arm}_{dur_k}_{idx}.mp4"),
                })
                trials.append(rec)
            out[key] = {"warmup": wu if key == "ref2va_3s" else None, "runs": trials, "summary": summarize_trials(trials)}
    return out


def run_bench(args: argparse.Namespace) -> None:
    tela_bin = Path(args.tela_bin).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir else None
    out_json = Path(args.out_json).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = work_dir / "out"
    log_dir = work_dir / "logs"

    dama_sheet = str(resolve_asset("dama_sheet", assets_dir))
    guides = {"3s": str(resolve_asset("guide_crush_3s", assets_dir))}
    if args.guide_5s:
        guides["5s"] = str(Path(args.guide_5s).expanduser().resolve())
    if args.guide_10s:
        guides["10s"] = str(Path(args.guide_10s).expanduser().resolve())

    with gpu_lock():
        wait_gpu_idle()
        data: dict[str, Any] = {
            "commit": git_short_rev(),
            "gpu": query_gpu_info(),
            "comfyui": {
                "summary": load_json(Path(args.comfy_summary_json)) if args.comfy_summary_json else {},
                "scaling": load_json(Path(args.comfy_scaling_json)) if args.comfy_scaling_json else {},
            },
            "tasks": {
                "ref2va_suite": {},
                "spark_check": {},
            },
        }
        data["tasks"]["ref2va_suite"]["tela_int8"] = _bench_duration_arm(
            tela_bin, models_dir, dama_sheet, guides, out_dir, log_dir,
            "int8", "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "int8",
            "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0", "off", args.runs, args.port,
        )
        save_json(out_json, data)

        data["tasks"]["ref2va_suite"]["tela_calib_w4a8"] = _bench_duration_arm(
            tela_bin, models_dir, dama_sheet, guides, out_dir, log_dir,
            "w4a8", "minimax-h3-ref2va-int4.safetensors", "w4a8",
            "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch", "off", args.runs, args.port,
        )
        save_json(out_json, data)

        if "10s" in guides:
            spark_guides = {"3s": guides["3s"], "10s": guides["10s"]}
            data["tasks"]["spark_check"]["tela_int8"] = _bench_duration_arm(
                tela_bin, models_dir, dama_sheet, spark_guides, out_dir, log_dir,
                "int8", "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "int8",
                "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0", "on", 2, args.port,
            )
            data["tasks"]["spark_check"]["tela_calib_w4a8"] = _bench_duration_arm(
                tela_bin, models_dir, dama_sheet, spark_guides, out_dir, log_dir,
                "w4a8", "minimax-h3-ref2va-int4.safetensors", "w4a8",
                "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch", "on", 2, args.port,
            )
            save_json(out_json, data)
    print(f"Saved benchmark JSON: {out_json}")


def _spark_10s_wall(spark_block: dict[str, Any], arm: str) -> float | None:
    arm_data = spark_block.get(arm, {})
    for key in ("10s_243f", "ref2va_10s"):
        if key in arm_data:
            return float(arm_data[key]["summary"]["wall_mean_s"])
    return None


def render_plot(
    in_json: Path,
    out_png: Path,
    comfy_summary_json: Path | None = None,
    comfy_scaling_json: Path | None = None,
) -> None:
    import matplotlib.patches as mpatches
    import numpy as np
    from matplotlib.gridspec import GridSpec

    plt = apply_theme()
    data = load_json(in_json)
    tasks = data["tasks"]
    comfy_block = data.get("comfyui", {})
    s_comfy = load_json(comfy_summary_json) if comfy_summary_json else comfy_block["summary"]
    sc_comfy = load_json(comfy_scaling_json) if comfy_scaling_json else comfy_block["scaling"]

    r3_c = s_comfy["ref2va_092mp"]["comfy_int8"]
    t_i = tasks["ref2va_suite"]["tela_int8"]
    t_w = tasks["ref2va_suite"]["tela_calib_w4a8"]
    commit = data.get("commit", "main")

    durs = ["3 s\n(73 f · 6-step)", "5 s\n(124 f · 6-step)", "10 s\n(243 f · 6-step)"]
    x = np.arange(3)
    w = 0.25

    c_t = [r3_c["wall_mean_s"], sc_comfy["durations"]["5s_124f"]["summary"]["wall_mean_s"], sc_comfy["durations"]["10s_243f"]["summary"]["wall_mean_s"]]
    c_e = [r3_c["wall_std_s"], sc_comfy["durations"]["5s_124f"]["summary"]["wall_std_s"], sc_comfy["durations"]["10s_243f"]["summary"]["wall_std_s"]]
    c_v = [r3_c["gpu"]["peak_vram_gib"], sc_comfy["durations"]["5s_124f"]["summary"]["peak_vram_gib"], sc_comfy["durations"]["10s_243f"]["summary"]["peak_vram_gib"]]

    i_t = [t_i["ref2va_3s"]["summary"]["wall_mean_s"], t_i["ref2va_5s"]["summary"]["wall_mean_s"], t_i["ref2va_10s"]["summary"]["wall_mean_s"]]
    i_e = [t_i["ref2va_3s"]["summary"]["wall_std_s"], t_i["ref2va_5s"]["summary"]["wall_std_s"], t_i["ref2va_10s"]["summary"]["wall_std_s"]]
    i_v = [t_i["ref2va_3s"]["summary"]["peak_vram_gib"], t_i["ref2va_5s"]["summary"]["peak_vram_gib"], t_i["ref2va_10s"]["summary"]["peak_vram_gib"]]

    w_t = [t_w["ref2va_3s"]["summary"]["wall_mean_s"], t_w["ref2va_5s"]["summary"]["wall_mean_s"], t_w["ref2va_10s"]["summary"]["wall_mean_s"]]
    w_e = [t_w["ref2va_3s"]["summary"]["wall_std_s"], t_w["ref2va_5s"]["summary"]["wall_std_s"], t_w["ref2va_10s"]["summary"]["wall_std_s"]]
    w_v = [t_w["ref2va_3s"]["summary"]["peak_vram_gib"], t_w["ref2va_5s"]["summary"]["peak_vram_gib"], t_w["ref2va_10s"]["summary"]["peak_vram_gib"]]

    fig = plt.figure(figsize=(15.0, 6.2), facecolor=BG_PAPER)
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.22, left=0.062, right=0.978, top=0.73, bottom=0.16)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    style_axes(
        ax1,
        grid_axis="y",
        title="(a) Ref2VA 0.92 MP Wall Time vs Clip Duration (6-Step Dense)",
        ylabel=f"Warm Wall-Clock Time, seconds ({DOWN_ARROW} lower is better)",
    )
    style_axes(
        ax2,
        grid_axis="y",
        title="(b) Peak VRAM Scaling (Fused Chunked QKV Keeps W4A8 at 15–16 GiB to 10 s)",
        ylabel=f"Peak GPU VRAM, GiB · 250 ms nvidia-smi ({DOWN_ARROW} lower is better)",
    )

    ax1.bar(x - w, c_t, yerr=c_e, width=w, color=C_COMFY, alpha=0.88, edgecolor=EDGE_COMFY, lw=0.7, capsize=2.8, error_kw={"ecolor": "#450A0A", "lw": 0.9}, zorder=3)
    ax1.bar(x, i_t, yerr=i_e, width=w, color=C_INT8, alpha=0.96, edgecolor=EDGE_INT8, lw=0.7, capsize=2.8, error_kw={"ecolor": "#52525B", "lw": 0.9}, zorder=3)
    ax1.bar(x + w, w_t, yerr=w_e, width=w, color=C_W4A8, alpha=0.96, edgecolor=EDGE_W4A8, lw=0.7, capsize=2.8, error_kw={"ecolor": EDGE_W4A8, "lw": 0.9}, zorder=3)

    for idx_d in range(3):
        ax1.text(x[idx_d] - w, c_t[idx_d] + c_e[idx_d] + 4.5, f"{c_t[idx_d]:.1f} s", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_COMFY)
        ax1.text(x[idx_d], i_t[idx_d] + i_e[idx_d] + 4.5, f"{i_t[idx_d]:.1f} s\n({c_t[idx_d] / i_t[idx_d]:.2f}×)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_INT8)
        ax1.text(x[idx_d] + w, w_t[idx_d] + w_e[idx_d] + 4.5, f"{w_t[idx_d]:.1f} s\n({c_t[idx_d] / w_t[idx_d]:.2f}×)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_W4A8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(durs, fontsize=8.4)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, max(300.0, max(c_t) * 1.22))

    ax2.axhline(24.0, color=C_LIMIT, linestyle="--", linewidth=1.35, alpha=0.88, zorder=2)
    ax2.axhspan(23.0, 24.0, color="#FEE2E2", alpha=0.50, zorder=1)
    ax2.text(0.0, 24.45, "24.0 GiB RTX 4090 Physical Ceiling (ComfyUI DynamicVRAM spills to RAM)", fontsize=7.5, fontweight="bold", color=C_LIMIT, va="bottom", ha="left")

    ax2.bar(x - w, c_v, width=w, color=C_COMFY, alpha=0.88, edgecolor=EDGE_COMFY, lw=0.7, zorder=3)
    ax2.bar(x, i_v, width=w, color=C_INT8, alpha=0.96, edgecolor=EDGE_INT8, lw=0.7, zorder=3)
    ax2.bar(x + w, w_v, width=w, color=C_W4A8, alpha=0.96, edgecolor=EDGE_W4A8, lw=0.7, zorder=3)

    for idx_d in range(3):
        ax2.text(x[idx_d] - w, c_v[idx_d] - 0.55, f"{c_v[idx_d]:.1f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
        ax2.text(x[idx_d], i_v[idx_d] - 0.55, f"{i_v[idx_d]:.1f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
        pct = (1.0 - w_v[idx_d] / c_v[idx_d]) * 100.0
        ax2.text(x[idx_d] + w, w_v[idx_d] + 0.35, f"{w_v[idx_d]:.1f}\n(−{pct:.0f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_W4A8, zorder=5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(durs, fontsize=8.4)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 27.6)
    ax2.set_yticks([0, 6, 12, 16, 20, 24])
    ax2.set_yticklabels(["0", "6", "12", "16", "20", "24 GiB"], fontsize=8.2)

    leg_handles = [
        mpatches.Patch(facecolor=C_COMFY, alpha=0.88, edgecolor=EDGE_COMFY, label="ComfyUI 0.45 INT8 (SageAttn Dense)"),
        mpatches.Patch(facecolor=C_INT8, edgecolor=EDGE_INT8, label="tela INT8 (Dense · --qkv-chunk auto)"),
        mpatches.Patch(facecolor=C_W4A8, edgecolor=EDGE_W4A8, label="tela Calib W4A8 (minimax-h3-ref2va-int4 + :branch)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.845), ncol=3, fontsize=8.0, frameon=True)

    vram_save_10s = c_v[2] - w_v[2]
    enc_10s_w4 = t_w["ref2va_10s"]["summary"]["encode_mean_s"]
    spark_block = tasks.get("spark_check", {})
    sp_i10 = _spark_10s_wall(spark_block, "tela_int8")
    sp_w10 = _spark_10s_wall(spark_block, "tela_calib_w4a8")
    footer_left = f"tela beats ComfyUI 0.45 Dense at every duration in BOTH INT8 and Calib W4A8 (10 s W4A8 saves {vram_save_10s:.1f} GiB VRAM, {enc_10s_w4:.1f} s enc)."
    if sp_i10 and sp_w10:
        footer_left += f" Dense floor (NO Spark); --spark on cuts 10 s to {sp_i10:.1f} s ({c_t[2] / sp_i10:.2f}×) INT8 / {sp_w10:.1f} s ({c_t[2] / sp_w10:.2f}×) W4A8."

    add_header_footer(
        fig,
        title="Ref2VA Long-Clip Duration Scaling · 3 s · 5 s · 10 s on RTX 4090 (0.92 MP · 6-Step Dense)",
        subtitle="Identical La Dama crush clip (736×1312, guide 384×672, 24 fps, forced audio) · ComfyUI 0.45 INT8 vs tela INT8 vs released Calib W4A8.",
        footer_left=footer_left,
        footer_right=f"RTX 4090 (2820 MHz · 400 W cap) · sfumato-ai/tela ({commit})",
        x_left=0.062,
    )
    add_plate_border(fig)
    save_figure(fig, out_png)
    print(f"Saved plot: {out_png} ({out_png.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark and plot Ref2VA 3s / 5s / 10s duration scaling.")
    ap.add_argument("--bench", action="store_true", help="Run GPU duration scaling benchmark and write JSON.")
    ap.add_argument("--plot", type=Path, help="Render 300-DPI PNG from benchmark JSON.")
    ap.add_argument("--comfy-summary-json", type=Path, help="Optional ComfyUI 3s summary JSON.")
    ap.add_argument("--comfy-scaling-json", type=Path, help="Optional ComfyUI 5s/10s scaling JSON.")
    ap.add_argument("--out-json", type=Path, default=Path("metrics_ref2va_scaling.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/assets/fig_ref2va_scaling.png"))
    ap.add_argument("--tela-bin", default="tela")
    ap.add_argument("--models-dir", default=str(Path.home() / "ComfyUI" / "models"))
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--guide-5s", default=None)
    ap.add_argument("--guide-10s", default=None)
    ap.add_argument("--work-dir", default="/tmp/tela_bench_scaling")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=8798)
    args = ap.parse_args()

    if not args.bench and not args.plot:
        ap.error("Specify --bench and/or --plot <json>")
    if args.bench:
        run_bench(args)
    if args.plot:
        render_plot(args.plot, args.out_png, args.comfy_summary_json, args.comfy_scaling_json)


if __name__ == "__main__":
    main()
