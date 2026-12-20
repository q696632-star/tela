#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from plot_common import (
    BG_PAPER,
    C_INT8,
    C_NVFP4,
    C_W4A8,
    C_W4A8_MMAP,
    DOWN_ARROW,
    EDGE_INT8,
    EDGE_NVFP4,
    EDGE_W4A8,
    EDGE_W4A8_MMAP,
    KNOTS_PDD,
    KNOTS_PIKA,
    RIGHT_ARROW,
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

TE_INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
TE_W4A8 = "qwen3vl_32b_minimax_h3_int4.safetensors"
TE_NVFP4 = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"


def _run_warm_encode_and_render(
    tela_bin: Path,
    models_dir: Path,
    log_path: Path,
    out_dir: Path,
    tag: str,
    server_args: list[str],
    payload_base: dict[str, Any],
    prompts: list[tuple[str, int]],
    ext: str,
    env: dict[str, str] | None,
    port: int,
) -> dict[str, Any]:
    with TelaServer(tela_bin, models_dir, [*server_args, "--encode-cache", "off"], log_path, port=port, env=env) as srv:
        wu_prompt, wu_seed = prompts[0]
        wu_payload = {
            **payload_base,
            "prompt": wu_prompt + " Warmup pass.",
            "seed": wu_seed,
            "out": str(out_dir / f"{tag}_wu.{ext}"),
        }
        wu = srv.render(wu_payload, poll_ms=100)
        Path(wu["out"]).unlink(missing_ok=True)

        trials: list[dict[str, Any]] = []
        for idx, (prompt, seed) in enumerate(prompts):
            payload = {
                **payload_base,
                "prompt": prompt,
                "seed": seed + idx,
                "out": str(out_dir / f"{tag}_r{idx}.{ext}"),
            }
            rec = srv.render(payload, poll_ms=100)
            Path(rec["out"]).unlink(missing_ok=True)
            trials.append(rec)
        log_info = parse_tela_log(srv.read_log())
        return {
            "boot_s": srv.boot_s,
            "residency": log_info["residency"],
            "warmup": wu,
            "runs": trials,
            "summary": summarize_trials(trials),
        }


def _bench_workstation(
    machine: str,
    tela_bin: Path,
    models_dir: Path,
    out_dir: Path,
    log_dir: Path,
    runs: int,
    port: int,
) -> dict[str, Any]:
    t2v_prompt, t2v_seed = canonical_prompt("cara_bed_whisper")
    still_prompt, still_seed = canonical_prompt("ig_03_golden_hallway_t2i")
    t2v_prompts = [(t2v_prompt, t2v_seed + i) for i in range(runs)]
    still_prompts = [(still_prompt, still_seed + i) for i in range(runs)]

    te_arms = (
        ("int8", TE_INT8, "int8", None),
        ("w4a8_mmap", TE_W4A8, "w4a8", {"H3_HOST_PIN_LIMIT_MB": "8192"}),
        ("w4a8_pinned", TE_W4A8, "w4a8", None),
    )

    result: dict[str, Any] = {"gpu": query_gpu_info(), "t2v_22f": {}, "still_05mp": {}}
    t2v_common = [
        "--checkpoint", "minimax-h3-fl2va-int4.safetensors",
        "--quant", "dit=w4a8",
        "--quant", "vae-video-dec=int8",
        "--lora", "pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:branch",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--shift", "12/3",
        "--knots", KNOTS_PIKA,
        "--spark", "off",
    ]
    t2v_payload = {"refs": [], "width": 960, "height": 544, "frames": 22, "audio": "generate"}

    still_common = [
        "--checkpoint", "minimax-h3-image-int4.safetensors",
        "--quant", "dit=w4a8",
        "--image-vae", "auto",
        "--lora", "none",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--knots", KNOTS_PDD,
        "--spark", "off",
    ]
    still_payload = {"refs": [], "width": 960, "height": 544, "frames": 1, "audio": "none"}

    for arm_key, te_ckpt, te_quant, env in te_arms:
        te_args = ["--text-encoder", te_ckpt, "--quant", f"text={te_quant}"]
        result["t2v_22f"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"{machine}_t2v_{arm_key}.log", out_dir,
            f"{machine}_t2v_{arm_key}", [*t2v_common, *te_args], t2v_payload, t2v_prompts, "mp4", env, port,
        )
        result["still_05mp"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"{machine}_still_{arm_key}.log", out_dir,
            f"{machine}_still_{arm_key}", [*still_common, *te_args], still_payload, still_prompts, "png", env, port,
        )
    return result


def _bench_blackwell(
    tela_bin: Path,
    models_dir: Path,
    assets_dir: Path | None,
    out_dir: Path,
    log_dir: Path,
    runs: int,
    port: int,
) -> dict[str, Any]:
    dama_sheet = str(resolve_asset("dama_sheet", assets_dir))
    crush_guide = str(resolve_asset("guide_crush_3s", assets_dir))
    crush_prompt, crush_seed = canonical_prompt("crush")
    whisper_prompt, whisper_seed = canonical_prompt("cara_bed_whisper")
    still_prompt, still_seed = canonical_prompt("ig_03_golden_hallway_t2i")

    three_prompts = [
        (crush_prompt, crush_seed),
        (whisper_prompt, whisper_seed),
        (still_prompt, still_seed),
    ]
    t2v_prompts = [(whisper_prompt, whisper_seed + i) for i in range(runs)]
    ref_prompts = [(crush_prompt, crush_seed + i) for i in range(runs)]

    te_arms = (
        ("int8", TE_INT8, "int8"),
        ("nvfp4_awq", TE_NVFP4, "nvfp4a8"),
    )
    result: dict[str, Any] = {
        "gpu": query_gpu_info(),
        "pinned_3prompt": {},
        "ref2va_73f": {},
        "t2v_73f": {},
        "t2v_22f": {},
    }

    still_common = [
        "--checkpoint", "minimax-h3-image-nvfp4.safetensors",
        "--quant", "dit=nvfp4",
        "--image-vae", "auto",
        "--lora", "none",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--knots", KNOTS_PDD,
        "--spark", "off",
    ]
    fl2va_common = [
        "--checkpoint", "minimax-h3-fl2va-nvfp4.safetensors",
        "--quant", "dit=nvfp4",
        "--quant", "vae-video-dec=int8",
        "--lora", "none",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--knots", KNOTS_PIKA,
        "--spark", "off",
    ]
    ref2va_common = [
        "--checkpoint", "minimax-h3-ref2va-nvfp4.safetensors",
        "--quant", "dit=nvfp4",
        "--quant", "vae-video-dec=int8",
        "--lora", "pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch",
        "--sampler", "euler",
        "--cfg", "1.0",
        "--knots", KNOTS_PIKA,
        "--spark", "off",
    ]

    for arm_key, te_ckpt, te_quant in te_arms:
        te_args = ["--text-encoder", te_ckpt, "--quant", f"text={te_quant}"]
        result["pinned_3prompt"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"pro6000_3p_{arm_key}.log", out_dir,
            f"pro6000_3p_{arm_key}", [*still_common, *te_args],
            {"refs": [], "width": 960, "height": 544, "frames": 1, "audio": "none"},
            three_prompts, "png", None, port,
        )
        result["ref2va_73f"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"pro6000_ref73_{arm_key}.log", out_dir,
            f"pro6000_ref73_{arm_key}", [*ref2va_common, *te_args],
            {"refs": [f"{dama_sheet}:0.92mp", crush_guide], "width": 736, "height": 1312, "frames": 73, "audio": "forced"},
            ref_prompts, "mp4", None, port,
        )
        result["t2v_73f"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"pro6000_t2v73_{arm_key}.log", out_dir,
            f"pro6000_t2v73_{arm_key}", [*fl2va_common, *te_args],
            {"refs": [], "width": 736, "height": 1312, "frames": 73, "audio": "generate"},
            t2v_prompts, "mp4", None, port,
        )
        result["t2v_22f"][arm_key] = _run_warm_encode_and_render(
            tela_bin, models_dir, log_dir / f"pro6000_t2v22_{arm_key}.log", out_dir,
            f"pro6000_t2v22_{arm_key}", [*fl2va_common, *te_args],
            {"refs": [], "width": 736, "height": 1312, "frames": 22, "audio": "generate"},
            t2v_prompts, "mp4", None, port,
        )
    return result


def run_bench(args: argparse.Namespace) -> None:
    tela_bin = Path(args.tela_bin).expanduser().resolve()
    models_dir = Path(args.models_dir).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve() if args.assets_dir else None
    out_json = Path(args.out_json).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = work_dir / "out"
    log_dir = work_dir / "logs"

    existing = load_json(out_json) if out_json.is_file() else {"machines": {}}
    existing["commit"] = git_short_rev()
    existing.setdefault("machines", {})

    with gpu_lock():
        wait_gpu_idle()
        if args.machine in ("rtx3090", "rtx4090"):
            existing["machines"][args.machine] = _bench_workstation(
                args.machine, tela_bin, models_dir, out_dir, log_dir, args.runs, args.port,
            )
        else:
            existing["machines"]["rtx_pro_6000"] = _bench_blackwell(
                tela_bin, models_dir, assets_dir, out_dir, log_dir, args.runs, args.port,
            )
        save_json(out_json, existing)
    print(f"Saved text encoder benchmark ({args.machine}): {out_json}")


def merge_jsons(inputs: list[Path], out_json: Path) -> None:
    merged: dict[str, Any] = {"commit": "unknown", "machines": {}}
    for path in inputs:
        chunk = load_json(path)
        if chunk.get("commit") and chunk["commit"] != "unknown":
            merged["commit"] = chunk["commit"]
        for machine, payload in chunk.get("machines", {}).items():
            merged["machines"][machine] = payload
    save_json(out_json, merged)
    print(f"Merged {len(inputs)} files -> {out_json}")


def _prompt_s(block: dict[str, Any], arm: str) -> float:
    summary = block[arm]["summary"]
    val = summary.get("prompt_mean_s", 0.0)
    return float(val if val > 0 else summary["encode_mean_s"])


def _total_s(block: dict[str, Any], arm: str) -> float:
    summary = block[arm]["summary"]
    val = summary.get("total_mean_s", 0.0)
    return float(val if val > 0 else summary["wall_mean_s"])


def render_plot(in_json: Path, out_png: Path) -> None:
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec

    plt = apply_theme()
    data = load_json(in_json)
    m = data["machines"]
    commit = data.get("commit", "main")

    r3090 = m["rtx3090"]
    r4090 = m["rtx4090"]
    pro6k = m["rtx_pro_6000"]

    h3090 = int(round(r3090.get("gpu", {}).get("host_ram_gib", 62.0)))
    h4090 = int(round(r4090.get("gpu", {}).get("host_ram_gib", 60.0)))

    def fmt_speedup(base: float, val: float) -> str:
        ratio = base / val if val > 0 else 1.0
        return f"{val:.2f} s ({ratio:.1f}×)" if ratio >= 10.0 else f"{val:.2f} s ({ratio:.2f}×)"

    p_3090_t2v = (_prompt_s(r3090["t2v_22f"], "int8"), _prompt_s(r3090["t2v_22f"], "w4a8_mmap"), _prompt_s(r3090["t2v_22f"], "w4a8_pinned"))
    p_4090_t2v = (_prompt_s(r4090["t2v_22f"], "int8"), _prompt_s(r4090["t2v_22f"], "w4a8_mmap"), _prompt_s(r4090["t2v_22f"], "w4a8_pinned"))
    p_3090_st = (_prompt_s(r3090["still_05mp"], "int8"), _prompt_s(r3090["still_05mp"], "w4a8_mmap"), _prompt_s(r3090["still_05mp"], "w4a8_pinned"))
    p_4090_st = (_prompt_s(r4090["still_05mp"], "int8"), _prompt_s(r4090["still_05mp"], "w4a8_mmap"), _prompt_s(r4090["still_05mp"], "w4a8_pinned"))
    p_pro6k = (_prompt_s(pro6k["pinned_3prompt"], "int8"), _prompt_s(pro6k["pinned_3prompt"], "nvfp4_awq"))
    pro6k_pct = (p_pro6k[0] / p_pro6k[1] - 1.0) * 100.0 if p_pro6k[1] > 0 else 0.0

    groups_a = [
        (
            f"RTX 3090 · T2V 22f\n({h3090} GiB host · 960×544)",
            [
                (p_3090_t2v[0], C_INT8, EDGE_INT8, f"{p_3090_t2v[0]:.2f} s"),
                (p_3090_t2v[1], C_W4A8_MMAP, EDGE_W4A8_MMAP, fmt_speedup(p_3090_t2v[0], p_3090_t2v[1])),
                (p_3090_t2v[2], C_W4A8, EDGE_W4A8, fmt_speedup(p_3090_t2v[0], p_3090_t2v[2])),
            ],
        ),
        (
            f"RTX 4090 · T2V 22f\n({h4090} GiB host · 960×544)",
            [
                (p_4090_t2v[0], C_INT8, EDGE_INT8, f"{p_4090_t2v[0]:.2f} s"),
                (p_4090_t2v[1], C_W4A8_MMAP, EDGE_W4A8_MMAP, fmt_speedup(p_4090_t2v[0], p_4090_t2v[1])),
                (p_4090_t2v[2], C_W4A8, EDGE_W4A8, fmt_speedup(p_4090_t2v[0], p_4090_t2v[2])),
            ],
        ),
        (
            "RTX 3090 · Still 0.5 MP\n(warm single-shot)",
            [
                (p_3090_st[0], C_INT8, EDGE_INT8, f"{p_3090_st[0]:.2f} s"),
                (p_3090_st[1], C_W4A8_MMAP, EDGE_W4A8_MMAP, fmt_speedup(p_3090_st[0], p_3090_st[1])),
                (p_3090_st[2], C_W4A8, EDGE_W4A8, fmt_speedup(p_3090_st[0], p_3090_st[2])),
            ],
        ),
        (
            "RTX 4090 · Still 0.5 MP\n(warm single-shot)",
            [
                (p_4090_st[0], C_INT8, EDGE_INT8, f"{p_4090_st[0]:.2f} s"),
                (p_4090_st[1], C_W4A8_MMAP, EDGE_W4A8_MMAP, fmt_speedup(p_4090_st[0], p_4090_st[1])),
                (p_4090_st[2], C_W4A8, EDGE_W4A8, fmt_speedup(p_4090_st[0], p_4090_st[2])),
            ],
        ),
        (
            "RTX PRO 6000 (sm_120)\nReal-HW Pinned (3-prompt)",
            [
                (p_pro6k[0], C_INT8, EDGE_INT8, f"{p_pro6k[0]:.3f} s"),
                (p_pro6k[1], C_NVFP4, EDGE_NVFP4, f"{p_pro6k[1]:.3f} s ({p_pro6k[0] / p_pro6k[1]:.2f}× · +{pro6k_pct:.1f}%)"),
            ],
        ),
    ]

    t_pro_ref = (_total_s(pro6k["ref2va_73f"], "int8"), _total_s(pro6k["ref2va_73f"], "nvfp4_awq"))
    t_pro_t73 = (_total_s(pro6k["t2v_73f"], "int8"), _total_s(pro6k["t2v_73f"], "nvfp4_awq"))
    t_pro_t22 = (_total_s(pro6k["t2v_22f"], "int8"), _total_s(pro6k["t2v_22f"], "nvfp4_awq"))
    t_3090_t22 = (_total_s(r3090["t2v_22f"], "int8"), _total_s(r3090["t2v_22f"], "w4a8_pinned"))
    t_4090_t22 = (_total_s(r4090["t2v_22f"], "int8"), _total_s(r4090["t2v_22f"], "w4a8_pinned"))
    t_4090_st = (_total_s(r4090["still_05mp"], "int8"), _total_s(r4090["still_05mp"], "w4a8_pinned"))

    def fmt_delta(base: float, val: float) -> str:
        delta = val - base
        sign = "−" if delta <= 0 else "+"
        return f"{val:.2f} s ({sign}{abs(delta):.2f} s)"

    groups_b = [
        (
            "RTX PRO 6000 · Ref2VA 73f\n(736×1312 · NVFP4 DiT)",
            [
                (t_pro_ref[0], C_INT8, EDGE_INT8, f"{t_pro_ref[0]:.2f} s"),
                (t_pro_ref[1], C_NVFP4, EDGE_NVFP4, fmt_delta(t_pro_ref[0], t_pro_ref[1])),
            ],
        ),
        (
            "RTX PRO 6000 · T2V 73f\n(736×1312 · NVFP4 DiT)",
            [
                (t_pro_t73[0], C_INT8, EDGE_INT8, f"{t_pro_t73[0]:.2f} s"),
                (t_pro_t73[1], C_NVFP4, EDGE_NVFP4, fmt_delta(t_pro_t73[0], t_pro_t73[1])),
            ],
        ),
        (
            "RTX PRO 6000 · T2V 22f\n(736×1312 · NVFP4 DiT)",
            [
                (t_pro_t22[0], C_INT8, EDGE_INT8, f"{t_pro_t22[0]:.2f} s"),
                (t_pro_t22[1], C_NVFP4, EDGE_NVFP4, fmt_delta(t_pro_t22[0], t_pro_t22[1])),
            ],
        ),
        (
            "RTX 3090 · T2V 22f\n(960×544 · W4A8 DiT)",
            [
                (t_3090_t22[0], C_INT8, EDGE_INT8, f"{t_3090_t22[0]:.2f} s"),
                (t_3090_t22[1], C_W4A8, EDGE_W4A8, fmt_speedup(t_3090_t22[0], t_3090_t22[1])),
            ],
        ),
        (
            "RTX 4090 · T2V 22f\n(960×544 · W4A8 DiT)",
            [
                (t_4090_t22[0], C_INT8, EDGE_INT8, f"{t_4090_t22[0]:.2f} s"),
                (t_4090_t22[1], C_W4A8, EDGE_W4A8, fmt_speedup(t_4090_t22[0], t_4090_t22[1])),
            ],
        ),
        (
            "RTX 4090 · Still 0.5 MP\n(960×544 · W4A8 DiT)",
            [
                (t_4090_st[0], C_INT8, EDGE_INT8, f"{t_4090_st[0]:.2f} s"),
                (t_4090_st[1], C_W4A8, EDGE_W4A8, fmt_speedup(t_4090_st[0], t_4090_st[1])),
            ],
        ),
    ]

    fig = plt.figure(figsize=(15.8, 7.2), facecolor=BG_PAPER)
    gs = GridSpec(1, 2, left=0.145, right=0.975, top=0.715, bottom=0.135, wspace=0.39)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    max_a = max(val for _, bars in groups_a for val, _, _, _ in bars)
    y_centers_a: list[float] = []
    y_labels_a: list[str] = []
    bar_h_a = 0.24
    cursor = 0.0
    for label, bars in groups_a:
        span = len(bars) * bar_h_a
        y_centers_a.append(cursor + span / 2.0)
        y_labels_a.append(label)
        for j, (val, col, ec, txt) in enumerate(bars):
            y = cursor + (j + 0.5) * bar_h_a
            ax1.barh(y, val, height=bar_h_a * 0.88, color=col, edgecolor=ec, linewidth=0.65, zorder=3)
            ax1.text(val + max_a * 0.018, y, txt, va="center", ha="left", fontsize=7.9, fontweight="bold", color=col, zorder=4)
        cursor += span + 0.34
    ax1.invert_yaxis()
    ax1.set_yticks(y_centers_a)
    ax1.set_yticklabels(y_labels_a, fontsize=8.3)
    ax1.set_xlim(0, max(max_a * 1.26, 1.5))
    style_axes(
        ax1,
        grid_axis="x",
        title="(a) Qwen3-VL 32B Prompt Encode Latency",
        xlabel=f"Prompt Encode Time, seconds ({DOWN_ARROW} lower is better)",
    )

    max_b = max(val for _, bars in groups_b for val, _, _, _ in bars)
    y_centers_b: list[float] = []
    y_labels_b: list[str] = []
    bar_h_b = 0.28
    cursor = 0.0
    for label, bars in groups_b:
        span = len(bars) * bar_h_b
        y_centers_b.append(cursor + span / 2.0)
        y_labels_b.append(label)
        for j, (val, col, ec, txt) in enumerate(bars):
            y = cursor + (j + 0.5) * bar_h_b
            ax2.barh(y, val, height=bar_h_b * 0.86, color=col, edgecolor=ec, linewidth=0.65, zorder=3)
            ax2.text(val + max_b * 0.016, y, txt, va="center", ha="left", fontsize=7.9, fontweight="bold", color=col, zorder=4)
        cursor += span + 0.32
    ax2.invert_yaxis()
    ax2.set_yticks(y_centers_b)
    ax2.set_yticklabels(y_labels_b, fontsize=8.3)
    ax2.set_xlim(0, max_b * 1.33)
    style_axes(
        ax2,
        grid_axis="x",
        title="(b) Apples-to-Apples End-to-End Render Time",
        xlabel=f"Total Render Time, seconds ({DOWN_ARROW} lower is better)",
    )

    legend_handles = [
        mpatches.Patch(facecolor=C_INT8, edgecolor=EDGE_INT8, label="INT8 convrot (27.14 GB · baseline)"),
        mpatches.Patch(facecolor=C_W4A8_MMAP, edgecolor=EDGE_W4A8_MMAP, label="W4A8 INT4 (14.73 GB · mmap_stream)"),
        mpatches.Patch(facecolor=C_W4A8, edgecolor=EDGE_W4A8, label="W4A8 INT4 (14.73 GB · pinned RAM · cos 0.99995)"),
        mpatches.Patch(facecolor=C_NVFP4, edgecolor=EDGE_NVFP4, label="Comfy-Org NVFP4-AWQ (15.69 GB · Blackwell sm_120 · cos 0.99990)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 0.862), ncol=2, frameon=True, fontsize=8.2)

    add_header_footer(
        fig,
        title="Qwen3-VL 32B 4-Bit Text Encoders · Prompt Encode & Total Render Time Across GPUs",
        subtitle=f"Measured on RTX 3090 ({h3090} GiB host), RTX 4090 ({h4090} GiB host), and RTX PRO 6000 Blackwell (sm_120) · Disk size: 27.14 GB INT8 {RIGHT_ARROW} 14.73 GB W4A8 (−45.7%) / 15.69 GB NVFP4-AWQ (−42.2%).",
        footer_left="Same GPU, DiT, canonical prompt, and seed per row (uncached encode). On 60–64 GB hosts, 14.73 GB W4A8 fits in pinned RAM where 27.14 GB INT8 falls back to mmap_stream.",
        footer_right=f"sfumato-ai/tela ({commit}) · sm_86 / sm_89 / sm_120",
        y_title=0.942,
        y_sub=0.898,
    )
    add_plate_border(fig)
    save_figure(fig, out_png)
    print(f"Saved plot: {out_png} ({out_png.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark and plot Qwen3-VL 32B 4-bit text encoders across GPUs.")
    ap.add_argument("--bench", action="store_true", help="Run GPU benchmark for --machine and save JSON.")
    ap.add_argument("--machine", choices=("rtx3090", "rtx4090", "rtx_pro_6000"), default="rtx4090")
    ap.add_argument("--merge", nargs="+", type=Path, help="Merge per-machine JSON files into --out-json.")
    ap.add_argument("--plot", type=Path, help="Render 300-DPI PNG from merged JSON.")
    ap.add_argument("--out-json", type=Path, default=Path("metrics_text_encoder_4bit.json"))
    ap.add_argument("--out-png", type=Path, default=Path("docs/assets/fig_text_encoder_4bit.png"))
    ap.add_argument("--tela-bin", default="tela")
    ap.add_argument("--models-dir", default=str(Path.home() / "ComfyUI" / "models"))
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--work-dir", default="/tmp/tela_bench_te")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--port", type=int, default=8799)
    args = ap.parse_args()

    if not args.bench and not args.merge and not args.plot:
        ap.error("Specify --bench, --merge, and/or --plot <json>")
    if args.bench:
        run_bench(args)
    if args.merge:
        merge_jsons(args.merge, args.out_json)
    if args.plot:
        render_plot(args.plot, args.out_png)


if __name__ == "__main__":
    main()
