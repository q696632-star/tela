#!/usr/bin/env python3
"""Closed-form Ridge calibration for Plato Keys (compatible with tela --plato-key and ComfyUI-PlatoKeys).

Supports two input modes:
  1. Pre-extracted embedding pairs (`--train-x` / `--train-y`, optional `--val-x` / `--val-y`,
     optional `--vision-x` / `--vision-y` for multimodal tag==0 rows, optional `--token0-sink`).
  2. Direct Hugging Face model pair (`--source` / `--target` + `--prompts-file`), running sequential
     pass-1 source -> pass-2 target streaming float64 sufficient statistics.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

_EPS = 1e-12
_DEFAULT_ALPHAS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)


@dataclass
class SufficientStats:
    d_x: int
    d_y: int
    weight_sum: float = 0.0
    token_count: int = 0
    prompt_count: int = 0
    sum_x: torch.Tensor = field(init=False)
    sum_y: torch.Tensor = field(init=False)
    sum_xx: torch.Tensor = field(init=False)
    sum_xy: torch.Tensor = field(init=False)
    sum_yy: torch.Tensor = field(init=False)
    sum_x_norm_sq: float = 0.0
    sum_y_norm_sq: float = 0.0

    def __post_init__(self) -> None:
        self.sum_x = torch.zeros(self.d_x, dtype=torch.float64)
        self.sum_y = torch.zeros(self.d_y, dtype=torch.float64)
        self.sum_xx = torch.zeros((self.d_x, self.d_x), dtype=torch.float64)
        self.sum_xy = torch.zeros((self.d_x, self.d_y), dtype=torch.float64)
        self.sum_yy = torch.zeros((self.d_y, self.d_y), dtype=torch.float64)

    @torch.no_grad()
    def update(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        weights: torch.Tensor | None = None,
        num_prompts: int = 0,
    ) -> None:
        x64 = x.detach().to(device="cpu", dtype=torch.float64)
        y64 = y.detach().to(device="cpu", dtype=torch.float64)
        if x64.ndim != 2 or y64.ndim != 2:
            raise ValueError(f"Expected 2D tensors, got {tuple(x64.shape)} and {tuple(y64.shape)}")
        if x64.shape[0] != y64.shape[0]:
            raise ValueError(f"Row mismatch: x has {x64.shape[0]}, y has {y64.shape[0]}")
        if x64.shape[1] != self.d_x or y64.shape[1] != self.d_y:
            raise ValueError(
                f"Dim mismatch: expected ({self.d_x}, {self.d_y}), got ({x64.shape[1]}, {y64.shape[1]})"
            )
        if x64.shape[0] == 0:
            return
        if weights is None:
            self.weight_sum += float(x64.shape[0])
            self.sum_x.add_(x64.sum(dim=0))
            self.sum_y.add_(y64.sum(dim=0))
            self.sum_xx.addmm_(x64.T, x64)
            self.sum_xy.addmm_(x64.T, y64)
            self.sum_yy.addmm_(y64.T, y64)
            self.sum_x_norm_sq += float((x64 * x64).sum().item())
            self.sum_y_norm_sq += float((y64 * y64).sum().item())
        else:
            w = weights.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            if w.shape[0] != x64.shape[0]:
                raise ValueError(f"Weight length {w.shape[0]} != batch rows {x64.shape[0]}")
            wx = x64 * w.unsqueeze(1)
            wy = y64 * w.unsqueeze(1)
            self.weight_sum += float(w.sum().item())
            self.sum_x.add_(wx.sum(dim=0))
            self.sum_y.add_(wy.sum(dim=0))
            self.sum_xx.addmm_(wx.T, x64)
            self.sum_xy.addmm_(wx.T, y64)
            self.sum_yy.addmm_(wy.T, y64)
            self.sum_x_norm_sq += float((wx * x64).sum().item())
            self.sum_y_norm_sq += float((wy * y64).sum().item())
        self.token_count += int(x64.shape[0])
        self.prompt_count += int(num_prompts)

    def centered(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.weight_sum <= 0.0:
            raise ValueError("Cannot compute centered statistics from empty SufficientStats.")
        w_sum = self.weight_sum
        mu_x = self.sum_x / w_sum
        mu_y = self.sum_y / w_sum
        m_xx = self.sum_xx - w_sum * torch.outer(mu_x, mu_x)
        m_xy = self.sum_xy - w_sum * torch.outer(mu_x, mu_y)
        m_yy = self.sum_yy - w_sum * torch.outer(mu_y, mu_y)
        m_xx = 0.5 * (m_xx + m_xx.T)
        m_yy = 0.5 * (m_yy + m_yy.T)
        return mu_x, mu_y, m_xx, m_xy, m_yy

    @property
    def source_token_rms(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return math.sqrt(max(self.sum_x_norm_sq / (self.weight_sum * self.d_x), 0.0))

    @property
    def target_token_rms(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return math.sqrt(max(self.sum_y_norm_sq / (self.weight_sum * self.d_y), 0.0))


@dataclass
class RidgeSolution:
    weight: torch.Tensor  # [d_target, d_source]
    mu_x: torch.Tensor  # [d_source]
    mu_y: torch.Tensor  # [d_target]
    alpha: float
    scale: float
    source_token_rms: float
    target_token_rms: float
    metrics: dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def evaluate_solution(sol: RidgeSolution, val_x: torch.Tensor, val_y: torch.Tensor) -> dict[str, float]:
    x = val_x.detach().to(device="cpu", dtype=torch.float32)
    y = val_y.detach().to(device="cpu", dtype=torch.float32)
    y_hat = torch.nn.functional.linear(x - sol.mu_x, sol.weight) + sol.mu_y
    n_hat = y_hat.norm(dim=-1).clamp_min(_EPS)
    n_ref = y.norm(dim=-1).clamp_min(_EPS)
    token_cos = float(((y_hat * y).sum(dim=-1) / (n_hat * n_ref)).mean().item())
    yh_c = y_hat - sol.mu_y
    y_c = y - sol.mu_y
    centered_cos = float(
        ((yh_c * y_c).sum(dim=-1) / (yh_c.norm(dim=-1).clamp_min(_EPS) * y_c.norm(dim=-1).clamp_min(_EPS)))
        .mean()
        .item()
    )
    diff_sq = float((y_hat - y).pow(2).sum().item())
    y_sq = float(y.pow(2).sum().clamp_min(_EPS).item())
    yc_sq = float(y_c.pow(2).sum().clamp_min(_EPS).item())
    std_hat = y_hat.std(dim=0, unbiased=False)
    std_ref = y.std(dim=0, unbiased=False)
    sh_c = std_hat - std_hat.mean()
    sr_c = std_ref - std_ref.mean()
    denom = float((sh_c.norm() * sr_c.norm()).clamp_min(_EPS).item())
    return {
        "token_cosine": token_cos,
        "centered_cosine": centered_cos,
        "rel_l2": math.sqrt(diff_sq / y_sq),
        "r2": 1.0 - (diff_sq / yc_sq),
        "norm_ratio": float((n_hat / n_ref).mean().item()),
        "channel_std_corr": float(((sh_c * sr_c).sum() / denom).item()),
    }


@torch.no_grad()
def fit_ridge(
    stats: SufficientStats,
    *,
    alpha: float | None = None,
    alphas: Iterable[float] = _DEFAULT_ALPHAS,
    val_x: torch.Tensor | None = None,
    val_y: torch.Tensor | None = None,
    match_variance: bool = False,
) -> RidgeSolution:
    mu_x, mu_y, m_xx, m_xy, m_yy = stats.centered()
    evals, evecs = torch.linalg.eigh(m_xx)
    evals = evals.clamp_min(0.0)
    mean_eig = float(evals.mean().clamp_min(_EPS).item())
    qt_mxy = evecs.T @ m_xy

    def _solve_for(a_val: float) -> torch.Tensor:
        inv = 1.0 / (evals + a_val * mean_eig)
        return evecs @ (inv.unsqueeze(1) * qt_mxy)

    if alpha is not None:
        best_alpha = float(alpha)
        a_mat = _solve_for(best_alpha)
    elif val_x is not None and val_y is not None and val_x.shape[0] > 0:
        vx_c = val_x.detach().to(device="cpu", dtype=torch.float64) - mu_x
        vy_c = val_y.detach().to(device="cpu", dtype=torch.float64) - mu_y
        vy_c_norm = vy_c.norm(dim=-1).clamp_min(_EPS)
        vy_c_sq = vy_c.pow(2).sum().clamp_min(_EPS)
        best_score = -1e9
        best_alpha = 1e-2
        best_a = None
        for cand in alphas:
            cand_a = _solve_for(float(cand))
            pred_c = vx_c @ cand_a
            pred_c_norm = pred_c.norm(dim=-1).clamp_min(_EPS)
            centered_cos = float(((pred_c * vy_c).sum(dim=-1) / (pred_c_norm * vy_c_norm)).mean().item())
            mse_ratio = float(((pred_c - vy_c).pow(2).sum() / vy_c_sq).item())
            score = centered_cos - 0.1 * mse_ratio
            if score > best_score:
                best_score = score
                best_alpha = float(cand)
                best_a = cand_a
        assert best_a is not None
        a_mat = best_a
    else:
        best_alpha = 1e-2
        a_mat = _solve_for(best_alpha)

    scale = 1.0
    if match_variance:
        pred_energy = float(torch.sum((m_xx @ a_mat) * a_mat).clamp_min(_EPS).item())
        target_energy = float(torch.trace(m_yy).clamp_min(_EPS).item())
        scale = math.sqrt(target_energy / pred_energy)
        a_mat = a_mat * scale

    sol = RidgeSolution(
        weight=a_mat.T.contiguous().to(torch.float32),
        mu_x=mu_x.to(torch.float32),
        mu_y=mu_y.to(torch.float32),
        alpha=best_alpha,
        scale=scale,
        source_token_rms=stats.source_token_rms,
        target_token_rms=stats.target_token_rms,
    )
    if val_x is not None and val_y is not None and val_x.shape[0] > 0:
        sol.metrics = evaluate_solution(sol, val_x, val_y)
    return sol


def load_tensor(path: Path) -> torch.Tensor:
    if path.suffix == ".safetensors":
        data = load_file(str(path), device="cpu")
        if len(data) != 1:
            raise ValueError(f"{path}: expected 1 tensor, found {sorted(data.keys())}")
        return next(iter(data.values()))
    if path.suffix == ".npy":
        import numpy as np

        return torch.from_numpy(np.load(str(path)))
    loaded = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(loaded, dict):
        if len(loaded) != 1:
            raise ValueError(f"{path}: expected single tensor or 1-key dict, found {sorted(loaded.keys())}")
        return next(iter(loaded.values()))
    return loaded


def resolve_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def read_prompts(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix == ".jsonl":
        out = []
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            text = obj.get("prompt") if isinstance(obj, dict) else str(obj)
            if text:
                out.append(str(text))
        return out
    return [ln.strip() for ln in lines if ln.strip()]


def unwrap_text_backbone(model: Any) -> Any:
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    return model


def load_hf_backbone(model_id: str, dtype: torch.dtype) -> tuple[Any, Any]:
    from transformers import AutoModel

    kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True, "dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    try:
        model = AutoModel.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModel.from_pretrained(model_id, **kwargs)
    model.eval()
    backbone = unwrap_text_backbone(model)
    for container in (model, getattr(model, "model", None)):
        if container is not None and hasattr(container, "visual"):
            try:
                container.visual = None
            except Exception:
                pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, backbone


@torch.no_grad()
def forward_hidden(
    backbone: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_spec: str,
    apply_norm: bool,
) -> torch.Tensor:
    want_last = layer_spec.strip().lower() == "last"
    layers = getattr(backbone, "layers", None)
    if want_last and not apply_norm and getattr(backbone, "norm", None) is not None and layers is not None and len(layers) > 0:
        captured: list[torch.Tensor] = []

        def _capture_last(_module: Any, _inputs: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            captured.append(hs)

        handle = layers[-1].register_forward_hook(_capture_last)
        try:
            backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
        finally:
            handle.remove()
        if captured:
            return captured[0]

    out = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=not want_last,
        use_cache=False,
        return_dict=True,
    )
    if want_last:
        return out.last_hidden_state if getattr(out, "last_hidden_state", None) is not None else out.hidden_states[-1]
    hs = out.hidden_states[int(layer_spec)]
    if apply_norm and getattr(backbone, "norm", None) is not None:
        hs = backbone.norm(hs)
    return hs


def collect_hf_stats(args: argparse.Namespace) -> tuple[SufficientStats, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    from transformers import AutoTokenizer

    prompts = read_prompts(Path(args.prompts_file))
    if not prompts:
        raise ValueError(f"No prompts found in {args.prompts_file}")
    tok_src = AutoTokenizer.from_pretrained(args.source, trust_remote_code=True)
    tok_tgt = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    tok_src.padding_side = "right"
    if tok_src.pad_token_id is None:
        tok_src.pad_token = tok_src.eos_token
    if tok_src(prompts[:8], add_special_tokens=False)["input_ids"] != tok_tgt(prompts[:8], add_special_tokens=False)["input_ids"]:
        raise RuntimeError("Source and target tokenizers produced different token IDs on sample prompts.")
    del tok_tgt

    encoded = tok_src(prompts, add_special_tokens=False, truncation=True, max_length=args.max_length)["input_ids"]
    n_val = min(args.val_prompts, max(1, len(encoded) // 10)) if len(encoded) >= 10 else 0
    val_ids = sorted(encoded[:n_val], key=len)
    train_ids = sorted(encoded[n_val:], key=len)
    pad_id = int(tok_src.pad_token_id)

    def make_batches(seqs: list[list[int]]) -> list[tuple[torch.Tensor, torch.Tensor, list[int]]]:
        batches = []
        for i in range(0, len(seqs), args.batch_size):
            chunk = seqs[i : i + args.batch_size]
            lens = [len(s) for s in chunk]
            max_l = max(lens)
            ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_l), dtype=torch.long)
            for r, seq in enumerate(chunk):
                ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[r, : len(seq)] = 1
            batches.append((ids, mask, lens))
        return batches

    train_batches = make_batches(train_ids)
    val_batches = make_batches(val_ids)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    start_tok = 1 if args.capture_token0_sink else 0

    def _slice_rows(h_cpu: torch.Tensor, lens: list[int]) -> torch.Tensor:
        parts = [h_cpu[r, start_tok:l] for r, l in enumerate(lens) if l > start_tok]
        if not parts:
            return h_cpu.new_empty((0, h_cpu.shape[-1]))
        return torch.cat(parts, dim=0)

    cache_dir = Path(tempfile.mkdtemp(prefix="tela_plato_calib_"))
    try:
        src_model, src_bb = load_hf_backbone(args.source, dtype)
        d_source = 0
        for split, batches in (("train", train_batches), ("val", val_batches)):
            for idx, (ids, mask, lens) in enumerate(batches):
                hs = forward_hidden(src_bb, ids.to(device), mask.to(device), args.source_layer, args.source_layer_norm)
                h_cpu = hs.detach().to(device="cpu", dtype=torch.bfloat16)
                flat = _slice_rows(h_cpu, lens)
                d_source = int(flat.shape[-1])
                torch.save({"x": flat, "n_prompts": len(lens)}, cache_dir / f"{split}_{idx:05d}.pt")
        del src_bb, src_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tgt_model, tgt_bb = load_hf_backbone(args.target, dtype)
        stats: SufficientStats | None = None
        sink_sum: torch.Tensor | None = None
        sink_count = 0
        for idx, (ids, mask, lens) in enumerate(train_batches):
            hs = forward_hidden(tgt_bb, ids.to(device), mask.to(device), args.target_layer, args.target_layer_norm)
            h_cpu = hs.detach().to(device="cpu", dtype=torch.float32)
            if args.capture_token0_sink:
                t0 = h_cpu[:, 0, :].to(torch.float64).sum(dim=0)
                sink_sum = t0 if sink_sum is None else (sink_sum + t0)
                sink_count += h_cpu.shape[0]
            y_flat = _slice_rows(h_cpu, lens)
            chunk = torch.load(cache_dir / f"train_{idx:05d}.pt", map_location="cpu", weights_only=True)
            if stats is None:
                stats = SufficientStats(d_source, int(y_flat.shape[-1]))
            stats.update(chunk["x"], y_flat, num_prompts=int(chunk["n_prompts"]))

        val_xs, val_ys = [], []
        for idx, (ids, mask, lens) in enumerate(val_batches):
            hs = forward_hidden(tgt_bb, ids.to(device), mask.to(device), args.target_layer, args.target_layer_norm)
            h_cpu = hs.detach().to(device="cpu", dtype=torch.float32)
            val_ys.append(_slice_rows(h_cpu, lens))
            val_xs.append(torch.load(cache_dir / f"val_{idx:05d}.pt", map_location="cpu", weights_only=True)["x"])
        del tgt_bb, tgt_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    assert stats is not None
    val_x = torch.cat(val_xs, dim=0) if val_xs else None
    val_y = torch.cat(val_ys, dim=0) if val_ys else None
    token0_sink = (sink_sum / float(sink_count)).to(torch.float32) if (sink_sum is not None and sink_count > 0) else None
    return stats, val_x, val_y, token0_sink


def save_plato_key(
    out_path: Path,
    text_sol: RidgeSolution,
    *,
    vision_sol: RidgeSolution | None,
    token0_sink: torch.Tensor | None,
    save_dtype: torch.dtype,
    contrast: float,
    source_model: str,
    target_model: str,
    num_prompts: int,
    num_tokens: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "weight": text_sol.weight.detach().to(device="cpu", dtype=save_dtype).contiguous(),
        "mu_x": text_sol.mu_x.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "mu_y": text_sol.mu_y.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "scale": torch.tensor([float(text_sol.scale)], dtype=torch.float32),
        "source_token_rms": torch.tensor([float(text_sol.source_token_rms)], dtype=torch.float32),
        "target_token_rms": torch.tensor([float(text_sol.target_token_rms)], dtype=torch.float32),
    }
    if vision_sol is not None:
        tensors["weight_vision"] = vision_sol.weight.detach().to(device="cpu", dtype=save_dtype).contiguous()
        tensors["mu_x_vision"] = vision_sol.mu_x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors["mu_y_vision"] = vision_sol.mu_y.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if token0_sink is not None:
        tensors["token0_sink"] = token0_sink.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()

    metadata = {
        "plato.format_version": "1",
        "plato.method": "ridge_norm" if text_sol.scale != 1.0 else "ridge",
        "plato.source_model": source_model,
        "plato.target_model": target_model,
        "plato.d_source": str(int(text_sol.weight.shape[1])),
        "plato.d_target": str(int(text_sol.weight.shape[0])),
        "plato.scale": str(float(text_sol.scale)),
        "plato.ridge_alpha": str(float(text_sol.alpha)),
        "plato.contrast": str(float(contrast)),
        "plato.num_prompts": str(int(num_prompts)),
        "plato.num_tokens": str(int(num_tokens)),
        "plato.metrics": json.dumps(text_sol.metrics, sort_keys=True),
    }
    save_file(tensors, str(out_path), metadata=metadata)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate a closed-form Ridge PlatoKey (.safetensors) for tela.")
    p.add_argument("--train-x", type=Path, help="Pre-extracted source embeddings [N, d_source] (.pt/.safetensors/.npy)")
    p.add_argument("--train-y", type=Path, help="Pre-extracted target embeddings [N, d_target] (.pt/.safetensors/.npy)")
    p.add_argument("--val-x", type=Path, help="Optional held-out source embeddings [M, d_source]")
    p.add_argument("--val-y", type=Path, help="Optional held-out target embeddings [M, d_target]")
    p.add_argument("--vision-x", type=Path, help="Optional vision source embeddings [Nv, d_source]")
    p.add_argument("--vision-y", type=Path, help="Optional vision target embeddings [Nv, d_target]")
    p.add_argument("--vision-val-x", type=Path, help="Optional vision held-out source embeddings")
    p.add_argument("--vision-val-y", type=Path, help="Optional vision held-out target embeddings")
    p.add_argument("--vision-max-rms", type=float, default=40.0, help="Filter target vision outlier sinks above RMS")
    p.add_argument("--token0-sink", type=Path, help="Optional target token-0 sink vector [d_target]")
    p.add_argument("--source", type=str, help="Source Hugging Face model id or local path")
    p.add_argument("--target", type=str, help="Target Hugging Face model id or local path")
    p.add_argument("--prompts-file", type=Path, help="Prompt corpus (.txt or .jsonl) for HF model calibration")
    p.add_argument("--source-layer", type=str, default="last")
    p.add_argument("--target-layer", type=str, default="last")
    p.add_argument("--source-layer-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--target-layer-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--capture-token0-sink", action="store_true")
    p.add_argument("--val-prompts", type=int, default=150)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--alpha", type=float, default=None, help="Fixed scale-invariant Ridge alpha (auto-sweeps if omitted)")
    p.add_argument("--match-variance", action="store_true", help="Rescale W to match tr(M_yy)")
    p.add_argument("--contrast", type=float, default=1.0)
    p.add_argument("--save-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("-o", "--out", type=Path, required=True, help="Output .safetensors PlatoKey path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_x is not None and args.train_y is not None:
        tx = load_tensor(args.train_x)
        ty = load_tensor(args.train_y)
        stats = SufficientStats(int(tx.shape[1]), int(ty.shape[1]))
        stats.update(tx, ty)
        val_x = load_tensor(args.val_x) if args.val_x else None
        val_y = load_tensor(args.val_y) if args.val_y else None
        token0_sink = load_tensor(args.token0_sink) if args.token0_sink else None
    elif args.source and args.target and args.prompts_file:
        stats, val_x, val_y, token0_sink = collect_hf_stats(args)
        if args.token0_sink:
            token0_sink = load_tensor(args.token0_sink)
    else:
        raise SystemExit("Provide either (--train-x and --train-y) or (--source, --target, and --prompts-file).")

    text_sol = fit_ridge(stats, alpha=args.alpha, val_x=val_x, val_y=val_y, match_variance=args.match_variance)

    vision_sol: RidgeSolution | None = None
    if args.vision_x is not None and args.vision_y is not None:
        vx = load_tensor(args.vision_x)
        vy = load_tensor(args.vision_y)
        if args.vision_max_rms > 0.0:
            rms = vy.to(torch.float32).pow(2).mean(dim=-1).sqrt()
            keep = rms < float(args.vision_max_rms)
            vx, vy = vx[keep], vy[keep]
        v_stats = SufficientStats(int(vx.shape[1]), int(vy.shape[1]))
        v_stats.update(vx, vy)
        vvx = load_tensor(args.vision_val_x) if args.vision_val_x else None
        vvy = load_tensor(args.vision_val_y) if args.vision_val_y else None
        vision_sol = fit_ridge(v_stats, alpha=args.alpha, val_x=vvx, val_y=vvy, match_variance=args.match_variance)

    save_plato_key(
        args.out,
        text_sol,
        vision_sol=vision_sol,
        token0_sink=token0_sink,
        save_dtype=resolve_dtype(args.save_dtype),
        contrast=args.contrast,
        source_model=args.source or "",
        target_model=args.target or "",
        num_prompts=stats.prompt_count,
        num_tokens=stats.token_count,
    )
    print(
        f"saved {args.out}: {stats.d_x}->{stats.d_y} alpha={text_sol.alpha:.2e} "
        f"scale={text_sol.scale:.4f} vision={vision_sol is not None} sink={token0_sink is not None}"
    )
    if text_sol.metrics:
        print("val metrics:", json.dumps(text_sol.metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
