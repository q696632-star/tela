#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DPI = 300
BG_PAPER = "#FAF9F6"
BG_AXES = "#FFFFFF"
INK = "#141414"
INK_SUB = "#57534E"
INK_MUTED = "#78716C"
GRID = "#E7E5DF"
SPINE = "#C7C3B9"
PLATE_EDGE = "#DDD9CE"

C_COMFY = "#B91C1C"
C_INT8 = "#18181B"
C_W4A8 = "#0F766E"
C_W4A8_MMAP = "#67A9A1"
C_NVFP4 = "#2563EB"
C_LIMIT = "#DC2626"

EDGE_COMFY = "#7F1D1D"
EDGE_INT8 = "#09090B"
EDGE_W4A8 = "#115E59"
EDGE_W4A8_MMAP = "#4A847D"
EDGE_NVFP4 = "#1D4ED8"

DOWN_ARROW = r"$\downarrow$"
RIGHT_ARROW = r"$\rightarrow$"

KNOTS_PIKA = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
KNOTS_PDD = "1.0,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.0"

CANONICAL_SECTION_MAP = {
    "Scene 1:": ("crush", 1489),
    "Scene 2:": ("night_car", 1490),
    "Scene 3:": ("milan_cafe_i2v", 1494),
    "Scene 4:": ("cara_bed_whisper", 42),
    "H3-Image 1:": ("ig_01_diner_cara", 101),
    "H3-Image 2:": ("ig_02_matcha_cafe_cara", 202),
    "H3-Image 3:": ("ig_03_golden_hallway_cara", 303),
    "H3-Image 4:": ("ig_04_boutique_flash_cara", 404),
    "H3-Image 5:": ("ig_03_golden_hallway_t2i", 303),
    "H3-Image 6:": ("dama_milan_cafe", 1491),
}

CANONICAL_ASSET_FILENAMES = {
    "dama_sheet": "dama_sheet_final.png",
    "dama_milan_cafe": "dama_4mp_milan_cafe.png",
    "cara_face": "cara-face.png",
    "guide_crush_3s": "guide-crush-3s.mp4",
    "guide_night_car_3s": "drive-car-night-3s.mp4",
}


def repo_root(start: Path | None = None) -> Path:
    cur = (start or Path(__file__)).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "docs" / "calibration" / "canonical_scenes.md").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repo root containing docs/calibration/canonical_scenes.md")


def load_canonical_scenes(root: Path | None = None) -> dict[str, dict[str, Any]]:
    md_path = repo_root(root) / "docs" / "calibration" / "canonical_scenes.md"
    text = md_path.read_text(encoding="utf-8")
    scenes: dict[str, dict[str, Any]] = {}
    asset_paths: dict[str, dict[str, str]] = {}

    for line in text.splitlines():
        if not line.startswith("| **"):
            continue
        cols = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cols) < 4:
            continue
        url = cols[1]
        filename = url.rsplit("/", 1)[-1]
        asset_paths[filename] = {
            "url": url,
            "rtx3090": "" if cols[2] in ("—", "-") else cols[2],
            "rtx4090": "" if cols[3] in ("—", "-") else cols[3],
        }

    heading_re = re.compile(r"^#{2,3}\s+(.+)$", re.M)
    matches = list(heading_re.finditer(text))
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        scene_meta = None
        for prefix, meta in CANONICAL_SECTION_MAP.items():
            if heading.startswith(prefix):
                scene_meta = meta
                break
        if scene_meta is None:
            continue
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[match.end():end_pos]
        code_match = re.search(r"```text\s*\n(.*?)\n```", body, re.S)
        if not code_match:
            continue
        scene_key, seed = scene_meta
        scenes[scene_key] = {
            "key": scene_key,
            "heading": heading,
            "seed": seed,
            "prompt": code_match.group(1).strip(),
        }

    return {"scenes": scenes, "assets": asset_paths}


def canonical_prompt(scene_key: str, root: Path | None = None) -> tuple[str, int]:
    registry = load_canonical_scenes(root)
    entry = registry["scenes"][scene_key]
    return entry["prompt"], int(entry["seed"])


def resolve_asset(asset_key_or_name: str, assets_dir: Path | None = None, root: Path | None = None) -> Path:
    filename = CANONICAL_ASSET_FILENAMES.get(asset_key_or_name, asset_key_or_name)
    candidates: list[Path] = []
    if assets_dir is not None:
        candidates.append(assets_dir / filename)
        candidates.append(assets_dir / "refs" / filename)
        candidates.append(assets_dir / "guides" / filename)
    registry = load_canonical_scenes(root)
    meta = registry["assets"].get(filename, {})
    for host_key in ("rtx4090", "rtx3090"):
        raw = meta.get(host_key, "")
        if raw:
            candidates.append(Path(raw).expanduser())
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Canonical asset {filename!r} not found (searched: {searched})")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def git_short_rev(root: Path | None = None) -> str:
    try:
        cwd = str(repo_root(root))
    except FileNotFoundError:
        cwd = None
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def query_gpu_info() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version,power.limit",
            "--format=csv,noheader",
        ],
        text=True,
    )
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    host_ram_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                host_ram_gib = round(kb / (1024.0 * 1024.0), 1)
                break
    return {
        "name": parts[0],
        "cc": parts[1],
        "vram": parts[2],
        "driver": parts[3],
        "power_limit": parts[4],
        "host_ram_gib": host_ram_gib,
    }


def wait_gpu_idle(max_util_pct: int = 5, poll_s: float = 5.0, timeout_s: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        util = int(float(out.strip().splitlines()[0].strip()))
        if util <= max_util_pct:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"GPU remained busy ({util}% > {max_util_pct}%) for {timeout_s:.0f}s")
        time.sleep(poll_s)


@contextlib.contextmanager
def gpu_lock(lock_path: Path = Path("/tmp/tela_gpu_bench.lock")):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def warm_file(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}")
    t0 = time.perf_counter()
    with path.open("rb") as handle:
        while handle.read(32 * 1024 * 1024):
            pass
    return round(time.perf_counter() - t0, 3)


class GpuPoller:
    def __init__(self, interval_ms: int = 100) -> None:
        self.interval_s = max(0.02, interval_ms / 1000.0)
        self.peak_mib = 0
        self.sm_mhz: list[int] = []
        self.power_w: list[float] = []
        self.temp_c: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,clocks.current.sm,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2.0,
                )
                parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
                mib = int(float(parts[0]))
                if mib > self.peak_mib:
                    self.peak_mib = mib
                self.sm_mhz.append(int(float(parts[1])))
                self.power_w.append(float(parts[2]))
                self.temp_c.append(int(float(parts[3])))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GpuPoller:
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        clocks = sorted(self.sm_mhz)
        power = sorted(self.power_w)
        return {
            "peak_vram_mib": self.peak_mib,
            "peak_vram_gib": round(self.peak_mib / 1024.0, 2),
            "sm_clock_med_mhz": clocks[len(clocks) // 2] if clocks else 0,
            "power_med_w": round(power[len(power) // 2], 1) if power else 0.0,
            "max_temp_c": max(self.temp_c) if self.temp_c else 0,
        }


def parse_tela_log(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    ms_keys = (
        "prompt_ms",
        "sheet_ms",
        "keyframe_ms",
        "guide_ms",
        "sound_ms",
        "pack_ms",
        "restore_ms",
        "sample_ms",
        "decode_ms",
        "encode_ms",
        "total_ms",
    )
    for key in ms_keys:
        hits = re.findall(rf"\b{key}=([0-9]+(?:\.[0-9]+)?)", text)
        if hits:
            parsed[key] = float(hits[-1])

    for name, pat in (
        ("perf_dit_s", r"\[tela:perf\][^\n]*\bdit=([0-9]+(?:\.[0-9]+)?)s"),
        ("perf_total_s", r"\[tela:perf\][^\n]*\btotal=([0-9]+(?:\.[0-9]+)?)s"),
        ("ready_s", r"(?:ready in |ready_s=)([0-9]+(?:\.[0-9]+)?)\s*s?"),
    ):
        hits = re.findall(pat, text)
        if hits:
            parsed[name] = float(hits[-1])

    prompt_s = round(parsed["prompt_ms"] / 1000.0, 4) if "prompt_ms" in parsed else None
    encode_s = round(parsed["encode_ms"] / 1000.0, 4) if "encode_ms" in parsed else prompt_s
    dit_s = (
        round(parsed["sample_ms"] / 1000.0, 4)
        if "sample_ms" in parsed
        else parsed.get("perf_dit_s")
    )
    decode_s = round(parsed["decode_ms"] / 1000.0, 4) if "decode_ms" in parsed else 0.0
    total_s = (
        round(parsed["total_ms"] / 1000.0, 4)
        if "total_ms" in parsed
        else parsed.get("perf_total_s")
    )
    if total_s is None and dit_s is not None and encode_s is not None:
        total_s = round(encode_s + dit_s + decode_s, 4)

    residency = "unknown"
    if re.search(r"text_weights[^\n]*host=pinned|host=pinned", text):
        residency = "pinned"
    elif re.search(r"impact=mmap_stream|host=mmap", text):
        residency = "mmap_stream"
    elif re.search(r"impact=pageable_bounce|host=pageable", text):
        residency = "pageable"

    return {
        "prompt_s": prompt_s,
        "encode_s": encode_s,
        "dit_s": dit_s,
        "decode_s": decode_s,
        "total_s": total_s,
        "ready_s": parsed.get("ready_s"),
        "residency": residency,
        "raw": parsed,
    }


def run_tela_render(
    tela_bin: Path,
    models_dir: Path,
    args: list[str],
    out_path: Path,
    env: dict[str, str] | None = None,
    poll_ms: int = 100,
    timeout_s: int = 900,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(tela_bin), "render", "--models", str(models_dir), *args, "-o", str(out_path)]
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    with GpuPoller(poll_ms) as poller:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=run_env, capture_output=True, text=True, timeout=timeout_s)
        wall_s = round(time.perf_counter() - t0, 4)
    gpu = poller.summary()
    if proc.returncode != 0:
        raise RuntimeError(
            f"tela render failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
        )
    perf = parse_tela_log(proc.stderr + "\n" + proc.stdout)
    return {
        "wall_s": wall_s,
        "total_s": perf["total_s"] if perf["total_s"] is not None else wall_s,
        "dit_s": perf["dit_s"] if perf["dit_s"] is not None else 0.0,
        "encode_s": perf["encode_s"] if perf["encode_s"] is not None else 0.0,
        "prompt_s": perf["prompt_s"] if perf["prompt_s"] is not None else 0.0,
        "decode_s": perf["decode_s"],
        "ready_s": perf["ready_s"],
        "residency": perf["residency"],
        "peak_vram_gib": gpu["peak_vram_gib"],
        "gpu": gpu,
    }


class TelaServer:
    def __init__(
        self,
        tela_bin: Path,
        models_dir: Path,
        extra_args: list[str],
        log_path: Path,
        port: int = 8797,
        env: dict[str, str] | None = None,
        boot_timeout_s: float = 240.0,
    ) -> None:
        self.tela_bin = tela_bin
        self.models_dir = models_dir
        self.extra_args = extra_args
        self.log_path = log_path
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.env = env
        self.boot_timeout_s = boot_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self.boot_s = 0.0

    def __enter__(self) -> TelaServer:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        cmd = [
            str(self.tela_bin),
            "serve",
            "--models",
            str(self.models_dir),
            "--port",
            str(self.port),
            "--preview",
            "auto",
            *self.extra_args,
        ]
        run_env = os.environ.copy()
        if self.env:
            run_env.update(self.env)
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=self.log_handle, stderr=subprocess.STDOUT, env=run_env, text=True)
        while time.perf_counter() - t0 < self.boot_timeout_s:
            if self.proc.poll() is not None:
                self.log_handle.close()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"tela serve exited early ({self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("ready"):
                        self.boot_s = round(time.perf_counter() - t0, 3)
                        return self
            except Exception:
                time.sleep(0.05)
        self.__exit__(None, None, None)
        raise TimeoutError(f"tela serve timed out after {self.boot_timeout_s:.0f}s")

    def __exit__(self, *_: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_handle is not None:
            self.log_handle.close()

    def read_log(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def render(self, payload: dict[str, Any], poll_ms: int = 250, timeout_s: int = 900) -> dict[str, Any]:
        log_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/render",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with GpuPoller(poll_ms) as poller:
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"POST /render HTTP {exc.code}: {err_txt}") from exc
            wall_s = round(time.perf_counter() - t0, 4)
        gpu = poller.summary()
        if not res.get("ok"):
            raise RuntimeError(f"tela /render failed: {res}")
        delta_log = ""
        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(log_offset)
                delta_log = handle.read()
        parsed = parse_tela_log(delta_log)
        encode_s = round(res["encode_ms"] / 1000.0, 4)
        prompt_s = parsed["prompt_s"] if parsed["prompt_s"] is not None else encode_s
        return {
            "wall_s": wall_s,
            "total_s": round(res["wall_ms"] / 1000.0, 4),
            "dit_s": round(res["dit_ms"] / 1000.0, 4),
            "encode_s": encode_s,
            "prompt_s": prompt_s,
            "pack_s": round(res.get("pack_ms", 0.0) / 1000.0, 4),
            "decode_s": round(res["decode_ms"] / 1000.0, 4),
            "io_s": round(res.get("io_ms", 0.0) / 1000.0, 4),
            "out": res["out"],
            "width": res["width"],
            "height": res["height"],
            "frames": res["frames"],
            "peak_vram_gib": gpu["peak_vram_gib"],
            "gpu": gpu,
        }


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_std(key: str) -> tuple[float, float]:
        vals = [float(t[key]) for t in trials if key in t and t[key] is not None]
        if not vals:
            return 0.0, 0.0
        mean_val = round(statistics.mean(vals), 4)
        std_val = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        return mean_val, std_val

    wall_m, wall_s = mean_std("wall_s")
    total_m, total_s = mean_std("total_s")
    dit_m, dit_s = mean_std("dit_s")
    enc_m, enc_s = mean_std("encode_s")
    prompt_m, prompt_s = mean_std("prompt_s")
    dec_m, _ = mean_std("decode_s")
    peaks = [float(t.get("peak_vram_gib", t.get("gpu", {}).get("peak_vram_gib", 0.0))) for t in trials]
    return {
        "n": len(trials),
        "wall_mean_s": wall_m,
        "wall_std_s": wall_s,
        "total_mean_s": total_m,
        "total_std_s": total_s,
        "dit_mean_s": dit_m,
        "dit_std_s": dit_s,
        "encode_mean_s": enc_m,
        "encode_std_s": enc_s,
        "prompt_mean_s": prompt_m,
        "prompt_std_s": prompt_s,
        "decode_mean_s": dec_m,
        "peak_vram_gib": round(max(peaks), 2) if peaks else 0.0,
    }


def apply_theme() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.85,
        "axes.facecolor": BG_AXES,
        "figure.facecolor": BG_PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK_SUB,
        "ytick.color": INK_SUB,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "savefig.dpi": DPI,
        "savefig.facecolor": BG_PAPER,
    })
    return plt


def style_axes(
    ax: Any,
    grid_axis: str = "x",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_loc: str = "left",
    title_size: float = 9.8,
) -> None:
    ax.set_facecolor(BG_AXES)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="-", color=GRID, linewidth=0.65, zorder=0)
    if title is not None:
        ax.set_title(title, fontsize=title_size, fontweight="bold", color=INK, pad=10, loc=title_loc)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=9.0, fontweight="bold", color=INK)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=9.0, fontweight="bold", color=INK)


def add_plate_border(fig: Any) -> None:
    import matplotlib.patches as mpatches

    rect = mpatches.FancyBboxPatch(
        (0.005, 0.005),
        0.99,
        0.99,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        linewidth=1.0,
        edgecolor=PLATE_EDGE,
        facecolor="none",
        transform=fig.transFigure,
    )
    fig.patches.append(rect)


def add_header_footer(
    fig: Any,
    title: str,
    subtitle: str,
    footer_left: str,
    footer_right: str,
    x_left: float = 0.032,
    x_right: float = 0.978,
    y_title: float = 0.935,
    y_sub: float = 0.888,
    y_foot: float = 0.025,
) -> None:
    fig.text(x_left, y_title, title, fontsize=13.2, fontweight="bold", color=INK)
    fig.text(x_left, y_sub, subtitle, fontsize=8.6, color=INK_SUB)
    fig.text(x_left, y_foot, footer_left, fontsize=7.1, color=INK_MUTED)
    fig.text(x_right, y_foot, footer_right, fontsize=7.4, color=INK_MUTED, ha="right")


def save_figure(fig: Any, out_png: Path, dpi: int = DPI) -> None:
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor=BG_PAPER)
    plt.close(fig)
