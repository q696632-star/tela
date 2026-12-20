#!/usr/bin/env python3
"""Static performance & correctness linter for tela (native/src/ + native/apps/).

Fails (exit 1) on any unannotated violation with zero file-level exemptions.
Justify genuine cold-path exceptions inline with `// perf-lint-ok: <reason>`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOTS = (ROOT / "native" / "src", ROOT / "native" / "apps", ROOT / "native" / "include")
HOT_DIRS = (
    "native/src/models/",
    "native/src/kernels/",
    "native/src/lora/",
    "native/src/plan/",
    "native/src/nn/",
)
PIN_DIRS = (
    "native/src/models/",
    "native/src/plan/",
    "native/src/lora/",
    "native/src/nn/",
    "native/src/core/pinned_uploader.",
)
DIT_FILE_RE = re.compile(r"^native/src/models/[^/]+/dit")
DIT_PREFIXES = ("native/src/models/common/", "native/src/nn/")
LAYER_BOUNDARY_DIRS = ("native/src/kernels/", "native/src/nn/")
MODEL_NON_EXEC_FILE_RE = re.compile(
    r"^(?:.*_)?(?:weights|options|config|prompt_format|tokens|window|lora_policy)\.cpp$"
)
MODEL_DIT_EXEC_RE = re.compile(r"^native/src/models/(?!common/)[^/]+/dit(?!.*_weights\.cpp$)[^/]*\.cpp$")
SETUP_FN_PREFIX_RE = re.compile(
    r"^(?:load|init|create|build|plan|alloc|allocate|setup|prepare|ensure|resize|upload|reserve|warm|make|configure|open|rebudget|restore|place_weights|place_into)(?:_|$)"
)
STAGE_ORCHESTRATOR_FN_RE = re.compile(
    r"^(?:render|upscale|run_pass|encode_taps|encode_text|decode|run_stage\d+)$"
)
LOOP_DRIVER_FN_RE = re.compile(r"(?:^|_)loop$")
EAGER_OR_HELPER_GRAPH_FN_RE = re.compile(
    r"(?:^|::)(?:~|.*_eager\b|run_eager\b|clear_graphs\b|set_cuda_graph\b|capture_or_replay\b|check_graph_gate\b)"
)
MEMCPY_ASYNC_RE = re.compile(r"\bcudaMemcpyAsync\s*\(")
ARENA_DECL_RE = re.compile(r"\bArena\s*(?:[*&]\s*)?([A-Za-z_]\w*)\b")
ARENA_RESIZE_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\.|->)\s*(try_resize|resize)\s*\(")
DEVICE_BUF_ALLOC_RE = re.compile(r"\b(?:cuda::|gpu::|tela::)?DeviceBuf(?:fer)?\s*(?:[A-Za-z_]\w*\s*)?([({])")
STACK_CONTAINER_DECL_RE = re.compile(
    r"(?:\bstd::(?:array|vector)\s*<[^;{}]+>\s+(?:const\s+)?([A-Za-z_]\w*)\b"
    r"|\b(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=([^;{}]*))"
)
STACK_SCALAR_OR_REF_DECL_RE = re.compile(
    r"(?:^|[;{}])\s*(?:const\s+)?(?:std::)?(?:int\d*_t|uint\d*_t|size_t|int|float|double|bool|char|long|short|auto|[A-Za-z_][\w:]*)"
    r"(?:\s*([&*])\s*|\s+)(?:const\s+)?([A-Za-z_]\w*)\s*(?:=([^;{}]*)|[({;])"
)
PINNED_REF_HINT_RE = re.compile(
    r"\b(?:pinned\w*|pin_\w*|in_pin\w*|out_pin\w*|host_pin\w*|stage_\w*|host_buf\w*|uploader\w*|mapped\w*)\b",
    re.IGNORECASE,
)
SILENT_GRAPH_RE = re.compile(
    r"(?:\b(?:graphs_enabled_|cuda_graph_enabled|allow_graph|use_graph|can_graph|want_graph|graph_ok)\s*=\s*"
    r"(?:false\b|[^;\n]*\?[^:;\n]*:\s*false\b)"
    r"|\b(?:cuda_graph|graph_mode)\s*=\s*(?:plan::)?CudaGraph::off\b"
    r"|\bif\s*\(\s*!\s*(?:allow_graph|can_graph|want_graph|use_graph|use_cuda_graph|graphs_enabled_|cuda_graph_enabled)\s*\))"
)
GRAPH_TELEMETRY_TOKENS = ("record_graph_off", "perf::state().note")
LOOP_KW_RE = re.compile(r"\b(?:for|while)\s*\(")

PERF_SHADOW_FIELDS = (
    "cuda_graph",
    "pdl",
    "qkv_chunk",
    "quant_norm",
    "attn_gate",
    "swiglu_quant",
    "mlp_gate",
    "ref_cache",
    "vram_plan",
    "overlap_encode",
    "text_evictions",
    "heap_parks",
    "streamed_blocks",
    "gpu_limit",
    "peak_vram",
)
NOTE_SHADOW_RE = re.compile(
    r'\bnote\s*\(\s*"(' + "|".join(re.escape(f) for f in PERF_SHADOW_FIELDS) + r')"'
)
RAW_PERF_LOG_RE = re.compile(r'\b(?:log|notice)\s*\(\s*"\[tela:perf(?::warn)?\]')

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree|cudaMallocAsync|cudaFreeAsync|cudaMallocManaged"
    r"|cudaMemcpy|cudaMemset|cudaMemcpy2D|cudaMemset2D)\s*\("
)
UNCHECKED_CUDA_CALL_RE = re.compile(
    r"\b(cudaEventRecord|cudaStreamWaitEvent|cudaGraphLaunch|cudaGraphInstantiate\w*"
    r"|cudaLaunchHostFunc|cublasLtMatmul)\s*\("
)
NULL_STREAM_ARG_RE = re.compile(
    r"^(?:nullptr|NULL|0(?:u|ul|ull|l|ll)?|cudaStreamDefault"
    r"|(?:static_cast|reinterpret_cast)\s*<\s*cudaStream_t\s*>\s*\(\s*(?:nullptr|NULL|0)\s*\))$",
    re.IGNORECASE,
)
HOT_EVENT_SYNC_RE = re.compile(r"\bcudaEventSynchronize\s*\(")
HOT_DOT_SYNC_RE = re.compile(r"(?<!\.)\.\s*sync(?:_nothrow)?\s*\(")
PDL_WAIT_RE = re.compile(r"\bpdl_wait(?:_fenced)?\s*\(|griddepcontrol\.wait\b")
PDL_LAUNCH_RE = re.compile(r"\bpdl_launch\s*\(")
CUDA_QUAL_RE = re.compile(r"\b(__global__|__device__)\b")
COMMENT_OR_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|(?<![0-9A-Fa-f])\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/')
CALL_IDENT_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>\s*)?\(")
CUDA_SIG_SKIP = frozenset(
    {
        "__launch_bounds__",
        "alignas",
        "decltype",
        "noexcept",
        "requires",
        "__attribute__",
        "if",
        "for",
        "while",
        "switch",
        "sizeof",
        "static_assert",
        "operator",
        "return",
    }
)
RAW_HOST_PIN_RE = re.compile(r"\b(cudaHostAlloc|cudaMallocHost)\s*\(")
STATIC_DEV_MAILBOX_RE = re.compile(
    r"\bstatic\s+(?:"
    r"(?:void|char|int|unsigned|float|double|std::(?:byte|u?int\d+_t)|__nv_bfloat16|__half)\s*\*\s*(?:d_|dev_)\w*"
    r"|__device__\s+(?!__forceinline__|__noinline__)(?:volatile\s+)?[\w:]+\s+\w+\s*(?:=|;|\[)"
    r")"
)
STICKY_CUDA_ERR_RE = re.compile(r"(?:!=\s*cudaSuccess\b|\bcudaSuccess\s*!=)")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\bstd::getenv\s*\(")
UNBOUNDED_PIN_RE = re.compile(r"(?:\bPinned(?:\s+\w+)?\s*\(|\bmake_unique\s*<\s*Pinned\s*>\s*\(|\bcudaHostRegister\s*\()")
FUSION_GATE_RE = re.compile(
    r"(?:\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(|\b\w+_branch\.empty\s*\(|\b(?:fc1|fc2|target|w)\.branch\.empty\s*\(|\bcan_swiglu\s*\(|\bcan_fuse_\w+\s*=|\bcan_chunk_qkv\s*=\s*false)"
)
BRANCH_GATE_RE = re.compile(
    r"(?:\b(?:block|blk)\.branch\[\d+\]\.empty\s*\(|\b\w+_branch\.empty\s*\(|\b(?:fc1|fc2|target|w)\.branch\.empty\s*\()"
)
MAGIC_FRAME_RE = re.compile(r"\bguide_frames\s*>\s*([1-9]\d+)\b")
CODEC_EVICT_RE = re.compile(r"\b(?:impl_->(?:text|audio|video_enc)\.reset\s*\(\)|impl_->evict_video_enc\s*\(\))")
OPT_VEC_DATA_RE = re.compile(
    r"\b(?:slice_(?:video|audio)_window|std::memcpy|memcpy|cudaMemcpy(?:Async)?)\s*\([^;\n]*"
    r"\b(?:base|request)\.(noise_video|noise_audio|clean_video|clean_audio|mask_video|mask_audio"
    r"|step_noise_video(?:\[[^\]]+\])?|step_noise_audio(?:\[[^\]]+\])?)\.data\s*\(\)"
)
PIN_CALL_START_RE = re.compile(r"(?:\btry_pin|\bmake_unique\s*<\s*Pinned\s*>)\s*\(")
BAD_TRIM_GATE_RE = re.compile(r"direct_align_bytes\s*\(\s*\)\s*==\s*0[^\n]*trim_working_set")
ADVISE_DONTNEED_RE = re.compile(r"(?:\.|->)advise_dontneed\s*\(")
WIN32_NARROW_IO_RE = re.compile(r"(?:(?:\bstd::|(?<!\w)::)\s*fopen\s*\(|\b(?:std::filesystem|fs)::rename\s*\()")
LAYER_INCLUDE_LEAK_RE = re.compile(r'#\s*include\s*["<](?:models/|engine/|tela/engine\.h|h3/engine\.h)')
MODEL_PRED_LEAK_RE = re.compile(
    r"\bis_(?:h3|qwen\w*|pih3|dit|vae|minimax|wan\w*|flux\w*|magi\w*|hunyuan\w*|ltx\w*)\s*\(",
    re.IGNORECASE,
)
MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"minimax|qwen\w*|pih3|pi_h3|ostris|bigvgan|vit3d|fl2va|ref2va|singularity|pika|taomate|"
    r"wan\d\w*|flux\w*|magi\w*|h3-act-scales|transformer_blocks|diffusion_model|refiner_blocks|"
    r"video_patch_proj|audio_patch_proj|adaln_t_table"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


class CudaFunc(NamedTuple):
    kind: str
    name: str
    start_line: int
    end_line: int
    direct_wait: bool
    callees: frozenset[str]


class HostFunc(NamedTuple):
    qual_name: str
    short_name: str
    params: str
    body_start: int
    body_end: int
    start_line: int
    end_line: int
    is_ctor: bool = False


def _strip_ctor_init_list(cand: str) -> str:
    """Strip `: member(...)` constructor initializer list after the parameter list."""
    i = 0
    n = len(cand)
    seen_paren = False
    while i < n:
        ch = cand[i]
        if ch == "(":
            i = _skip_balanced(cand, i, "(", ")")
            seen_paren = True
            continue
        if seen_paren and ch == ":":
            prev_c = cand[i - 1] if i > 0 else ""
            next_c = cand[i + 1] if i + 1 < n else ""
            if prev_c != ":" and next_c != ":":
                return cand[:i].rstrip()
        i += 1
    return cand


def _split_call_args(
    s: str, open_paren_pos: int, *, allow_angle_first_arg: bool = False
) -> tuple[list[str], int, bool]:
    """Return (args, close_paren_pos, closed) for a call starting at '('."""
    n = len(s)
    i = open_paren_pos + 1
    paren = 1
    brace = bracket = angle = 0
    start = i
    args: list[str] = []
    while i < n and paren > 0:
        ch = s[i]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren == 0:
                args.append(s[start:i].strip())
                return args, i, True
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif allow_angle_first_arg and paren == 1 and brace == 0 and bracket == 0 and not args:
            if ch == "<":
                angle += 1
            elif ch == ">" and angle > 0:
                angle -= 1
            elif ch == "," and angle == 0:
                args.append(s[start:i].strip())
                start = i + 1
        elif ch == "," and paren == 1 and brace == 0 and bracket == 0:
            args.append(s[start:i].strip())
            start = i + 1
        i += 1
    return args, i, False


def index_host_functions(masked: str) -> list[HostFunc]:
    """Parse top-level / namespace-level C++ function bodies for hot-path audits."""
    funcs: list[HostFunc] = []
    n = len(masked)
    i = 0
    depth = 0
    while i < n:
        ch = masked[i]
        if ch == "{":
            if depth <= 3:
                header_lo = max(0, i - 640)
                prefix = masked[header_lo:i]
                cut = max(prefix.rfind(";"), prefix.rfind("}"), prefix.rfind("{"))
                cand = prefix[cut + 1 :].strip()
                if (
                    cand
                    and not cand.startswith(
                        (
                            "namespace",
                            "struct",
                            "class",
                            "enum",
                            "union",
                            "if",
                            "else",
                            "for",
                            "while",
                            "switch",
                            "try",
                            "catch",
                            "extern",
                            "return",
                        )
                    )
                    and "=" not in cand.split("(", 1)[0]
                    and "[" not in cand.split("(", 1)[0]
                    and ")" in cand
                    and "(" in cand
                ):
                    sig = _strip_ctor_init_list(cand)
                    close_p = sig.rfind(")")
                    pdepth = 1
                    k = close_p - 1
                    while k >= 0 and pdepth > 0:
                        if sig[k] == ")":
                            pdepth += 1
                        elif sig[k] == "(":
                            pdepth -= 1
                        k -= 1
                    if pdepth == 0:
                        open_p = k + 1
                        before_p = sig[:open_p].rstrip()
                        nm = re.search(r"([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)*)\s*$", before_p)
                        if nm:
                            qual = nm.group(1)
                            short = qual.rsplit("::", 1)[-1]
                            if short not in ("if", "for", "while", "switch", "catch", "operator", "alignas", "decltype"):
                                prefix_tokens = [
                                    t
                                    for t in before_p[: nm.start()].split()
                                    if t not in ("explicit", "inline", "constexpr", "consteval")
                                ]
                                is_ctor = (not prefix_tokens) and (not short.startswith("~"))
                                body_end = _skip_balanced(masked, i, "{", "}")
                                start_ln = masked.count("\n", 0, i) + 1
                                end_ln = masked.count("\n", 0, body_end) + 1
                                funcs.append(
                                    HostFunc(
                                        qual, short, sig[open_p + 1 : close_p], i, body_end, start_ln, end_ln, is_ctor
                                    )
                                )
                                i = body_end
                                continue
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
        i += 1
    return funcs


def _is_setup_function(fn: HostFunc | None) -> bool:
    if fn is None:
        return False
    if fn.is_ctor:
        return True
    short = fn.short_name
    if short.startswith("~"):
        return True
    if "::" in fn.qual_name:
        cls = fn.qual_name.rsplit("::", 2)[-2]
        if cls == short:
            return True
    return bool(SETUP_FN_PREFIX_RE.match(short))


def _enclosing_host_func(funcs: list[HostFunc], pos: int) -> HostFunc | None:
    for fn in funcs:
        if fn.body_start <= pos < fn.body_end:
            return fn
    return None


def _index_fn_locals(fn: HostFunc, masked: str) -> tuple[dict[str, int], dict[str, tuple[int, bool]]]:
    """Pre-index local container and scalar/ref declarations in fn once."""
    body = masked[fn.body_start : fn.body_end]
    containers: dict[str, int] = {}
    for cm in STACK_CONTAINER_DECL_RE.finditer(body):
        pos = fn.body_start + cm.start()
        if cm.group(1):
            containers.setdefault(cm.group(1), pos)
        elif cm.group(2):
            rhs = (cm.group(3) or "").strip()
            if not PINNED_REF_HINT_RE.search(rhs) and "try_pin" not in rhs:
                containers.setdefault(cm.group(2), pos)

    # Map var -> (first_decl_pos, is_pinned_ref)
    locals_map: dict[str, tuple[int, bool]] = {}
    for dm in STACK_SCALAR_OR_REF_DECL_RE.finditer(body):
        var = dm.group(2)
        ptr_or_ref = (dm.group(1) or "").strip()
        init_expr = (dm.group(3) or "").strip()
        is_pinned = ptr_or_ref == "*" or (ptr_or_ref == "&" and bool(PINNED_REF_HINT_RE.search(init_expr)))
        pos = fn.body_start + dm.start()
        prev = locals_map.get(var)
        locals_map[var] = (min(prev[0], pos), prev[1] or is_pinned) if prev else (pos, is_pinned)
    return containers, locals_map


def _is_in_loop_or_lambda(masked: str, fn: HostFunc, pos: int) -> bool:
    """Return True if pos lies inside a for/while loop or lambda body within fn."""
    for _, l_start, l_end, _ in _parse_lambdas(masked[fn.body_start : fn.body_end]):
        if fn.body_start + l_start <= pos < fn.body_start + l_end:
            return True
    body = masked[fn.body_start : fn.body_end]
    rel_pos = pos - fn.body_start
    for lm in LOOP_KW_RE.finditer(body):
        if lm.start() >= rel_pos:
            break
        cond_end = _skip_balanced(body, lm.end() - 1, "(", ")")
        j = cond_end
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            if j <= rel_pos < _skip_balanced(body, j, "{", "}"):
                return True
        else:
            semi = body.find(";", j)
            if semi != -1 and j <= rel_pos <= semi:
                return True
    return False


def find_model_fastpath_hazards(
    rel: str,
    masked: str,
    raw_lines: list[str],
    family_arena_names: frozenset[str] = frozenset(),
) -> list[Finding]:
    """Check model fast-path contracts: hot-stack-h2d, hot-arena-resize, silent-graph-disable."""
    if not rel.startswith("native/src/models/") or rel.startswith("native/src/models/common/") or not rel.endswith(".cpp"):
        return []
    fname = Path(rel).name
    if MODEL_NON_EXEC_FILE_RE.match(fname):
        return []

    is_dit_exec = bool(MODEL_DIT_EXEC_RE.match(rel))
    findings: list[Finding] = []
    host_funcs = index_host_functions(masked)
    fn_locals_cache: dict[int, tuple[dict[str, int], dict[str, tuple[int, bool]]]] = {}

    def get_fn_locals(fn: HostFunc) -> tuple[dict[str, int], dict[str, tuple[int, bool]]]:
        cached = fn_locals_cache.get(fn.body_start)
        if cached is None:
            cached = _index_fn_locals(fn, masked)
            fn_locals_cache[fn.body_start] = cached
        return cached

    # 1. hot-stack-h2d: cudaMemcpyAsync H2D from stack scalar, const T& param, std::array, or std::vector
    for m in MEMCPY_ASYNC_RE.finditer(masked):
        args, _, closed = _split_call_args(masked, m.end() - 1)
        if not closed or len(args) < 4 or "cudaMemcpyHostToDevice" not in args[3]:
            continue
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1):
            continue
        fn = _enclosing_host_func(host_funcs, m.start())
        if _is_setup_function(fn):
            continue
        fn_lo = (fn.start_line - 1) if fn else 0
        fn_hi = fn.end_line if fn else len(raw_lines)
        if any("pageable_h2d" in raw_lines[j] for j in range(max(fn_lo, ln - 11), min(fn_hi, ln + 2))):
            continue
        if (
            fn is not None
            and STAGE_ORCHESTRATOR_FN_RE.match(fn.short_name)
            and any("StreamSyncGuard" in raw_lines[j] for j in range(max(fn_lo, ln - 10), ln))
        ):
            continue

        src = args[1].strip()
        containers, locals_map = get_fn_locals(fn) if fn else ({}, {})
        dm = re.match(r"^([A-Za-z_]\w*)\s*\.\s*data\s*\(\s*\)", src)
        if dm:
            var = dm.group(1)
            if not PINNED_REF_HINT_RE.search(var) and var in containers and containers[var] < m.start():
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "hot-stack-h2d",
                        f"cudaMemcpyAsync H2D reads stack container '{var}.data()' in {fn.short_name if fn else fname}(); "
                        "stage through persistent Pinned/PinnedUploader buffer",
                    )
                )
                continue

        am = re.match(r"^&\s*([A-Za-z_]\w*)((?:\.[A-Za-z_]\w*|\[[^\]]*\])*)$", src)
        if am:
            var = am.group(1)
            if PINNED_REF_HINT_RE.search(src) or var in ("state_", "scratch_", "weights_", "s_"):
                continue
            loc = locals_map.get(var)
            is_bad = bool(loc and loc[0] < m.start() and not loc[1])
            if not loc and fn is not None:
                pm = re.search(rf"(?:^|,)\s*([^,]*?)\b{re.escape(var)}\b\s*(?:=|,|$)", fn.params)
                if pm and "*" not in pm.group(1):
                    ptype = pm.group(1)
                    if "&" not in ptype or ("const" in ptype and not PINNED_REF_HINT_RE.search(ptype)):
                        is_bad = True
            if is_bad:
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "hot-stack-h2d",
                        f"cudaMemcpyAsync H2D takes address of stack/pageable '{src}' in {fn.short_name if fn else fname}(); "
                        "stage through persistent Pinned/PinnedUploader buffer",
                    )
                )

    # 2. hot-arena-resize: Arena::resize()/try_resize() or DeviceBuf sized GPU alloc in hot functions
    file_arenas = set(family_arena_names)
    file_arenas.update(m.group(1) for m in ARENA_DECL_RE.finditer(masked))

    def is_hot_alloc_site(pos: int, ln: int) -> HostFunc | None:
        if is_allowed(raw_lines, ln - 1):
            return None
        fn = _enclosing_host_func(host_funcs, pos)
        if fn is None or _is_setup_function(fn) or STAGE_ORCHESTRATOR_FN_RE.match(fn.short_name):
            return None
        if LOOP_DRIVER_FN_RE.search(fn.short_name) and not _is_in_loop_or_lambda(masked, fn, pos):
            return None
        return fn

    for m in ARENA_RESIZE_CALL_RE.finditer(masked):
        recv, method = m.group(1), m.group(2)
        if method != "try_resize" and recv not in file_arenas and "arena" not in recv.lower():
            continue
        ln = masked.count("\n", 0, m.start()) + 1
        fn = is_hot_alloc_site(m.start(), ln)
        if fn is not None:
            findings.append(
                Finding(
                    rel,
                    ln,
                    "hot-arena-resize",
                    f"Arena::{method}() on '{recv}' inside hot {fn.short_name}() "
                    "triggers synchronous cudaMalloc/cudaFree; pre-size in prepare()/plan() or nn::Ctx",
                )
            )

    for m in DEVICE_BUF_ALLOC_RE.finditer(masked):
        open_pos = m.end() - 1
        close_pos = _skip_balanced(masked, open_pos, m.group(1), ")" if m.group(1) == "(" else "}")
        if not masked[open_pos + 1 : max(open_pos + 1, close_pos - 1)].strip():
            continue
        if masked[max(0, m.start() - 32) : m.start()].rstrip().endswith(
            ("std::vector<", "optional<", "unique_ptr<", "shared_ptr<")
        ):
            continue
        ln = masked.count("\n", 0, m.start()) + 1
        fn = is_hot_alloc_site(m.start(), ln)
        if fn is not None:
            findings.append(
                Finding(
                    rel,
                    ln,
                    "hot-arena-resize",
                    f"DeviceBuf allocation inside hot {fn.short_name}() triggers synchronous cudaMalloc/cudaFree; "
                    "allocate from nn::Ctx or pre-sized Arena",
                )
            )

    # 3. silent-graph-disable inside dit*.cpp
    if is_dit_exec:
        mk_lines = masked.split("\n")
        off = 0
        for idx, code in enumerate(mk_lines):
            line_off = off
            off += len(code) + 1
            if not code.strip() or not SILENT_GRAPH_RE.search(code) or is_allowed(raw_lines, idx):
                continue
            fn = _enclosing_host_func(host_funcs, line_off)
            if fn is not None and (_is_setup_function(fn) or EAGER_OR_HELPER_GRAPH_FN_RE.search(fn.qual_name)):
                continue
            lo = max((fn.start_line - 1) if fn else 0, idx - 10)
            hi = min(fn.end_line if fn else len(raw_lines), idx + 12)
            if not any(any(tok in raw_lines[j] for tok in GRAPH_TELEMETRY_TOKENS) for j in range(lo, hi)):
                findings.append(
                    Finding(
                        rel,
                        idx + 1,
                        "silent-graph-disable",
                        "silent CUDA graph disable/bypass in DiT without nearby perf::state().record_graph_off(...) telemetry",
                    )
                )

    return findings


def strip_comments_and_mask(text: str) -> tuple[str, str]:
    """Return (comment_free, masked_strings) preserving 1:1 line numbers and offsets."""
    cf_parts: list[str] = []
    mk_parts: list[str] = []
    pos = 0
    for m in COMMENT_OR_STR_RE.finditer(text):
        if m.start() > pos:
            chunk = text[pos : m.start()]
            cf_parts.append(chunk)
            mk_parts.append(chunk)
        tok = m.group(0)
        if tok.startswith("//"):
            pass
        elif tok.startswith("/*"):
            nls = "\n" * tok.count("\n")
            cf_parts.append(nls)
            mk_parts.append(nls)
        else:
            cf_parts.append(tok)
            mk_parts.append("".join("\n" if ch == "\n" else " " for ch in tok))
        pos = m.end()
    if pos < len(text):
        tail = text[pos:]
        cf_parts.append(tail)
        mk_parts.append(tail)
    return "".join(cf_parts), "".join(mk_parts)


def _skip_balanced(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i += 1
    n = len(s)
    while i < n and depth > 0:
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        i += 1
    return i


def index_cuda_functions(comment_free: str, masked: str) -> list[CudaFunc]:
    """Parse __global__ and __device__ function bodies for PDL wait & device-scope checks."""
    funcs: list[CudaFunc] = []
    n = len(masked)
    cursor = 0
    for m in CUDA_QUAL_RE.finditer(masked):
        if m.start() < cursor:
            continue
        kind = m.group(1)
        i = m.end()
        func_name: str | None = None
        last_ident: str | None = None
        body_start = -1
        while i < n:
            ch = masked[i]
            if ch in ";=":
                break
            if ch == "{":
                if func_name:
                    body_start = i
                break
            if ch == "(":
                if last_ident in ("__launch_bounds__", "alignas", "decltype", "noexcept", "requires", "__attribute__"):
                    i = _skip_balanced(masked, i, "(", ")")
                    last_ident = None
                    continue
                if last_ident and last_ident not in CUDA_SIG_SKIP:
                    func_name = last_ident
                i = _skip_balanced(masked, i, "(", ")")
                last_ident = None
                continue
            if ch == "<":
                i = _skip_balanced(masked, i, "<", ">")
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (masked[j].isalnum() or masked[j] == "_"):
                    j += 1
                ident = masked[i:j]
                if ident in ("__global__", "__device__") and ident == "__global__":
                    kind = "__global__"
                elif ident not in ("__host__", "__forceinline__", "__noinline__", "const", "constexpr", "inline", "static", "volatile"):
                    last_ident = ident
                i = j
                continue
            i += 1
        if body_start < 0 or not func_name:
            continue
        body_end = _skip_balanced(masked, body_start, "{", "}")
        start_line = masked.count("\n", 0, body_start) + 1
        end_line = masked.count("\n", 0, body_end) + 1
        body_cf = comment_free[body_start:body_end]
        body_mk = masked[body_start:body_end]
        direct_wait = bool(PDL_WAIT_RE.search(body_cf))
        callees = frozenset(cm.group(1) for cm in CALL_IDENT_RE.finditer(body_mk) if cm.group(1) not in CUDA_SIG_SKIP)
        funcs.append(CudaFunc(kind, func_name, start_line, end_line, direct_wait, callees))
        cursor = body_end
    return funcs


def parse_pdl_launch_calls(masked: str) -> list[tuple[int, int, list[str]]]:
    """Return (start_line, end_line, args) for each pdl_launch(...) call."""
    calls: list[tuple[int, int, list[str]]] = []
    for m in PDL_LAUNCH_RE.finditer(masked):
        if masked[max(0, m.start() - 32) : m.start()].rstrip().endswith(("cudaError_t", "void", "auto")):
            continue
        args, close_pos, closed = _split_call_args(masked, m.end() - 1, allow_angle_first_arg=True)
        if closed and len(args) >= 6:
            calls.append((masked.count("\n", 0, m.start()) + 1, masked.count("\n", 0, close_pos) + 1, args))
    return calls


def extract_kernel_name(arg0: str) -> str:
    s = arg0.lstrip("& \t\r\n")
    s = s.split("<", 1)[0].strip()
    return s.rsplit("::", 1)[-1].strip()


LAMBDA_CONSTEXPR_RE = re.compile(
    r"\bconstexpr\s+(?:[A-Za-z_][\w:<>]*\s+)+(?:const\s+)?([A-Za-z_]\w*)\s*="
)
LAMBDA_PRECEDE_OK = frozenset("(,={;:?&|!+-*/^~<>")
LAMBDA_PRECEDE_KW = frozenset({"return", "co_return", "else", "do", "case", "throw"})


def _prev_token_allows_lambda(s: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and s[i].isspace():
        i -= 1
    if i < 0:
        return True
    ch = s[i]
    if ch in LAMBDA_PRECEDE_OK:
        return True
    if ch.isalnum() or ch == "_":
        j = i
        while j >= 0 and (s[j].isalnum() or s[j] == "_"):
            j -= 1
        return s[j + 1 : i + 1] in LAMBDA_PRECEDE_KW
    return False


def _parse_lambdas(masked: str) -> list[tuple[int, int, int, bool]]:
    """Return (cap_start, body_start, body_end, is_generic) for every lambda in masked C++/CUDA."""
    out: list[tuple[int, int, int, bool]] = []
    n = len(masked)
    i = 0
    while i < n:
        if masked[i] != "[" or not _prev_token_allows_lambda(masked, i):
            i += 1
            continue
        cap_start = i
        cap_end = _skip_balanced(masked, i, "[", "]")
        if cap_end <= cap_start + 1 or cap_end > n:
            i += 1
            continue
        # Reject C++ attributes [[...]]
        if cap_start + 1 < n and masked[cap_start + 1] == "[":
            i = cap_end
            continue
        j = cap_end
        while j < n and masked[j].isspace():
            j += 1
        is_generic = False
        if j < n and masked[j] == "<":
            is_generic = True
            j = _skip_balanced(masked, j, "<", ">")
            while j < n and masked[j].isspace():
                j += 1
        if j < n and masked[j] == "(":
            p_end = _skip_balanced(masked, j, "(", ")")
            params = masked[j + 1 : max(j + 1, p_end - 1)]
            if re.search(r"\bauto\b", params):
                is_generic = True
            j = p_end
        while j < n and masked[j] not in "{;":
            if masked[j] == "(":
                j = _skip_balanced(masked, j, "(", ")")
                continue
            if masked[j] == "-" and j + 1 < n and masked[j + 1] == ">":
                j += 2
                continue
            if masked[j] in "[]})":
                break
            j += 1
        if j < n and masked[j] == "{":
            body_end = _skip_balanced(masked, j, "{", "}")
            out.append((cap_start, j, body_end, is_generic))
        i = cap_end
    return out


def find_msvc_nested_lambda_captures(
    rel: str,
    masked: str,
    raw_lines: list[str],
    device_ranges: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    """Detect host-side nested lambdas inside generic lambdas referencing outer constexpr locals (MSVC C3495)."""
    lambdas = _parse_lambdas(masked)
    if len(lambdas) < 2:
        return []
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    findings: list[Finding] = []
    for idx_out, (o_cap, o_start, o_end, o_generic) in enumerate(lambdas):
        if not o_generic:
            continue
        o_ln = masked.count("\n", 0, o_cap) + 1
        if in_device_body(o_ln):
            continue
        children = [
            (i_cap, i_start, i_end)
            for idx_in, (i_cap, i_start, i_end, _) in enumerate(lambdas)
            if idx_in != idx_out and o_start < i_cap and i_end <= o_end
        ]
        if not children:
            continue
        # Extract constexpr locals declared in the outer lambda outside any child lambda
        outer_chars = list(masked[o_start:o_end])
        for i_cap, _, i_end in children:
            for k in range(max(0, i_cap - o_start), min(len(outer_chars), i_end - o_start)):
                if outer_chars[k] != "\n":
                    outer_chars[k] = " "
        outer_own = "".join(outer_chars)
        outer_consts = [
            m.group(1)
            for m in LAMBDA_CONSTEXPR_RE.finditer(outer_own)
            if not m.group(1).startswith("__")
        ]
        if not outer_consts:
            continue
        for i_cap, i_start, i_end in children:
            inner_body = masked[i_start:i_end]
            inner_redeclared = {m.group(1) for m in LAMBDA_CONSTEXPR_RE.finditer(inner_body)}
            cap_ln = masked.count("\n", 0, i_cap) + 1
            for cname in outer_consts:
                if cname in inner_redeclared:
                    continue
                hit = re.search(rf"\b{re.escape(cname)}\b", inner_body)
                if not hit:
                    continue
                hit_ln = masked.count("\n", 0, i_start + hit.start()) + 1
                if is_allowed(raw_lines, hit_ln - 1) or is_allowed(raw_lines, cap_ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        hit_ln,
                        "msvc-nested-lambda-capture",
                        f"nested lambda references outer generic lambda constexpr '{cname}' "
                        "(MSVC C3495 in nvcc host code); re-declare constexpr inside inner lambda "
                        "or use a function pointer",
                    )
                )
    return findings


def resolve_pdl_waits(
    funcs_by_file: dict[str, list[CudaFunc]],
) -> tuple[dict[tuple[str, str], bool], dict[str, bool]]:
    """Compute transitive pdl_wait reachability across __device__ helpers and __global__ kernels."""
    device_funcs = [fn for fns in funcs_by_file.values() for fn in fns if fn.kind == "__device__"]
    wait_helpers = {fn.name for fn in device_funcs if fn.direct_wait}
    changed = True
    while changed:
        changed = False
        for fn in device_funcs:
            if fn.name not in wait_helpers and (fn.callees & wait_helpers):
                wait_helpers.add(fn.name)
                changed = True

    by_file: dict[tuple[str, str], bool] = {}
    by_name: dict[str, bool] = {}
    for rel, fns in funcs_by_file.items():
        for fn in fns:
            if fn.kind != "__global__":
                continue
            has_wait = fn.direct_wait or bool(fn.callees & wait_helpers)
            key = (rel, fn.name)
            by_file[key] = has_wait if key not in by_file else (by_file[key] and has_wait)
            by_name[fn.name] = has_wait if fn.name not in by_name else (by_name[fn.name] and has_wait)
    return by_file, by_name


def has_zero_headroom_pin(code: str) -> bool:
    for m in PIN_CALL_START_RE.finditer(code):
        args, _, closed = _split_call_args(code, m.end() - 1)
        if not closed:
            continue
        if len(args) == 1 and args[0]:
            return True
        if len(args) >= 2 and re.fullmatch(r"0(?:u|ul|ull|l|ll)?", args[1], re.IGNORECASE):
            return True
    return False


def is_allowed(lines: list[str], idx: int) -> bool:
    if 0 <= idx < len(lines):
        if (m := ALLOW_RE.search(lines[idx])) and any(g and g.strip() for g in m.groups()):
            return True
    if idx - 1 >= 0 and lines[idx - 1].lstrip().startswith("//"):
        if (m := ALLOW_RE.search(lines[idx - 1])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def has_sticky_clear(lines: list[str], idx: int) -> bool:
    for j in range(idx, min(len(lines), idx + 9)):
        if "cudaGetLastError" in lines[j]:
            return True
    for j in range(idx, min(len(lines), idx + 3)):
        if "CUDA_CHECK(" in lines[j] or "throw " in lines[j]:
            return True
    return False


def is_telemetry_reason(lines: list[str], idx: int) -> bool:
    return any(
        0 <= j < len(lines)
        and any(t in lines[j] for t in ("perf::state()", "_reason =", "short_seq ="))
        and (j == idx or not lines[j].rstrip().endswith(";"))
        for j in (idx, idx - 1, idx - 2)
    )


def _first_call_arg(masked: str, open_paren_pos: int) -> str:
    args, _, closed = _split_call_args(masked, open_paren_pos)
    return args[0] if (closed and args) else ""


def _is_cuda_call_checked(masked: str, call_start: int, open_paren_pos: int) -> bool:
    stmt_start = max(
        masked.rfind(";", 0, call_start),
        masked.rfind("{", 0, call_start),
        masked.rfind("}", 0, call_start),
    ) + 1
    prefix = masked[stmt_start:call_start]
    # Track unmatched '(' in the current statement prefix to handle multi-line wrappers.
    open_stack: list[int] = []
    for pos, ch in enumerate(prefix):
        if ch == "(":
            open_stack.append(pos)
        elif ch == ")" and open_stack:
            open_stack.pop()
    if open_stack:
        # Reject explicit static_cast<void>(cudaEventRecord(...)).
        before_paren = prefix[: open_stack[-1]].rstrip()
        if re.search(r"\bstatic_cast\s*<\s*void\s*>$", before_paren):
            return False
        return True

    trimmed = prefix.rstrip()
    if re.search(r"(?:cudaError_t|cublasStatus_t)\s*$", trimmed):
        return True
    if re.search(r"(?:=|return|&&|\|\||!|==|!=|\?|:)\s*$", trimmed):
        return True

    call_end = _skip_balanced(masked, open_paren_pos, "(", ")")
    tail = masked[call_end:].lstrip()
    if tail.startswith(("==", "!=")):
        return True
    return False


def find_unchecked_cuda_calls(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect unchecked critical CUDA/cuBLASLt calls and literal null-stream cudaLaunchHostFunc()."""
    findings: list[Finding] = []
    for m in UNCHECKED_CUDA_CALL_RE.finditer(masked):
        fn = m.group(1)
        open_pos = m.end() - 1
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1):
            continue
        if fn == "cudaLaunchHostFunc":
            arg0 = _first_call_arg(masked, open_pos)
            if NULL_STREAM_ARG_RE.fullmatch(arg0):
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "default-stream-host-func",
                        "cudaLaunchHostFunc() on literal null/default stream serializes all legacy streams; pass an explicit stream",
                    )
                )
        if not _is_cuda_call_checked(masked, m.start(), open_pos):
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unchecked-cuda-error",
                    f"unchecked {fn}() return value; wrap in CUDA_CHECK()/check_lt() or inspect cudaError_t",
                )
            )
    return findings


def scan_file(
    path: Path,
    root: Path = ROOT,
    device_ranges: list[tuple[int, int]] | None = None,
    lines: list[str] | None = None,
    comment_free: str | None = None,
    masked: str | None = None,
    family_arena_names: frozenset[str] = frozenset(),
) -> list[Finding]:
    rel = path.relative_to(root).as_posix()
    if lines is None or comment_free is None or masked is None:
        text = path.read_text(encoding="utf-8", errors="replace")
        if lines is None:
            lines = text.splitlines()
        if comment_free is None or masked is None:
            comment_free, masked = strip_comments_and_mask(text)
    cf_lines = comment_free.split("\n")
    mk_lines = masked.split("\n")
    out: list[Finding] = []
    in_encode = False
    is_hot = rel.startswith(HOT_DIRS)
    is_dit = bool(DIT_FILE_RE.match(rel)) or rel.startswith(DIT_PREFIXES)
    is_pin = rel.startswith(PIN_DIRS)
    is_layer_core = rel.startswith(LAYER_BOUNDARY_DIRS)
    is_codecs = rel == "native/src/models/h3/codecs.cpp"
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    for idx, raw in enumerate(lines):
        no_comment = cf_lines[idx] if idx < len(cf_lines) else ""
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if not code.strip():
            continue

        if is_codecs:
            if re.match(r"^[\w:<>\s]+Codecs::encode_\w+\s*\(", code):
                in_encode = True
            elif re.match(r"^[\w:<>\s]+Codecs::(?!encode_)\w+\s*\(", code):
                in_encode = False

        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if is_layer_core:
            if m := LAYER_INCLUDE_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in kernels/nn"))
            if m := MODEL_PRED_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in kernels/nn"))
            elif m := MODEL_NAME_LEAK_RE.search(no_comment):
                out.append(Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in kernels/nn"))
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if m := RAW_HOST_PIN_RE.search(code):
            out.append(Finding(rel, ln, "raw-host-pin", f"{m.group(1)}() bypasses core::Pinned budget/headroom"))
        if STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-dev-mailbox", "static device pointer/global mailbox breaks multi-stream/graph safety"))
        if STICKY_CUDA_ERR_RE.search(code) and not has_sticky_clear(lines, idx):
            out.append(Finding(rel, ln, "sticky-cuda-error", "!= cudaSuccess without cudaGetLastError() within 8 lines leaks sticky CUDA error"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file"))
            if "cudaEventSynchronize" in code and HOT_EVENT_SYNC_RE.search(code):
                out.append(Finding(rel, ln, "hot-event-sync", "cudaEventSynchronize() in hot-path file"))
            elif "sync" in code and HOT_DOT_SYNC_RE.search(code) and not in_device_body(ln):
                out.append(Finding(rel, ln, "hot-event-sync", "host event .sync()/.sync_nothrow() in hot-path file"))
            if path.name != "blas.cpp" and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside blas.cpp"))
            if HOT_GETENV_RE.search(code):
                out.append(Finding(rel, ln, "hot-getenv", "uncached std::getenv() in hot kernel/model path"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            ctor = "explicit Pinned(" in code or code.lstrip().startswith(("Pinned(", "explicit "))
            if not ctor and not has_nearby(lines, idx, ("host_mem_available_bytes", "host_mem_info", "try_pin"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned host alloc without host_mem_info()/host_mem_available_bytes() check"))
        if is_pin and has_zero_headroom_pin(code):
            out.append(Finding(rel, ln, "zero-headroom-pin", "try_pin/Pinned without explicit headroom (use os::host_pin_headroom_bytes())"))
        if BAD_TRIM_GATE_RE.search(code):
            out.append(Finding(rel, ln, "bad-trim-gate", "trim_working_set() gated on direct_align_bytes() == 0"))
        if (rel.startswith("native/src/models/") or rel.startswith("native/src/engine/")) and ADVISE_DONTNEED_RE.search(code):
            if not has_nearby(lines, idx, ("trim_working_set",), 3):
                out.append(Finding(rel, ln, "advise-without-trim", "advise_dontneed() without nearby os::trim_working_set()"))
        if not rel.startswith("native/src/core/os/") and WIN32_NARROW_IO_RE.search(code):
            out.append(Finding(rel, ln, "win32-narrow-fopen-or-rename", "use os::open_file_write() / os::atomic_replace() instead of raw fopen/fs::rename"))
        if is_dit and FUSION_GATE_RE.search(code):
            nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
            if not (
                code.lstrip().startswith("bool can_swiglu(")
                or "bool has_branch(" in code
                or "lora::branch(" in raw
                or "lora::branch(" in nxt
                or "lora::branch_gate(" in raw
                or "lora::branch_gate(" in nxt
                or "needs_full_" in raw
                or is_telemetry_reason(lines, idx)
            ):
                if not has_nearby(lines, idx, ("perf::state()", "used_fused"), 12):
                    out.append(Finding(rel, ln, "silent-fusion-bypass", "fusion bypass without nearby perf::state() telemetry"))
                elif BRANCH_GATE_RE.search(code):
                    out.append(Finding(rel, ln, "branch-fusion-fallback", "branch LoRA disables fused kernel"))
        if m := MAGIC_FRAME_RE.search(code):
            out.append(Finding(rel, ln, "magic-eviction-heuristic", f"hardcoded guide_frames > {m.group(1)} threshold"))
        if is_codecs and in_encode and CODEC_EVICT_RE.search(code):
            out.append(Finding(rel, ln, "per-encode-eviction", "codec evicted inside encode stage"))
        if is_dit and (m := OPT_VEC_DATA_RE.search(code)):
            vec = m.group(1).split("[")[0]
            guard = re.compile(rf"\b{re.escape(vec)}\.(?:empty|size)\s*\(")
            if not any(guard.search(lines[j]) for j in range(max(0, idx - 15), idx + 1)):
                out.append(Finding(rel, ln, "unguarded-optional-data", f"{vec}.data() read without .empty()/.size() guard"))
        if m := NOTE_SHADOW_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "note-shadowing-perf-field",
                    f'perf note("{m.group(1)}", ...) shadows top-level [tela:perf] field; use a typed recorder or suffixed tag (e.g. "{m.group(1)}_error")',
                )
            )
        if is_dit and RAW_PERF_LOG_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "raw-tela-perf-log",
                    "raw [tela:perf] log inside DiT/common/nn code; route through perf::state()",
                )
            )
    out.extend(find_unchecked_cuda_calls(rel, masked, lines))
    out.extend(find_model_fastpath_hazards(rel, masked, lines, family_arena_names=family_arena_names))
    return out


def scan_tree(root: Path = ROOT) -> tuple[list[Finding], dict[str, int]]:
    counts = {
        "dit_files": 0,
        "nn_files": 0,
        "kernel_files": 0,
        "common_files": 0,
        "hot_files": 0,
        "pin_files": 0,
        "codecs_files": 0,
    }
    scan_roots = (root / "native" / "src", root / "native" / "apps", root / "native" / "include")
    files: list[tuple[Path, str]] = []
    funcs_by_file: dict[str, list[CudaFunc]] = {}
    cf_by_file: dict[str, str] = {}
    masked_by_file: dict[str, str] = {}
    raw_lines_by_file: dict[str, list[str]] = {}

    for scan_root in scan_roots:
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            files.append((path, rel))
            text = path.read_text(encoding="utf-8", errors="replace")
            cf, mk = strip_comments_and_mask(text)
            cf_by_file[rel] = cf
            masked_by_file[rel] = mk
            raw_lines_by_file[rel] = text.splitlines()
            if path.suffix in {".cu", ".cuh"}:
                funcs_by_file[rel] = index_cuda_functions(cf, mk)

    wait_by_file, wait_global = resolve_pdl_waits(funcs_by_file)

    family_arenas: dict[str, set[str]] = {}
    for _, rel in files:
        parts = Path(rel).parts
        if len(parts) >= 4 and parts[0:3] == ("native", "src", "models") and parts[3] != "common":
            if rel.endswith((".h", ".hpp")):
                family_arenas.setdefault(parts[3], set()).update(
                    m.group(1) for m in ARENA_DECL_RE.finditer(masked_by_file[rel])
                )

    findings: list[Finding] = []
    for path, rel in files:
        if DIT_FILE_RE.match(rel):
            counts["dit_files"] += 1
        if rel.startswith("native/src/nn/"):
            counts["nn_files"] += 1
        if rel.startswith("native/src/kernels/"):
            counts["kernel_files"] += 1
        if rel.startswith("native/src/models/common/"):
            counts["common_files"] += 1
        if rel.startswith(HOT_DIRS):
            counts["hot_files"] += 1
        if rel.startswith(PIN_DIRS):
            counts["pin_files"] += 1
        if rel == "native/src/models/h3/codecs.cpp":
            counts["codecs_files"] += 1

        parts = Path(rel).parts
        fam = parts[3] if len(parts) >= 4 and parts[0:3] == ("native", "src", "models") else ""
        fam_arena_set = frozenset(family_arenas.get(fam, ()))
        dev_spans = [(fn.start_line, fn.end_line) for fn in funcs_by_file.get(rel, ())]
        findings.extend(
            scan_file(
                path,
                root=root,
                device_ranges=dev_spans,
                lines=raw_lines_by_file.get(rel),
                comment_free=cf_by_file.get(rel),
                masked=masked_by_file.get(rel),
                family_arena_names=fam_arena_set,
            )
        )

        if path.suffix in {".cu", ".cuh"}:
            findings.extend(
                find_msvc_nested_lambda_captures(
                    rel, masked_by_file[rel], raw_lines_by_file[rel], device_ranges=dev_spans
                )
            )

        if path.suffix in {".cu", ".cuh"} and rel != "native/src/kernels/common/pdl.cuh" and "pdl_launch" in masked_by_file[rel]:
            raw_lines = raw_lines_by_file[rel]
            for start_ln, end_ln, args in parse_pdl_launch_calls(masked_by_file[rel]):
                if any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1)):
                    continue
                if re.fullmatch(r"(?:false|0)", args[5].strip()):
                    continue
                kname = extract_kernel_name(args[0])
                has_wait = wait_by_file.get((rel, kname), wait_global.get(kname, False))
                if not has_wait:
                    findings.append(
                        Finding(
                            rel,
                            start_ln,
                            "pdl-missing-wait",
                            f"pdl_launch({kname}, ...) enables PDL but kernel lacks pdl_wait()/pdl_wait_fenced()",
                        )
                    )
    return findings, counts


def print_findings(findings: list[Finding], header: str) -> None:
    print(f"{header}: {len(findings)} violation(s)")
    for rule, count in sorted(Counter(f.rule for f in findings).items()):
        print(f"  - {rule}: {count}")
    if findings:
        print("By file:")
        for fname, count in sorted(Counter(f.file for f in findings).items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {fname}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for tela")
    parser.add_argument("--root", default=None, help="Repository root to scan (default: repo containing this script)")
    parser.add_argument("--report", action="store_true", help="Print full breakdown by rule & file and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any violation (default)")
    args = parser.parse_args(argv)
    scan_root = Path(args.root).resolve() if args.root else ROOT
    findings, counts = scan_tree(scan_root)
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        print(f"perf-lint SELF-CHECK FAILED: empty category counts: {missing} (counts={counts})", file=sys.stderr)
        return 1
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nFix the violation or justify cold-path usage with `// perf-lint-ok: <reason>`.")
        return 1
    print(f"perf-lint OK (0 violations; {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
