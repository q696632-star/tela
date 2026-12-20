#!/usr/bin/env python3
"""Self-tests for scripts/perf_lint.py; no compiler, CUDA toolkit, or GPU required."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint  # noqa: E402


def write_case(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_is_dit_regex_matches_all_families() -> None:
    for rel in (
        "native/src/models/h3/dit.cpp",
        "native/src/models/h3/dit_graph.cpp",
        "native/src/models/ideogram4/dit.cpp",
        "native/src/models/relayvsr/dit.cpp",
        "native/src/models/seedvr2/dit.cpp",
        "native/src/models/future_family/dit_blocks.cpp",
    ):
        assert perf_lint.DIT_FILE_RE.match(rel), f"expected DIT_FILE_RE match for {rel}"
    for rel in (
        "native/src/models/h3/pipeline.cpp",
        "native/src/models/qwen3vl/qwen3vl.cpp",
        "native/src/core/perf.cpp",
    ):
        assert not perf_lint.DIT_FILE_RE.match(rel), f"unexpected DIT_FILE_RE match for {rel}"


def test_note_shadowing_scans_unmasked_strings() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_note_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "native/src/models/ideogram4/dit.cpp",
            "\n".join(
                [
                    'perf::state().note("cuda_graph", "OFF(streamed_blocks)");',
                    'perf::state().note("pdl", "disabled");',
                    'perf::state().note("qkv_chunk", "off");',
                    'perf::state().note("cuda_graph_error", "cudaErrorStreamCaptureUnsupported");',
                    '// perf::state().note("cuda_graph", "comment_ignored");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        shadow = [f for f in findings if f.rule == "note-shadowing-perf-field"]
        assert [f.line for f in shadow] == [1, 2, 3], f"expected lines [1, 2, 3], got {shadow}"


def test_raw_tela_perf_log_in_dit() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_raw_") as td:
        root = Path(td)
        bad_dit = write_case(
            root,
            "native/src/models/seedvr2/dit_sampler.cpp",
            "\n".join(
                [
                    'log("[tela:perf]", "event=foo reason=bar");',
                    'notice("[tela:perf:warn] manual");',
                    '// log("[tela:perf]", "comment_ignored");',
                    'log("seedvr2", "normal_info_ok");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad_dit, root=root)
        raw = [f for f in findings if f.rule == "raw-tela-perf-log"]
        assert [f.line for f in raw] == [1, 2], f"expected lines [1, 2], got {raw}"

        ok_core = write_case(
            root,
            "native/src/core/perf.cpp",
            'notice("[tela:perf:warn] " + warns);\n',
        )
        core_raw = [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "raw-tela-perf-log"]
        assert not core_raw, f"core/perf.cpp must be allowed to emit [tela:perf], got {core_raw}"


def test_comment_and_string_masking_bypasses_fixed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_mask_") as td:
        root = Path(td)
        case = write_case(
            root,
            "native/src/models/h3/sample.cpp",
            "\n".join(
                [
                    'log("url", "https://example.com"); cudaDeviceSynchronize();',
                    '/* inline comment */ cudaDeviceSynchronize();',
                    '/* multiline',
                    '   cudaDeviceSynchronize();',
                    '*/ cudaDeviceSynchronize();',
                    'log("text", "cudaDeviceSynchronize()");',
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "device-sync"]
        assert [f.line for f in hits] == [1, 2, 5], f"expected lines [1, 2, 5], got {hits}"


def test_hot_sync_memcpy_and_memset() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_memcpy_") as td:
        root = Path(td)
        case = write_case(
            root,
            "native/src/models/h3/hot.cpp",
            "\n".join(
                [
                    "CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));",
                    "CUDA_CHECK(cudaMemset(dst, 0, n));",
                    "CUDA_CHECK(cudaMemcpy2D(dst, dp, src, sp, w, h, cudaMemcpyDeviceToHost));",
                    "CUDA_CHECK(cudaMemset2D(dst, dp, 0, w, h));",
                    "CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));",
                    "CUDA_CHECK(cudaMemsetAsync(dst, 0, n, stream));",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "hot-path-sync-alloc"]
        assert [f.line for f in hits] == [1, 2, 3, 4], f"expected lines [1, 2, 3, 4], got {hits}"


def test_unchecked_cuda_and_null_host_func() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_err_") as td:
        root = Path(td)
        case = write_case(
            root,
            "native/apps/tela/example.cpp",
            "\n".join(
                [
                    "void f(cudaStream_t s, cudaEvent_t ev, cudaGraphExec_t exec, cudaGraph_t g) {",
                    "  cudaEventRecord(ev, s);",
                    "  if (true) cudaStreamWaitEvent(s, ev, 0);",
                    "  (void)cudaGraphLaunch(exec, s);",
                    "  static_cast<void>(cublasLtMatmul(a, b, c));",
                    "  cudaGraphInstantiate(&exec, g, 0);",
                    "  cudaLaunchHostFunc(nullptr, fn, arg);",
                    "  CUDA_CHECK(cudaLaunchHostFunc(0, fn, arg));",
                    "  CUDA_CHECK(",
                    "      cudaEventRecord(ev, s));",
                    "  check_lt(",
                    "      cublasLtMatmul(a, b, c));",
                    "  const cudaError_t err =",
                    "      cudaGraphInstantiate(&exec, g, 0);",
                    "  if (",
                    "      cudaEventRecord(ev, s) != cudaSuccess) { (void)cudaGetLastError(); }",
                    "  cudaEventDestroy(ev);",
                    "  (void)cudaGetLastError();",
                    "  CUDA_CHECK(cudaLaunchHostFunc(s, fn, arg));",
                    "  return cublasLtMatmul(a, b, c);",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(case, root=root)
        unchecked = [f for f in findings if f.rule == "unchecked-cuda-error"]
        null_stream = [f for f in findings if f.rule == "default-stream-host-func"]
        assert [f.line for f in unchecked] == [2, 3, 4, 5, 6, 7], f"expected unchecked [2..7], got {unchecked}"
        assert [f.line for f in null_stream] == [7, 8], f"expected null_stream [7, 8], got {null_stream}"


def test_model_fastpath_contract_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_fastpath_") as td:
        root = Path(td)
        write_case(
            root,
            "native/src/models/badfam/dit.h",
            "\n".join(
                [
                    "namespace tela::models::badfam {",
                    "struct BadDit {",
                    "  Arena scratch_;",
                    "};",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "native/src/models/badfam/dit.cpp",
            "\n".join(
                [
                    "struct HelperCtor {",
                    "  std::vector<float> v;",
                    "  Arena arena;",
                    "  HelperCtor() : v(8) {",
                    "    arena.resize(1024);",
                    "    CUDA_CHECK(cudaMemcpyAsync(dst, v.data(), 32, cudaMemcpyHostToDevice, s));",
                    "  }",
                    "};",
                    "void BadDit::prepare_step(std::size_t n, cudaStream_t s) {",
                    "  scratch_.resize(n);",
                    "  std::vector<int> init_v(4);",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, init_v.data(), 16, cudaMemcpyHostToDevice, s));",
                    "}",
                    "void BadDit::forward(int step, const StepParams& p, cudaStream_t s) {",
                    "  scratch_.resize(4096);",
                    "  scratch_.try_resize(8192);",
                    "  cuda::DeviceBuf tmp(1024);",
                    "  std::vector<float> host_vec(16);",
                    "  host_vec.resize(32);",
                    "  std::array<float, 4> host_arr{};",
                    "  const auto host_auto = build_sin(step);",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_vec.data(), 64, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_arr.data(), 16, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_auto.data(), 16, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &step, step < 2 ? 4 : 8, cudaMemcpyHostToDevice, s));",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, &p.range, 12, cudaMemcpyHostToDevice, s));",
                    "  const std::byte* pinned_stage = pin_->data();",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, pinned_stage, 64, cudaMemcpyHostToDevice, s));",
                    '  perf::state().note("pageable_h2d", "explicit fallback");',
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, host_arr.data(), 16, cudaMemcpyHostToDevice, s));",
                    "}",
                    "void BadDit::run_denoise_loop(int steps) {",
                    "  scratch_.resize(2048);",
                    "  auto eval_step = [&]() {",
                    "    scratch_.resize(4096);",
                    "  };",
                    "  for (int i = 0; i < steps; ++i) {",
                    "    scratch_.resize(1024);",
                    "    eval_step();",
                    "  }",
                    "}",
                    "void BadDit::run_eager(int step) {",
                    "  graphs_enabled_ = false;",
                    "}",
                    "void BadDit::evaluate_silent(bool ok) {",
                    "  if (!ok) graphs_enabled_ = false;",
                    "  const bool allow_graph = ok;",
                    "  if (!allow_graph) {",
                    "    run_eager(0);",
                    "  }",
                    "  capture_or_replay(0);",
                    "}",
                    "void BadDit::evaluate_noted(bool ok) {",
                    "  const bool allow_graph = ok;",
                    "  if (!allow_graph) {",
                    "    perf::state().record_graph_off(perf::k_off_user);",
                    "    run_eager(0);",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        # Weights files and stage orchestrators are excluded from hot-arena-resize
        write_case(
            root,
            "native/src/models/badfam/dit_weights.cpp",
            "\n".join(
                [
                    "void upload_bad(Arena& a, cudaStream_t s) {",
                    "  a.resize(4096);",
                    "  std::vector<float> w(16);",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, w.data(), 64, cudaMemcpyHostToDevice, s));",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "native/src/models/badfam/pipeline.cpp",
            "\n".join(
                [
                    "void BadPipeline::render(Arena& stage, cudaStream_t s) {",
                    "  stage.resize(4096);",
                    "  std::vector<float> cold(8);",
                    "  {",
                    "    gpu::StreamSyncGuard sg(s);",
                    "    CUDA_CHECK(cudaMemcpyAsync(dst, cold.data(), 32, cudaMemcpyHostToDevice, s));",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        # Fail-closed coverage: brand-new model file name is scanned automatically.
        write_case(
            root,
            "native/src/models/newfam/stepper.cpp",
            "\n".join(
                [
                    "void step_once(cudaStream_t s) {",
                    "  std::array<float, 4> tmp{};",
                    "  CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), 16, cudaMemcpyHostToDevice, s));",
                    "}",
                ]
            )
            + "\n",
        )

        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[tuple[str, int]]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append((f.file, f.line))

        assert sorted(by_rule.get("hot-arena-resize", [])) == [
            ("native/src/models/badfam/dit.cpp", 15),
            ("native/src/models/badfam/dit.cpp", 16),
            ("native/src/models/badfam/dit.cpp", 17),
            ("native/src/models/badfam/dit.cpp", 35),
            ("native/src/models/badfam/dit.cpp", 38),
        ], f"hot-arena-resize mismatch: {by_rule}"
        assert by_rule.get("hot-stack-h2d") == [
            ("native/src/models/badfam/dit.cpp", 22),
            ("native/src/models/badfam/dit.cpp", 23),
            ("native/src/models/badfam/dit.cpp", 24),
            ("native/src/models/badfam/dit.cpp", 25),
            ("native/src/models/badfam/dit.cpp", 26),
            ("native/src/models/newfam/stepper.cpp", 3),
        ], f"hot-stack-h2d mismatch: {by_rule}"
        assert by_rule.get("silent-graph-disable") == [
            ("native/src/models/badfam/dit.cpp", 46),
            ("native/src/models/badfam/dit.cpp", 48),
        ], f"silent-graph-disable mismatch: {by_rule}"


def test_cli_root_flag() -> None:
    rc = perf_lint.main(["--root", str(perf_lint.ROOT), "--strict"])
    assert rc == 0, f"perf_lint --root failed with rc={rc}"


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["dit_files"] == 0


def test_live_repo_clean_and_counts_all_families() -> None:
    findings, counts = perf_lint.scan_tree(perf_lint.ROOT)
    assert not findings, f"live repo has perf_lint findings: {findings}"
    assert counts["dit_files"] >= 4, f"expected >= 4 dit_files across model families, got {counts}"


def main() -> int:
    test_is_dit_regex_matches_all_families()
    test_note_shadowing_scans_unmasked_strings()
    test_raw_tela_perf_log_in_dit()
    test_comment_and_string_masking_bypasses_fixed()
    test_hot_sync_memcpy_and_memset()
    test_unchecked_cuda_and_null_host_func()
    test_model_fastpath_contract_rules()
    test_cli_root_flag()
    test_empty_tree_fails_closed()
    test_live_repo_clean_and_counts_all_families()
    print("PASS test_perf_lint (10/10)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
