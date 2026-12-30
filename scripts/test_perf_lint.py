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
            ("native/src/models/badfam/dit.cpp", 35),
            ("native/src/models/badfam/dit.cpp", 38),
        ], f"hot-arena-resize mismatch: {by_rule}"
        assert by_rule.get("hot-device-buffer-alloc") == [
            ("native/src/models/badfam/dit.cpp", 17),
        ], f"hot-device-buffer-alloc mismatch: {by_rule}"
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


def test_perf_lint_pdl_noncoherent_ldg() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_pdl_ldg_") as td:
        root = Path(td)
        write_case(
            root,
            "native/src/kernels/moe/bad_pdl.cu",
            "\n".join(
                [
                    "__device__ int bad_helper(const int* p) { return __ldg(p); }",
                    "__device__ int good_helper(const int* p) { return pdl_load_gpu_relaxed_i32(p); }",
                    "__global__ void bad_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = __ldg(wl);",
                    "  float b = load_ro_f32(wts);",
                    "  int c = bad_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void good_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = pdl_load_gpu_relaxed_i32(wl);",
                    "  float b = pdl_load_gpu_relaxed_f32(wts);",
                    "  int c = good_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void non_pdl_kernel(const int* p) { (void)__ldg(p); }",
                    "void run(cudaStream_t s, bool en, const int* wl, const float* wts, const float* wf) {",
                    "  pdl_launch(bad_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(good_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(non_pdl_kernel, dim3(1), dim3(32), 0, s, false, wl);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        pdl_ldg = [f for f in findings if f.rule == "pdl-noncoherent-ldg"]
        assert sorted(f.line for f in pdl_ldg) == [1, 5, 6], f"expected lines [1, 5, 6], got {pdl_ldg}"


def test_cuda_coherence_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_hazards_") as td:
        root = Path(td)
        write_case(
            root,
            "native/src/kernels/linear/hazards.cu",
            "\n".join(
                [
                    "__global__ void bad_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    "}",
                    "__global__ void good_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");',
                    "}",
                    "__global__ void bad_splitk(uint32_t* split_done, uint32_t* done_ctas, int bx) {",
                    "  atomicAdd(split_done + bx, 1u);",
                    "  atomicAdd(done_ctas, 1u);",
                    "}",
                    "__global__ void good_splitk(uint32_t* split_done, int bx) {",
                    "  (void)splitk_arrive_last_u32(split_done, bx, 4);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("cluster-relaxed-after-dsmem") == [4], f"cluster: {by_rule}"
        assert by_rule.get("splitk-relaxed-done") == [12, 13], f"splitk: {by_rule}"


def test_sys_mapped_host_coherence_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_sys_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "native/src/kernels/moe/bad_ring.cu",
            "\n".join(
                [
                    "__device__ uint32_t load_acq(const uint32_t* p) {",
                    '    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;',
                    "}",
                    "__device__ void store_rel(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__global__ void ring_publish(Args a, int tid) {",
                    "    a.dev_scratch[tid] = tid;",
                    "    *a.seq_dev = 1u;",
                    "    a.ids_host_dev[tid] = tid;",
                    "    float* dst = a.x_host_dev + tid;",
                    "    dst[0] = 1.0f;",
                    "    a.ctrl->meta = 42u;",
                    "    *a.ctrl = 7u;",
                    "    __threadfence_system();",
                    "    store_rel(&a.ctrl->ticket, 1u);",
                    "}",
                    "__global__ void ring_consume(Args a, int tid) {",
                    "    while (load_acq(&a.ctrl->done) == 0u) {}",
                    "    float x = __ldcv(a.out_host_dev + tid);",
                    "    float y = __ldg(a.out_host_dev + tid + 1);",
                    "    a.out_gpu[tid] = x + y;",
                    "}",
                ]
            )
            + "\n",
        )
        bad_hits, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in bad_hits:
            if f.file == "native/src/kernels/moe/bad_ring.cu":
                by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("sys-release-plain-store") == [10, 12, 13, 14], by_rule
        assert by_rule.get("sys-acquire-weak-load") == [20, 21], by_rule

        bad.unlink()
        write_case(
            root,
            "native/src/kernels/moe/good_ring.cu",
            "\n".join(
                [
                    "__device__ uint32_t load_acq(const uint32_t* p) {",
                    '    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;',
                    "}",
                    "__device__ void store_rel(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__device__ void store_sys_f32(float* p, float v) {",
                    '    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v));',
                    "}",
                    "__device__ void store_sys_u32(uint32_t* p, uint32_t v) {",
                    '    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__device__ float load_sys_f32(const float* p) {",
                    '    float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v;',
                    "}",
                    "__global__ void ring_publish(Args a, int tid) {",
                    "    a.dev_scratch[tid] = tid;",
                    "    float* dst = a.x_host_dev + tid;",
                    "    store_sys_f32(dst, 1.0f);",
                    "    store_sys_u32(&a.ctrl->meta, 42u);",
                    "    __threadfence_system();",
                    "    store_rel(&a.ctrl->ticket, 1u);",
                    "}",
                    "__global__ void ring_consume(Args a, int tid) {",
                    "    while (load_acq(&a.ctrl->done) == 0u) {}",
                    "    float x = load_sys_f32(a.out_host_dev + tid);",
                    "    a.out_gpu[tid] = x;",
                    "}",
                ]
            )
            + "\n",
        )
        good_hits, _ = perf_lint.scan_tree(root)
        assert not good_hits, f"clean .sys ring should pass with 0 violations, got {good_hits}"


def test_dead_l2_persist_member() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_l2_") as td:
        root = Path(td)
        write_case(
            root,
            "native/src/models/badfam/dit.h",
            "struct State {\n  cuda::L2PersistPartition l2_persist_partition;\n};\n",
        )
        write_case(
            root,
            "native/src/models/goodfam/dit.h",
            "struct State {\n  cuda::L2PersistPartition l2_persist_partition;\n};\n",
        )
        write_case(
            root,
            "native/src/models/goodfam/dit.cpp",
            "void init_l2(std::size_t n, cudaStream_t s) {\n"
            "  state_->l2_persist_partition = cuda::L2PersistPartition(n);\n"
            "  (void)apply_l2_access_window(s, spec);\n"
            "}\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        dead = [(f.file, f.line) for f in findings if f.rule == "dead-l2-persist-member"]
        assert dead == [("native/src/models/badfam/dit.h", 2)], f"expected badfam/dit.h:2, got {dead}"


def test_stale_model_leak_allowlist() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_stale_leak_") as td:
        root = Path(td)
        orig_ml = dict(perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST)
        orig_pdl = dict(perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST)
        try:
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.clear()
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.update({
                "native/src/nn/legacy.cpp": 1,
                "native/src/nn/ghost.cpp": 1,
            })
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.clear()

            # 1 hit matches cap -> 0 violations; 2 hits exceeds cap -> 1 violation on line 2
            p = write_case(root, "native/src/nn/legacy.cpp", "bool f() { return is_h3(); }\n")
            assert not [f for f in perf_lint.scan_file(p, root=root) if f.rule == "model-leak-identifier"]

            write_case(root, "native/src/nn/legacy.cpp", "bool f() { return is_h3(); }\nbool g() { return is_qwen(); }\n")
            grown = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "model-leak-identifier"]
            assert [f.line for f in grown] == [2], grown

            # Cleaned to 0 hits + missing ghost.cpp both trigger stale-model-leak-allowlist
            write_case(root, "native/src/nn/legacy.cpp", "bool f() { return true; }\n")
            stale_hits, _ = perf_lint.scan_tree(root, check_stale_allowlists=True)
            stale_files = {f.file for f in stale_hits if f.rule == "stale-model-leak-allowlist"}
            assert stale_files == {"native/src/nn/legacy.cpp", "native/src/nn/ghost.cpp"}, stale_files
        finally:
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.clear()
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.update(orig_ml)
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.clear()
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.update(orig_pdl)


def test_overloaded_sys_helpers_and_deterministic_pdl_allowlist() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_overload_pdl_") as td:
        root = Path(td)
        # Overloaded __device__ helpers: 1st overload uses .sys PTX, 2nd same-name overload does not.
        write_case(
            root,
            "native/src/kernels/moe/overload_sys.cu",
            "\n".join(
                [
                    "__device__ void signal_sys(uint32_t* p, uint32_t v) {",
                    '  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v));',
                    "}",
                    "__device__ void signal_sys(int x) { (void)x; }",
                    "__device__ uint32_t poll_sys(const uint32_t* p) {",
                    '  uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;',
                    "}",
                    "__device__ uint32_t poll_sys(int x) { return uint32_t(x); }",
                    "__global__ void pub(Args a, int tid) {",
                    "  a.ctrl->meta = 1u;",
                    "  signal_sys(&a.ctrl->ticket, 1u);",
                    "}",
                    "__global__ void sub(Args a, int tid) {",
                    "  while (poll_sys(&a.ctrl->done) == 0u) {}",
                    "  float x = __ldcv(a.out_host_dev + tid);",
                    "  a.out_gpu[tid] = x;",
                    "}",
                ]
            )
            + "\n",
        )
        hits, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in hits:
            if f.file == "native/src/kernels/moe/overload_sys.cu":
                by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("sys-release-plain-store") == [10], by_rule
        assert by_rule.get("sys-acquire-weak-load") == [15], by_rule

        # Deterministic PDL allowlist slicing (helper on line 1, kernel hits on lines 4 & 5 -> cap=2 reports line 5).
        orig_ml = dict(perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST)
        orig_pdl = dict(perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST)
        try:
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.clear()
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.clear()
            rel_pdl = "native/src/kernels/moe/pdl_slice.cu"
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.update({
                rel_pdl: 2,
                "native/src/kernels/moe/ghost_pdl.cu": 1,
            })
            write_case(
                root,
                rel_pdl,
                "\n".join(
                    [
                        "__device__ int h(const int* p) { return __ldg(p); }",
                        "__global__ void k(const int* p) {",
                        "  pdl_wait();",
                        "  int a = __ldg(p);",
                        "  int b = __ldg(p + 1);",
                        "  (void)(a + b + h(p));",
                        "}",
                        "void go(cudaStream_t s, const int* p) { pdl_launch(k, dim3(1), dim3(32), 0, s, true, p); }",
                    ]
                )
                + "\n",
            )
            pdl_hits, _ = perf_lint.scan_tree(root, check_stale_allowlists=True)
            reported = [f.line for f in pdl_hits if f.file == rel_pdl and f.rule == "pdl-noncoherent-ldg"]
            assert reported == [5], f"expected deterministic slice reporting line [5], got {reported}"
            stale_pdl = [f.file for f in pdl_hits if f.rule == "stale-pdl-ldg-allowlist"]
            assert stale_pdl == ["native/src/kernels/moe/ghost_pdl.cu"], stale_pdl
        finally:
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.clear()
            perf_lint.MODEL_LEAK_LEGACY_ALLOWLIST.update(orig_ml)
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.clear()
            perf_lint.PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.update(orig_pdl)


def test_cli_root_flag() -> None:
    rc = perf_lint.main(["--root", str(perf_lint.ROOT), "--strict"])
    assert rc == 0, f"perf_lint --root failed with rc={rc}"


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["dit_files"] == 0


def test_dispatch_monotonicity_and_raw_sm() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_disp_") as td:
        root = Path(td)
        nn_case = write_case(
            root,
            "native/src/nn/linear.cpp",
            "\n".join(
                [
                    "int pick(const Facts& f) {",
                    "  if (!f.has_fp8 && supports_int8(f)) { run_int8(); }",
                    "  if (!f.has_fp4 && supports_int8(f)) return 0;",
                    "  const bool bad_b = !f.has_fp8 && can_w8a8(f);",
                    "  if (f.cc == 89) { run_ada(); }",
                    "  return m > 16 ? bf16 : int8_path;",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(nn_case, root=root)
        neg = [f.line for f in findings if f.rule == "neg-capability-dispatch"]
        raw_sm = [f.line for f in findings if f.rule == "raw-sm-dispatch"]
        tern = [f.line for f in findings if f.rule == "ternary-bf16-shortcircuit"]
        assert neg == [2, 4], f"expected neg-capability-dispatch [2, 4], got {neg}"
        assert raw_sm == [5], f"expected raw-sm-dispatch [5], got {raw_sm}"
        assert tern == [6], f"expected ternary-bf16-shortcircuit [6], got {tern}"


def test_static_gpu_buffer_and_ratchet() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_sgb_") as td:
        root = Path(td)
        rel = "native/src/kernels/linear/scratch.cu"
        write_case(
            root,
            rel,
            "\n".join(
                [
                    "namespace tela {",
                    "DeviceBuf g_bad_buf;",
                    "struct Holder {",
                    "  static DeviceBuf make_default();",
                    "  static Arena create_arena(int n);",
                    "};",
                    "void run() {",
                    "  static Arena s_scratch;",
                    "  static std::unique_ptr<Heap> s_heap;",
                    "}",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        sgb = [f.line for f in findings if f.rule == "static-gpu-buffer"]
        assert sgb == [2, 8, 9], f"expected static-gpu-buffer on [2, 8, 9] (factory decls excluded), got {sgb}"
        assert not hasattr(perf_lint, "STATIC_GPU_BUFFER_LEGACY_ALLOWLIST")


def test_silent_skip_test_loop_and_unguarded_tok_gather() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_skip_") as td:
        root = Path(td)
        write_case(
            root,
            "native/tests/l0/bad_loop.cpp",
            "\n".join(
                [
                    "void run_all() {",
                    "  for (int i = 0; i < 4; ++i) {",
                    "    if (!supports_fast(i)) continue;",
                    "    if (kernels::supports_gemm(i)) {",
                    "      run_gemm(i);",
                    "    }",
                    "  }",
                    "}",
                    "void run_checked() {",
                    "  for (int i = 0; i < 4; ++i) {",
                    "    const bool exp = expect_supported(i);",
                    "    if (!supports_fast(i)) continue;",
                    "  }",
                    "}",
                ]
            )
            + "\n",
        )
        write_case(
            root,
            "native/src/kernels/embed/gather.cu",
            "\n".join(
                [
                    "__global__ void bad_gather(const int* tokens, const float* table, float* out) {",
                    "  int tok = tokens[threadIdx.x];",
                    "  out[threadIdx.x] = *(table + tok * 4);",
                    "}",
                    "__global__ void ok_gather(const int* tokens, int vocab, const float* table, float* out) {",
                    "  int tok = tokens[threadIdx.x];",
                    "  if (static_cast<uint64_t>(tok) >= static_cast<uint64_t>(vocab)) return;",
                    "  out[threadIdx.x] = *(table + tok * 4);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        skips = [f.line for f in findings if f.rule == "silent-skip-test-loop"]
        toks = [f.line for f in findings if f.rule == "unguarded-tok-gather"]
        assert skips == [3, 4], f"expected silent-skip-test-loop [3, 4], got {skips}"
        assert toks == [3], f"expected unguarded-tok-gather [3], got {toks}"


def test_raw_mem_get_info_silent_fallback_and_widened_layers() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_wide_") as td:
        root = Path(td)
        write_case(root, "native/src/models/newfam/dit.cpp", "\n")
        write_case(
            root,
            "native/src/core/bad_core.cpp",
            '#include "nn/tensor.h"\nint x = 0;\n',
        )
        write_case(
            root,
            "native/src/serve/bad_serve.cpp",
            '#include "kernels/linear/types.h"\n#include "models/h3/config.h"\n#include <cuda_runtime.h>\nint y = 0;\n',
        )
        write_case(
            root,
            "native/src/plan/leak.cpp",
            "void f() { const bool b = is_ideogram(1); int relayvsr_x = 0; int newfam_k = 0; (void)(b + relayvsr_x + newfam_k); }\n",
        )
        write_case(
            root,
            "native/src/engine/bad_mem.cpp",
            "void q() { size_t a, b; cudaMemGetInfo(&a, &b); }\n",
        )
        write_case(
            root,
            "native/src/models/h3/bad_fb.cpp",
            "\n".join(
                [
                    "void f(int s) {",
                    "  if (res.status == GraphReplay::fallback) run_body();",
                    "  const char* e = getenv(\"FOO\");",
                    "  std::memcpy(dst, opt_buf->data(), 16);",
                    "  (void)e;",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root, check_stale_allowlists=False)
        rules = {(f.file, f.rule) for f in findings}
        assert ("native/src/core/bad_core.cpp", "layer-include-leak") in rules, rules
        assert ("native/src/serve/bad_serve.cpp", "layer-include-leak") in rules, rules
        assert ("native/src/plan/leak.cpp", "model-leak-identifier") in rules, rules
        assert ("native/src/engine/bad_mem.cpp", "raw-mem-get-info") in rules, rules
        assert not hasattr(perf_lint, "RAW_MEM_GET_INFO_LEGACY_ALLOWLIST")
        assert not hasattr(perf_lint, "SILENT_SKIP_TEST_LEGACY_ALLOWLIST")
        assert not hasattr(perf_lint, "RAW_SM_DISPATCH_LEGACY_ALLOWLIST")
        assert ("native/src/models/h3/bad_fb.cpp", "silent-graph-fallback") in rules, rules
        assert ("native/src/models/h3/bad_fb.cpp", "hot-getenv") in rules, rules
        assert ("native/src/models/h3/bad_fb.cpp", "unguarded-optional-data") in rules, rules


def test_ffmpeg_shortest_ban_in_engine_media() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_shortest_") as td:
        root = Path(td)
        bad_stream = write_case(
            root,
            "native/src/engine/media/stream.cpp",
            "\n".join(
                [
                    'args.insert(args.end(), {"-i", src, "-shortest"});',
                    '// "-shortest" in comment is ignored',
                    'args.insert(args.end(), {"-t", dur, "-i", src});',
                ]
            )
            + "\n",
        )
        bad_media = write_case(
            root,
            "native/src/engine/media.cpp",
            'args.push_back("-shortest");\n',
        )
        ok_other = write_case(
            root,
            "native/apps/tela/other.cpp",
            'const char* flag = "-shortest";\n',
        )
        h1 = [f for f in perf_lint.scan_file(bad_stream, root=root) if f.rule == "ffmpeg-shortest-truncation"]
        h2 = [f for f in perf_lint.scan_file(bad_media, root=root) if f.rule == "ffmpeg-shortest-truncation"]
        h3 = [f for f in perf_lint.scan_file(ok_other, root=root) if f.rule == "ffmpeg-shortest-truncation"]
        assert [f.line for f in h1] == [1], f"expected line [1], got {h1}"
        assert [f.line for f in h2] == [1], f"expected line [1], got {h2}"
        assert not h3, f"expected 0 hits outside engine/media, got {h3}"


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
    test_perf_lint_pdl_noncoherent_ldg()
    test_cuda_coherence_rules()
    test_sys_mapped_host_coherence_rules()
    test_dead_l2_persist_member()
    test_stale_model_leak_allowlist()
    test_overloaded_sys_helpers_and_deterministic_pdl_allowlist()
    test_cli_root_flag()
    test_empty_tree_fails_closed()
    test_dispatch_monotonicity_and_raw_sm()
    test_static_gpu_buffer_and_ratchet()
    test_silent_skip_test_loop_and_unguarded_tok_gather()
    test_raw_mem_get_info_silent_fallback_and_widened_layers()
    test_ffmpeg_shortest_ban_in_engine_media()
    test_live_repo_clean_and_counts_all_families()
    print("PASS test_perf_lint (21/21)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
