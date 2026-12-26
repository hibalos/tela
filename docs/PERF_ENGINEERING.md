# Performance Engineering & Observability

`tela` ships six lightweight tools so silent fusion fallbacks, GPU pipeline stalls, register spills, warp races, kernel bottlenecks, and host-RAM/VRAM leaks never go unnoticed:

1. **Runtime `[tela:perf]` telemetry + NVTX3 ranges** — printed automatically on every render.
2. **Static `scripts/perf_lint.py`** — sub-second CI/local analyzer catching hot-path syncs, allocs, fallbacks, PDL races, static GPU buffers, capability-dispatch traps, layer/model leaks, and empty-vector traps.
3. **1-command `scripts/profile_nsys.sh`** — NVIDIA Nsight Systems timeline capture + plain-English summary tables.
4. **1-command `scripts/profile_ncu.sh`** — NVIDIA Nsight Compute single-pass kernel roofline & warp-stall table.
5. **Static `scripts/check_spills.py`** — Law 4 zero-spill + arch ODR gate via `cuobjdump --dump-resource-usage` + `--dump-sass` + `--dump-elf` (`STACK`, `LOCAL`, `STL`, `LDL`, `REGS/cap`, `--baseline` ratchet).
6. **`scripts/check_cuda_sanitizers.py` & `scripts/profile_mem.py`** — CTest-discovered CUDA `memcheck`/`synccheck`/`racecheck`/`initcheck` runner (fail-closed on `passed == 0`) and Linux host-RAM/disk-I/O/VRAM leak scorecard with cgroup v2 & `vram_balloon` stress caps.

---

## 1. Runtime Fast-Path Telemetry (`[tela:perf]`)

Every generation run writes one structured summary line to `stderr` right after the render line:

```text
[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON cuda_graph=ON(nodes=412,replays=5) pdl=ON(launches=250) text_evictions=1 streamed_blocks=0/50 enc=1.42s dit=0.85s vae=0.21s total=2.55s peak_vram=18.42GiB vram_plan=resident=50/50
[tela:perf:warn] text_evictions=1 (text_encoder evicted after encode_prompt)
```

### Fields

| Field | Meaning |
|---|---|
| `qkv_chunk`, `quant_norm`, `attn_gate`, `swiglu_quant`, `mlp_gate` | Capability-scoped DiT fusion status: `ON` or `OFF(<reason>)` (emitted only by models that execute each fusion; zero `N/A` spam). |
| `cuda_graph` | CUDA Graph capture/replay status owned by `model::capture_or_replay()`: `ON(nodes=<N>,replays=<R>)` (where `R = captures + replays`), `ON(nodes=<N>,replays=<R>,partial=<reason>)`, or `OFF(<reason>)` (e.g. `user`, `single_step`, `short_run`, `gpu_limit`, `streamed_blocks`, `capture_failed`). |
| `pdl` | Programmatic Dependent Launch (PDL) status: `ON(launches=<N>)` or auto-finalized `OFF(sm<90)` / `OFF(not_applicable)` / `OFF(user)`. |
| `text_evictions` | Number of times `text_encoder` was evicted after `encode_prompt()` (omitted when `0`). |
| `heap_parks` | Mid-render DiT weight evictions to host RAM (omitted when `0`). |
| `streamed_blocks` | DiT blocks streamed over PCIe per step (`0/50` = all 50 blocks resident in VRAM). |
| `gpu_limit` | Active GPU duty-cycle ceiling percentage from `gpu::active_pacer()` (printed when `< 100%`, e.g., `gpu_limit=60%`). |
| `load`, `enc`, `dit`, `vae`, `total` | Wall-clock stage durations in seconds (`load` emitted when lazy load/restore >= 5 ms). |
| `peak_vram` | Process-scoped NVML peak VRAM in GiB (`vram::self_used_bytes()`, with `cudaMemGetInfo` fallback). |
| `vram_plan`, `ref_cache`, `overlap_encode` | Optional model-specific fields attached via `perf::state().set_field(key, value)` (omitted when unset). |

### Automatic `[tela:perf:warn]` Triggers

Per-render isolation is enforced via RAII `perf::RunScope` (resetting on entry and exit, including exception unwind), with separate scopes for Stage 1 generation and Stage 2 external upscaling. `tela` emits a `[tela:perf:warn]` line automatically whenever any of the following occur:

- Any DiT fusion (`qkv_chunk`, `quant_norm`, `attn_gate`, `swiglu_quant`, `mlp_gate`) records a typed `perf::OffReason` with `warn == true`.
- `cuda_graph` records an unexpected `OffReason` (`warn == true`, e.g. `capture_failed`, `low_vram`, `streamed_blocks`, `dynamic_layout`, `default_stream`, `no_staging`, `spark_reblock`, `streamed_branch`), either as `cuda_graph=OFF(<reason>)` or `cuda_graph=ON(partial=<reason>)`.
- `pdl` records a warning `OffReason` while `launches == 0`.
- `text_evictions > 0`, `heap_parks > 0`, or any `perf::state().note(...)` fallback fires.

Pass `--strict-fastpath` (or `--strict-fastpath off`, or `TELA_STRICT_FASTPATH=1`) to throw `std::runtime_error("[tela:perf:strict] ...")` on any `[tela:perf:warn]` trigger instead of degrading silently. `tela serve` also exposes the last render's fast-path gates and warnings under `GET /health` (`perf` object).

### Adding a New Fallback Hook

Include `"core/perf.h"` and add one line on the slow path (zero cost on the fast path; guard with `#ifndef TELA_W4A4_BUILDING_SHARED` inside files compiled into standalone `libtela_w4a4`):

```cpp
#include "core/perf.h"

perf::state().note("my_fallback_tag", "plain-English reason this slow path ran");
```

### NVTX3 Ranges

When `<nvtx3/nvToolsExt.h>` is present at build time (standard CUDA Toolkit, header-only), `perf::Range` automatically labels `encode`, `dit_step`, `attention`, `linear`, and `vae_decode` in Nsight Systems timelines with zero overhead when no profiler is attached.

---

## 2. Static Perf-Lint (`scripts/perf_lint.py`)

Stdlib-only Python static analyzer scanning `native/src/` and `native/apps/` in < 1 s with **zero file-level exemptions**.

```bash
# CI gate (default & --strict): fail (exit 1) on ANY unannotated violation
python3 scripts/perf_lint.py

# Full breakdown by rule and file (exits 0; --root scans another checkout read-only)
python3 scripts/perf_lint.py --report
python3 scripts/perf_lint.py --root /path/to/repo --report
```

### Rules Checked

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `native/src/` or `native/apps/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, `cudaMallocManaged()`, or synchronous `cudaMemcpy()` / `cudaMemset()` / `cudaMemcpy2D()` / `cudaMemset2D()` in runtime hot-path directories (`models/`, `kernels/`, `lora/`, `plan/`, `nn/`).
- `unchecked-cuda-error`: unchecked return values from `cudaEventRecord`, `cudaStreamWaitEvent`, `cudaGraphLaunch`, `cudaGraphInstantiate*`, `cudaLaunchHostFunc`, or `cublasLtMatmul` (statement-aware across multi-line calls).
- `default-stream-host-func`: passing literal `nullptr`/`0`/`cudaStreamDefault` as the stream to `cudaLaunchHostFunc()`.
- `hot-event-sync`: raw `cudaEventSynchronize()` or host-side value-member `.sync()` / `.sync_nothrow()` in `HOT_DIRS` (`models/`, `kernels/`, `lora/`, `plan/`, `nn/`) outside `__global__`/`__device__` bodies — route justified cold/staging barriers through `gpu::sync_*` / `gpu::drain_teardown` (`core/check.h` for stream overloads, `core/cuda_raii.h` for `Event` overloads) or annotate irreducible barriers with `// perf-lint-ok: <reason>`.
- `pdl-missing-wait`: `pdl_launch(kernel, ..., enable_pdl)` where `enable_pdl` is not literal `false`/`0` and the target `__global__` kernel (including transitive `__device__` helpers) never calls `pdl_wait()`, `pdl_wait_fenced()`, or `griddepcontrol.wait` — prevents `sm_90`/`sm_120` PDL read-before-write races.
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside `blas.cpp`.
- `hot-getenv`: uncached `std::getenv()` in kernel/model hot paths.
- `unbounded-pin`: `Pinned` / `cudaHostRegister` without a nearby `host_mem_available_bytes()` check.
- `silent-fusion-bypass` / `branch-fusion-fallback`: DiT fusion gates (`branch[i].empty()`, `can_swiglu`, `can_fuse_*`, `can_chunk_qkv`) missing telemetry or still bypassing fusions.
- `magic-eviction-heuristic` / `per-encode-eviction`: hardcoded frame thresholds (e.g. `guide_frames > 80`) and per-encode codec evictions (`codecs.cpp`).
- `unguarded-optional-data`: passing `.data()` of optional request vectors (`noise_video`, `clean_audio`, etc.) to `slice_*` / `memcpy` without checking `.empty()` / `.size()`.
- `note-shadowing-perf-field`: calling `perf::state().note("<field>", ...)` with a top-level `[tela:perf]` field name (`cuda_graph`, `pdl`, `qkv_chunk`, etc.) instead of using the typed recorder or a suffixed tag (`cuda_graph_error`).
- `raw-tela-perf-log`: raw `log("[tela:perf]", ...)` or `notice("[tela:perf]...")` inside DiT / `models/common/` / `nn/` code instead of `perf::state()`.
- `hot-stack-h2d`: `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, ...)` inside hot model execution files copying from a stack scalar (`&x`), `const T&` param, `std::array`, `std::vector`, or local value `.data()` instead of a persistent pinned buffer (`model::PinnedStepStage` / `Pinned` / `PinnedUploader`), unless explicitly annotated or guarded by a `pageable_h2d` perf note.
- `hot-arena-resize`: `Arena::resize()` / `try_resize()` or sized `DeviceBuf` allocation inside hot model step/forward/tile functions (outside setup/plan/prepare/ensure/stage-orchestrator functions) that triggers hidden synchronous `cudaMalloc`/`cudaFree`.
- `silent-graph-disable` / `silent-graph-fallback`: CUDA graph disable or bypass branch inside `dit*.cpp` (or silent `graphs_enabled_ = false` without `perf::state()` reason telemetry).
- `static-device-mailbox`: mutable `__device__` global scratch arrays in `native/src/kernels/` (must come from caller-owned `Arena`/`Bump` workspace).
- `static-gpu-buffer`: function-local `static` or file-scope GPU buffer/stream/event/graph/arena/heap singletons (`DeviceBuf`, `Arena`, `Heap`, `Pinned`, `Stream`, `Event`, `Graph`) that cause cross-stream races, multi-GPU device-context corruption, or shutdown-order crashes.
- `neg-capability-dispatch`: negated capability predicates (`!supports_*`, `!can_*`, `!has_*`) used directly in dispatch branches that silently drop fast paths instead of routing through one exhaustive `pick_*_path()` enum router.
- `raw-sm-dispatch`: raw host-side `facts.cc >= ...` / `cc == ...` GPU-arch branching outside `gpu/`/`kernels/` capability routers.
- `raw-mem-get-info`: raw `cudaMemGetInfo()` calls outside canonical `core/` capacity helpers (ratcheted down to zero non-core callers).
- `ternary-bf16-shortcircuit`: `cond ? bf16_expr : fp32_expr` ternaries or short-circuit casts that silently widen or narrow BF16 math.
- `silent-skip-test-loop`: parameterized `for` test loops with `if (!supports_*(...)) continue;` that allow broken shapes to skip silently instead of asserting `expect_supported(...)`.
- `unguarded-tok-gather`: unguarded token/index gathers without explicit bounds checks before indexing device or host buffers.
- `layer-include-leak` & `model-leak-identifier`: upward `#include` violations or model-family names leaked into shared layers (`core/`, `gpu/`, `kernels/`, `lora/`, `nn/`, `plan/`, `models/common/`).
- `msvc-nested-lambda-capture`: nested generic-lambda `constexpr` captures in host code that fail on Windows MSVC / CUDA 12.8.
- `splitk-relaxed-done` & `pdl-noncoherent-ldg`: relaxed `atomicAdd` on split-K completion counters or non-coherent `__ldg()` reads of mutable inter-kernel buffers inside PDL-launched kernels.

### Annotating Justified Exceptions

Route routine cold-path downloads/barriers through `gpu::sync_download(stream)` (`core/check.h`) / `gpu::sync_download(event)` (`core/cuda_raii.h`) and refactor allocations to RAII `Arena`/`Bump`. Reserve `// perf-lint-ok: <reason>` strictly for irreducible raw barriers (e.g. VMM unmap teardown `cudaDeviceSynchronize()` or benchmark timing fences), inline on the same line or directly above it:

```cpp
gpu::sync_download(stream);  // routine cold-path host download (core/check.h; Event overload in core/cuda_raii.h)
CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: VMM unmap teardown barrier before cuMemAddressFree
```

GitHub Actions runs `python3 scripts/premerge_gate.py --step lint` (including `perf_lint.py --strict` and `style_scan.py --include-tests --strict`) automatically on every PR via `.github/workflows/ci.yml`.

---

## 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

Wraps any `tela` command with `nsys profile` (`--trace=cuda,nvtx,osrt --cuda-graph-trace=node --cuda-memory-usage=true`), prints summary tables for GPU kernels, H2D/D2H memory copy stalls, CUDA API calls, and NVTX stages, and runs an automatic **CUDA Graph & Sync Sanity Check**:

```bash
# Install Nsight Systems CLI on Debian/Ubuntu if not present
sudo apt install nsight-systems-cli

# Use an NVMe scratch dir (not RAM-backed /tmp on workstations) and a verbatim prompt from docs/calibration/canonical_scenes.md
# Profile a quick 1-step still
scripts/profile_nsys.sh -o <scratch>/tela_still -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 1 --steps 1 -o <scratch>/out.png

# Profile a video render
scripts/profile_nsys.sh -o <scratch>/tela_video -- \
  tela render --prompt @<canonical_prompt.txt> --frames 22 --steps 4 -o <scratch>/out.mp4
```

### Reading the Output

1. **`nvtx_sum`** — Wall time spent in `encode`, `dit_step`, `attention`, `linear`, and `vae_decode`. Look for unexpected gaps where `dit_step` is much larger than `attention + linear`.
2. **`cuda_gpu_kern_sum`** — Top GPU kernels by total time (`%`). Watch for naive/unfused fallback kernels (`small_gemm_bf16_kernel`, generic `quantize_act_*`) climbing into the top 10.
3. **`cuda_gpu_mem_time_sum`** — Host↔Device copy stalls (`HtoD`, `DtoH`). Unexpected large transfers point to block streaming, pageable RAM copies, or `heap_parks`.
4. **`cuda_api_sum`** — Host-side CUDA runtime API call counts and durations (`cudaGraphLaunch`, `cudaLaunchKernel`, `cudaLaunchKernelExC`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`).
5. **CUDA Graph & Sync Sanity Check** — Concise post-summary block parsed from `cuda_api_sum` CSV reporting `cudaGraphLaunch` calls, eager `cudaLaunchKernel` / `cudaLaunchKernelExC` counts, and top sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`). Automatically flags when `cudaGraphLaunch == 0` while eager kernel launches dominate or when any `cudaDeviceSynchronize` stall occurs.
6. Open `<output>.nsys-rep` in the Nsight Systems GUI to inspect GPU idle bubbles and stream concurrency visually.

### Automated SQLite Budget Gate (`scripts/check_nsys_budget.py`)

Audit any exported Nsight Systems `.sqlite` trace (default-scoped to `dit_step` NVTX ranges, with explicit `--window-start-s`/`--window-end-s` or `--skip-first-nvtx` options) for steady-state regressions:

```bash
# Enforce 0 hot cudaMalloc/cudaFree, 0 pageable H2D, 0 cudaDeviceSynchronize, 0 live graph instantiations, and active CUDA graphs
python3 scripts/check_nsys_budget.py --sqlite <scratch>/tela_video.sqlite --skip-first-nvtx 2 --strict

# Save and compare against a timing baseline (fail on >3% wall or GPU time regression)
python3 scripts/check_nsys_budget.py --sqlite <scratch>/base.sqlite --skip-first-nvtx 2 --save-baseline <scratch>/base.json --strict
python3 scripts/check_nsys_budget.py --sqlite <scratch>/after.sqlite --skip-first-nvtx 2 --baseline <scratch>/base.json --max-regress-pct 3.0 --strict
```

### Hard Kernel Concurrency & Arch Invariants

- Never share process-global mutable scratch or static GPU buffers/mailboxes across concurrent CUDA streams (`static-gpu-buffer` / `static-device-mailbox`). Pass caller-owned `Arena`/`Bump` workspace pointers instead.
- Never compute worklist slot indices via `atomicAdd` independently across multiple CTAs (single-CTA worklist or deterministic rank only), and never use relaxed `atomicAdd` on split-K completion counters (`splitk-relaxed-done`).
- Gate `ld.relaxed.gpu.global` (`pdl_load_gpu_relaxed_*`) strictly on `defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` — never emit `LDG.E.STRONG.GPU` L1-bypassing loads on `sm_86`/`sm_89` inside inner MMA loops, and never read mutable inter-kernel buffers via non-coherent `__ldg()` inside PDL-launched kernels (`pdl-noncoherent-ldg`).

---

## 4. 1-Command Nsight Compute Kernel Profiler (`scripts/profile_ncu.sh`)

Wraps any GPU binary or benchmark with a single-pass `ncu` capture (`--target-processes all --graph-profiling node --replay-mode kernel` across 21 verified roofline, pipe-utilization, occupancy, register, and warp-stall metrics) and prints a plain-English summary table:

```bash
# Use an NVMe scratch dir (not RAM-backed /tmp on workstations)
# Profile a specific kernel regex inside a benchmark or render
scripts/profile_ncu.sh -o <scratch>/ncu_gemm -k "nvfp4_gemm|lora_down" -n 10 -s 2 -- \
  ./build/test_kernels_roofline --filter nvfp4

# Profile top kernels from a short render (use a verbatim prompt from docs/calibration/canonical_scenes.md)
scripts/profile_ncu.sh -o <scratch>/ncu_still -n 20 -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 1 --steps 1 -o <scratch>/out.png
```

### Reading the Output

The summary table reports `Kernel | Time(us) | SM% | DRAM% | L2% | L1% | TC% | FMA% | XU% | LSU% | Occ% | Regs | Top-2 Stalls | Bottleneck` (`MEM-BOUND` / `COMPUTE-BOUND` / `STALL-BOUND`):

- **`MEM-BOUND`** (`max(DRAM%, L2%, L1%, LSU%) >= 60%`): DRAM/cache/LSU bandwidth saturated — delete HBM traffic by fusing producer/consumer passes or tightening cache eviction policies.
- **`COMPUTE-BOUND`** (`max(SM%, TC%, FMA%, XU%) >= 60%`): Math/Tensor Core pipe saturated — look at `TC%` vs `FMA%`/`XU%` to verify math lives on Tensor Cores rather than scalar ALU/SFU.
- **`STALL-BOUND`**: Neither memory nor compute pipes are saturated — inspect **Top-2 Stalls** (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`, `math_pipe`, `not_sel`) and `Occ%`/`Regs` to remove dependency chains, bank conflicts, or occupancy cliffs.
- If `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly != 0` for non-root users, the script stops immediately with the exact `NVreg_RestrictProfilingToAdminUsers=0` modprobe fix.

---

## 5. Static Register-Spill Gate (`scripts/check_spills.py`)

`ncu` tells you what a kernel does on the hardware you own; the spill gate tells you, at build time and on every arch in the matrix, whether ptxas moved a value through local memory. It reads three things per CUDA object and combines them:

| Lens | Source | What it answers |
|---|---|---|
| ptxas resource usage | `cuobjdump --dump-resource-usage` | `REG`, `STACK`, `SHARED`, `LOCAL` per kernel per arch |
| SASS ground truth | `cuobjdump --dump-sass` | does any instruction actually touch local memory (`STL`/`LDL`) |
| register budget | `cuobjdump --dump-elf` | the `EIATTR_MAXREG_COUNT` ptxas was held to, and `EIATTR_MAX_THREADS` of the launch block |

A row is a spill only when a value really moves: `LOCAL > 0`, or `STL/LDL > 0` in the SASS. **A non-zero `STACK` alone is not a spill.** ptxas reserves ABI stack for an out-of-line call block (`IADD3 R1, R1, -0x8` on the stack pointer, `R2UR UR4, R1`, then a `CALL.REL.NOINC`) and may never write to it — `vae::prepare_qkv_dec_quant_kernel<true>` on `sm_120` is exactly that (`STACK:8`, `0 STL`, `0 LDL`, `STACK:0` on `sm_86`). Such rows are listed under **Reserved stack frames** and stay out of `--strict-hot`; `--strict-all` still rejects them because a reserved frame that nothing uses is waste, not traffic.

### Reading `REGS/cap`

The gate annotates every spilling row with the budget it was compiled under, so `55/56` and `168/168` are self-explanatory. `REGS >= cap` (with ptxas keeping one register of slack, so `cap - 1` also counts) means the kernel is **at its register ceiling**: there is nothing left to allocate, and the spill can only be removed by shrinking live values or by widening the launch bounds, which trades occupancy for registers. A row like `40/255` had plenty of head-room, so the pressure is a scheduling/aliasing artifact rather than a hard cap.

`cap` comes from the ELF layer, which is arch-scoped: a fatbin object repeats the same `.nv.info.<mangled>` section once per embedded cubin, and a kernel can legitimately be capped differently on `sm_86` than on `sm_120`. The extra `--dump-elf` pass runs only for targets that actually spill (or for every target under `--all`), so the gate stays cheap on a clean build.

### Modes, allowlist, and fail-closed behaviour

- **Report mode.** `python3 scripts/check_spills.py build` prints the tables and exits `0`; CI runs it as `--strict-hot --baseline scripts/spills_baseline.json` (see the next section), so a new hot spill fails the build while the known set stays visible.
- **`--strict-hot`** fails on any non-baselined hot spill. **`--strict-all`** additionally fails on cold spills and on reserved stack frames, and ignores `--baseline` (it already rejects everything a baseline could excuse). **`--allow-unparsed`** downgrades "could not inspect" to a warning.
- **Cold allowlist** (`COLD_ALLOWLIST` in the script) covers one-time or weight-time kernels — calibration, Hessian/GPTQ, weight packing, RoPE tables, random fills, vendored CUB radix sort — where stack traffic is bounded by load-time work rather than per-token latency. The match is case-insensitive and also runs against mangled identifiers, because Windows toolchains ship no `c++filt`/`llvm-cxxfilt`.
- **Fail-closed.** If `--dump-resource-usage` or `--dump-sass` fails, the target is recorded as *uninspected* and `--strict-*` returns `1` instead of reading the missing dump as "no spills". The same rule makes a failed SASS dump keep a reserved frame counted as a spill (`sass_unknown`): absence of evidence is never evidence of a clean kernel.
- Use `--arch sm_120a` to audit Blackwell-only objects (`*_120a.cu`), `--json <path>` for the machine-readable report (`spills`, `frames`, `register_ceiling_count`, `max_regs`, `threads`, `at_cap`), and `--all` to print every kernel-arch entry with its `REGS/cap`.

### Baseline ratchet (`--baseline`)

`COLD_ALLOWLIST` lives in the script and can only excuse a kernel that never sits on a hot path. A hot spill that is blocked on something other than code — a register budget that is already at its `__launch_bounds__` ceiling, or a kernel this repo cannot compile for the arch that needs attention — would poison `--strict-hot` for everyone until it is fixed. `--baseline FILE` expresses that set as data instead:

```bash
python3 scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json --json build/spills.json
```

- Every spilling row is matched against the file by `(arch, source)` plus the demangled `name` **or** `mangled_stem`. `source` is the object path with the build directory and the `.cu.o`/`.cu.obj` suffix stripped, and `mangled_stem` is the mangled identifier with the anonymous-namespace TU tag removed (`_GLOBAL__N__<hash>_<line>_<file>_<hash>` changes on any edit to that translation unit). The stem is what makes the same baseline usable on a toolchain without `c++filt` — Windows runs print mangled identifiers — and across unrelated edits to the kernel's file.
- A matched row prints as `BASELINE` or `BASELINE(ceiling)` and passes. A row that is **not** in the file is new debt and fails (`FAIL(hot)`). A matched row with a larger `STL`, `LDL`, `STACK`, or `LOCAL` than the file records fails (`FAIL(regression)`), so the baseline is a floor and never a licence to get worse.
- The summary and the ceiling table only carry the new part (`N hot spill(s) (M baselined, K new, R regressed)`), so a green run still shows what is left to do instead of repeating the accepted set.
- **Fail-closed.** A missing or malformed `--baseline` exits `1`: the gate must not guess whether the spills in front of it are known.
- **Stale hints are arch-scoped.** Entries that no longer spill are printed as candidates for pruning only when this run actually scanned their arch, so a local `--arch sm_89` audit does not claim fifteen `sm_120`/`sm_120a` entries were resolved; the rest are listed as "not covered by this run".
- `--json` reports `baseline`, `baselined_count`, `new_hot_spill_count`, `regression_count`, and `baseline_stale`, and each row keeps its `baselined` flag. The file itself is filled from that report: run the gate with `--json` on the CUDA 12.8 runner, take the rows from `spills`, and drop the ones that are already at their ceiling into `entries` with `arch`, `source`, `name`, `mangled_stem`, `stl`, `ldl`, `stack`, `local`, `regs`, and `max_regs`.
- Removing an entry is the ratchet's other half: fix a kernel, delete its row, and the next run has one fewer thing it is allowed to spill.

### Triage order for a failing row

1. Look at `REGS/cap`. At the ceiling? Only fewer live values or wider launch bounds help — re-read the register budget before touching the code.
2. Not at the ceiling? The spill is usually an out-of-line call (the callee's ABI frame forces a caller-visible slot) or a value that both branches of a hot loop keep live; recomputing it after the barrier is the usual fix.
3. Confirm with `--arch` on the exact arch and with the corresponding `ncu` capture from §4 — a spill that the gate reports but `ncu` shows no local traffic on your GPU means the row is arch-specific and your card never executes that path.

---

## 6. GPU Sanitizer Sweep (`scripts/check_cuda_sanitizers.py`) & Memory Profiler (`scripts/profile_mem.py`)

### CUDA Compute-Sanitizer Sweep (`scripts/check_cuda_sanitizers.py`)

Auto-discovers every CTest `-L l0` GPU test via `ctest --show-only=json-v1`, honors exit-77 skips, passes `--fast` to `sanitizer_fast`-labeled tests, runs `compute-sanitizer --error-exitcode 1` across `memcheck`, `synccheck`, and `racecheck` by default (`--full` adds `initcheck --initcheck-address-space all` and `--leak-check full`), supports Windows `CUDA_PATH` fallback, and **fails closed (exit `1`) when `passed == 0`** so an all-skip misconfiguration can never masquerade as green:

```bash
# Auto-detects build directory or pass an explicit path
python3 scripts/check_cuda_sanitizers.py --build build
python3 scripts/check_cuda_sanitizers.py --build build --filter "linear|attn"
python3 scripts/check_cuda_sanitizers.py --build build --full
```

### Host RAM, Disk I/O & VRAM Leak Scorecard (`scripts/profile_mem.py`)

Linux `/proc` + cgroup v2 (`systemd-run -p OOMPolicy=continue`) + NVML profiler measuring wall time, peak RSS/PSS/PrivateDirty, swap, cgroup peak, major/minor page faults, disk read/write MB, syscall I/O, FDs/VMAs/threads/orphans, and baseline/peak/delta/leak GPU VRAM across repeated runs, with optional hard RAM (`--ram-cap`) and VRAM (`--vram-leave-mib` / `--vram-balloon` via `build/vram_balloon`) stress caps:

```bash
# Cold + warm repeat profile with strict 0 MiB VRAM leak and 0 MB swap gates
python3 scripts/profile_mem.py --repeat 2 --forbid-nonzero --forbid-oom --forbid-orphans \
  --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 1 -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 22 -o <scratch>/out.mp4

# Tight host-RAM + VRAM stress profile (Linux cgroup v2 + vram_balloon)
python3 scripts/profile_mem.py --ram-cap 24G --vram-leave-mib 12288 \
  --balloon-bin ./build/vram_balloon --json <scratch>/mem.json -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 22 -o <scratch>/out.mp4
```

Key flags: `--ram-cap <size>`, `--vram-leave-mib <MiB|GiB>`, `--vram-balloon <size>` (explicit MiB/GiB balloon size to pin), `--balloon-bin <path>` (helper executable path, default `./build/vram_balloon`), `--gpu-index <N>`, `--poll-ms <ms>`, `--repeat <N>`, `--timeout-s <s>`, `--json <path>`, `--quiet-cmd`, `--keep-orphans`, `--forbid-nonzero`, `--forbid-oom`, `--forbid-orphans`, plus numeric pass/fail gates `--max-{wall-s,rss-mb,pss-mb,swap-mb,major-faults,minor-faults,read-mb,write-mb,rchar-mb,wchar-mb,vram-mb,vram-delta-mb,vram-leak-mb,fds,vmas,threads,syscw}` and warm-run gates `--warm-max-{write-mb,wall-s,major-faults,read-mb,rss-mb}`.

