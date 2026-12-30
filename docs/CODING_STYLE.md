# Tela C++20 / CUDA Coding Style

**Single source of truth** for all code, architecture, and review standards across `tela` (`core/`, `text/`, `gpu/`, `plan/`, `kernels/`, `lora/`, `nn/`, `models/`, `spec/`, `serve/`, `engine/`, `apps/tela/`). Every human contributor and House agent audits against this document first.

Distilled from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls).

---

## 1. Structural Design Principles (From-Zero C++/Rust, Zero Slop)

Do not accept messy code merely because it works, and **never protect legacy code, legacy layouts, or legacy abstractions**. When designing or auditing a spec or subsystem, if redesigning the underlying logic, structs, or file footprint from zero produces a cleaner result, **rewrite from zero** instead of patching around old structure.

### 1.1 How Agents Fuck It Up vs. How To Unfuck It (Mandatory Examples)

Every builder and auditor MUST catch and reject these six recurring slop patterns on sight:

#### Pattern 1 — Callback Bags & Manual `void* self` C-Vtables (INSTANT BLOCK)
**How it gets fucked up:** Putting `>= 3` `std::function` fields (`*Ops`, `*Deps`, `*Hooks`) or a manual C-vtable (`struct Target { void* self; R (*fn)(void*, ...); }`) into a struct just to share a loop or run a CPU mock test. It turns 100 lines of direct code into 500 lines of nested lambdas and unreadable indirection.

```cpp
// BAD — 10 std::functions or void* self function pointers (Java-in-C slop)
struct StepHostOps {
    std::function<VramSnapshot()> refresh_budget;
    std::function<void()> trim_pools;
    std::function<void()> reclaim_caches;
    std::function<void(std::size_t)> evict_peer;
    // ... more lambdas wired at every call site ...
};
```

**How to unfuck it from zero:**
- **For stateful decision/retry loops (memory, VMM, reclaim, scheduling):** Use a **Sans-I/O pure-data stepper** (`obs -> cmd`). Pure CPU logic returns a small `enum`/`struct` command; the caller runs a plain 15-line `switch` that executes real CUDA/I/O directly. Zero `std::function`s, 100% CPU-fuzzable!
- **For cold control-plane seams (admin, server backend, model lifecycle):** Pass concrete struct references directly, OR use ONE tiny plain C++ `virtual` interface with 3–5 coarse methods (never `void* self`, never 15 micro-hooks).

```cpp
// GOOD (Sans-I/O stepper) — zero std::function, zero mocks, 100% CPU-testable
enum class RebudgetCmdKind : std::uint8_t { done, trim_pools, evict_peers, fail_oom };
struct RebudgetCmd {
    RebudgetCmdKind kind = RebudgetCmdKind::done;
    std::size_t reclaim_bytes = 0;
};
struct RebudgetStepper {
    RebudgetCmd advance(const vram::Snapshot& obs);  // pure CPU, zero callbacks
};

// Caller executes real CUDA directly in a boring switch:
for (RebudgetStepper stepper(request);;) {
    RebudgetCmd cmd = stepper.advance(vram::snapshot(device));
    switch (cmd.kind) {
        case RebudgetCmdKind::done:        return ok();
        case RebudgetCmdKind::trim_pools:  heap.trim(); break;
        case RebudgetCmdKind::evict_peers: evict_stages(cmd.reclaim_bytes); break;
        case RebudgetCmdKind::fail_oom:    return oom();
    }
}
```

#### Pattern 2 — `*_host` / `*_core` / `*_cuda` Fake CPU Twins (EXPLICITLY BANNED)
**How it gets fucked up:** When a module touches CUDA and we want `-L cpu` tests to compile and run without CUDA, agents mechanically split one file into two fake twins — `foo.{h,cpp}` (CUDA) and `foo_host.{h,cpp}` (CPU-only, or `*_core.*` / `*_cuda.*`) — and then invent a multi-lambda `*Ops` callback bag so the `_host` twin can "call back" into the CUDA twin. That doubles file count, creates fake `*_host` CMake targets, and manufactures callback slop.

**How to unfuck it from zero (NO `_host` twins, NO callbacks):**
1. Put pure math, planning, or state transitions in a **normal domain-named C++ file** (`input -> Plan` or `obs -> Cmd`) with **zero `<cuda_runtime.h>` and zero callbacks**. CPU tests link and test that normal file directly.
2. The GPU file calls the pure function directly and runs real CUDA on the returned plan/command. No new `*_host` / `*_core` / `*_cuda` filenames (enforced by `host_split_filename` in `scripts/style_scan.py --strict`), no callback bags.

#### Pattern 3 — Bool Soup & Parallel Dispatch Ladders (INSTANT BLOCK)
**How it gets fucked up:** Passing overlapping booleans into `pick_linear_path()`, unpacking dozens of `const bool use_* = (path == ...)` locals, or splitting capability checking (`supports_*`) and private sub-path selection (`use_*`/`prefer_*`) into divergent predicates.

**How to unfuck it from zero:** Expose **one** pure host-callable `pick_*_path()` returning a granular `enum class` (one enumerator per distinct kernel/tile variant), implement `supports_*()` as `pick_*_path() != none`, switch exhaustively (`-Werror=switch`, no `default:`) inside `launch_*()`, and assert `hit_count > 0` per `(Path, SupportedFormat)` across real production shapes & GPU profiles in CPU dispatch tests.

#### Pattern 4 — Scattered Memory Math (INSTANT BLOCK)
**How it gets fucked up:** Computing one VRAM floor in `core/capacity.cpp`, subtracting a private `2 GiB` slack in `models/h3/pipeline.cpp`, subtracting `512 MiB` in `models/seedvr2/pipeline.cpp`, and checking a separate pin cap in `core/pinned_uploader.cpp`. Fixing one place breaks three others.

**How to unfuck it from zero:** ONE pure-CPU owner (`core/capacity.{h,cpp}` + `core/admission.{h,cpp}` + `core/os.h`) defines VRAM headroom, pin-budget, and residency sizing. Every pipeline, stage handoff, and host uploader calls the exact same functions — zero private magic byte margins anywhere in `native/src/models/` or `native/src/engine/`.

#### Pattern 5 — Goodhart LOC Caps & Artificial File Fragmentation (FORBIDDEN)
**How it gets fucked up:** Adding hard LOC caps (like `<= 120 LOC` per function or blindly splitting every `> 1,000`-LOC file) forces agents to shove real logic into `*_helpers.cpp`, fat `internal.h`, or callback-bag `*Ops` structs just to game the line counter.

**How to unfuck it from zero:**
- **Hard LOC caps on files or functions are FORBIDDEN.** Clarity and cohesion beat arbitrary line counts every time.
- **Collapse rule:** If 3–5 files share the same mutable struct, pass the same 8 arguments back and forth, or exist only to dodge a line count, **collapse them into ONE cohesive file** ordered top-to-bottom: `types -> pure helpers -> phase 1 -> phase 2 -> public entry`.
- **Split rule:** Split a file ONLY when it contains genuinely independent domains or lifecycle phases that share almost no private state (e.g., `core/os/{fs,mem,proc,term}.cpp`), with zero `internal.h` bloat and zero callback glue.

#### Pattern 6 — Pointer-Identity Hacks, Dead Types & Cargo-Cult Noise
**How it gets fucked up:** Comparing pointer identity (`if (self == &state.graph_a)`), keeping write-only structs or single-value enums, or pasting `static_assert(!std::is_polymorphic_v<T>)` under every ordinary POD struct.

**How to unfuck it from zero:** Index fixed counters by `enum class` + `std::array`. Delete dead wrappers and single-value enums in the same commit. Only write `static_assert` for real ABI/kernel layout invariants (`sizeof`, `alignof`, `is_trivially_copyable_v` on GPU-uploaded PODs, tile divisibility).

---

### 1.2 Core Design Laws

1. **Code Judo first:** Before adding flags, modes, or helper layers, reframe the data or state model so whole branches, helpers, or layers disappear. Deleting complexity always beats rearranging it.
2. **Cohesive Files Over Mechanical Splits (Zero Hard LOC Caps):** Treat `~1,000` LOC (`.h/.cpp`) / `~1,500` LOC (`.cu/.cuh`) as an advisory prompt (`large_files` in `scripts/style_scan.py`, never failing `--strict` CI), NEVER a mechanical knife. **Split when a file holds multiple independent domains or lifecycle phases sharing almost no state. Keep one file (or collapse back into one) when splitting forces a fat `internal.h`, chops one linear forward pass across tabs, or breaks NVCC inlining.** Never drag a private `.cpp`-local class into an `internal.h` just to split its methods across files.

   | Case | Decision | Why |
   | :--- | :--- | :--- |
   | `core/os.h` + `core/os/{mem,proc,term,fs}.cpp` | **Split** | 4 unrelated OS domains sharing near-zero state; each subfile implements pure functions from `core/os.h` with zero `internal.h`. |
   | `serve/http.h` + `serve/{http,router,jobs,videos,images}.cpp` | **Split** | Independent concerns (HTTP transport, routing, job queue, endpoints) with a narrow seam. |
   | `models/h3/pipeline.cpp` + `pipeline/{encode,inpaint}.cpp` | **Split (pure phases only)** | `encode.cpp` and `inpaint.cpp` are pure free functions (`EncodeContext`, `CanvasState`); keep `H3Pipeline` private in one `pipeline.cpp` with zero classes in `internal.h`. |
   | `models/h3/dit.cpp`, `models/h3/video_vae.cpp` | **Keep one file** | One cohesive neural architecture; reading the forward pass top-to-bottom beats tab-jumping through artificial `dit_block.cpp` / `dit_helpers.cpp`. |
   | `kernels/attn/dense.cu`, `kernels/linear/int8.cu` | **Keep one file** | Tightly coupled PTX/CUDA `__device__` helpers + kernels; cross-TU splits break inlining and risk register spills. |

   - **4-File Folder Graduation Rule:** When a component root (`native/src/<comp>/`, `native/src/kernels/<cat>/`, `native/src/models/<dir>/` — max 1 subfolder level, `>= 10` files) accumulates `>= 4` implementation files (`.cpp`/`.cu`, excluding mandatory arch splits `*_120a.cu`) sharing a first `_` token (counting `<prefix>.{cpp,cu}` + `<prefix>_*.{cpp,cu}`), graduate them into ONE `<prefix>/` subfolder with zero-stutter leaves (`dispatch.cu`, `run.cpp` — never `<dir>/<dir>.{cu,cpp,h}`), keeping the public `.h` at the parent root (`core/os.h` + `core/os/*.cpp` pattern). Keep sibling subfolders on a single orthogonal axis.
3. **Zero scattered special-case `if`s, Single-Router Dispatch Law, and honest enums vs. bools:** Never bolt ad-hoc conditionals, multi-boolean flag soup, or feature-specific checks onto unrelated flows. Push policy into one typed plan/policy struct, state machine, or dedicated module. Use `enum class` for 3+ mutually exclusive states (`WeightAction`, `CodecAction`, `DeleteResult`) where booleans allow impossible combinations — never wrap a plain 2-state yes/no (`bool reopen_plan`, `bool reset_cache`) in a ceremony `enum class`. **Single-Router Dispatch Law:** never split capability checking (`supports_*`) and private sub-path selection (`use_*`/`prefer_*`) into separate boolean predicates — expose **one** pure host-callable `pick_*_path()` returning a granular `enum class`, implement `supports_*()` as `pick_*_path() != none`, switch exhaustively (`-Werror=switch`, no `default:`) inside `launch_*()`, and assert `hit_count > 0` per `(Path, SupportedFormat)` across real production shapes & GPU profiles in CPU dispatch tests.
4. **Direct, boring code & the 3-Question Wrapper Bar:** Reject brittle "magic" abstractions, `utils/` dumps, and pass-through wrappers. A wrapper earns its place **only** if it:
   - Enforces a resource lifetime or invariant via RAII (`DeviceBuf`, `PinnedUploader`, `Bump`, `Ring::Guard`);
   - Isolates a hard OS / ABI / compiler boundary (`core/os.h`, `extern "C"`, NVCC-free `.h` over `.cu`); or
   - Collapses duplicated error-prone invariants into one verified primitive (`ptx::rescale_o16`).
   - **Kill on sight:** 1-line pass-through forwarders, speculative virtual hierarchies (`IHeadAdapter` / `Manager` / `Factory`) for 2–3 closed variants (use `enum class` + value `struct` + exhaustive `switch`), and splitting a linear 40-line `validate -> plan -> launch` path into single-caller methods.
5. **Explicit typed boundaries & zero hidden `this` state smuggling:** Eliminate unnecessary `std::optional` (keep `std::optional` for genuinely nullable lookups/overrides like `get(id)` or optional config overrides; avoid it when a clear default or enum removes branching), type-punning casts (`void*`, `reinterpret_cast`, `const_cast` boundary hacks — OS/C-ABI handles like `dlopen`/`GetProcAddress`, `uintptr_t` address keys, and safe width promotions like `std::size_t(rows)` are fine), loosely-shaped parameter bags, and silent fallbacks that mask unclear invariants. Never stash temporary stack pointers on `this` for callbacks to read secretly — pass a plain typed context struct (`EncodeContext`).
6. **Canonical layer & helper reuse (Rule of Two):** Keep logic in the layer that owns the concept; never leak feature logic into shared paths. Never copy-paste CUDA or host primitives (`block_reduce`, `carve_layer`, `multiply_gate`, `from_f32`, `pcg32`) across files — put ONE verified copy in its canonical owner (`kernels/common/`, `core/`, `models/common/`).
7. **Atomic plan-then-commit updates & convergent mutators:** Never mutate live engine/pipeline state across a sequence of fallible calls patched with hand-rolled `catch (...)` rollback. Build a typed plan (`ConfigurePlan`), load only newly built/rebuilt deltas into a local staging struct, and commit inside a `noexcept` commit step (`std::swap`/move) so unchanged move-only GPU weights survive without duplication. Exception: a full same-GPU checkpoint swap releases old VRAM first (leaving `is_ready_ = false` cleanly on failure) rather than holding 2× checkpoint VRAM at once. Memory and residency mutators must be **bidirectional and convergent** (`Heap::pin_host_tail(from_bytes)`, `set_vram_budget(bytes)`), handling grow, shrink, and reset cleanly — never one-way `shrink_X()` mutators.
8. **Physical hardware guards over hardcoded policy cliffs:** Distinguish hard silicon/ISA/ABI constraints (SM compute capability `cc >= 89` for FP8, `cc >= 90` for PDL, `cuda_runtime >= 12040` for L2 hints, physical VRAM/RAM headroom, fixed-array bounds) from brittle arbitrary policy caps (e.g. `ram <= 48 GiB -> min(16 GiB, 35%)`, `vram >= 30 GiB`, stacked static safety margins, or hardcoded frame-count cliffs). Derive sizing, residency, and eviction choices from measured physical headroom (`HostCapacity` / `Ledger` / `gpu::Facts`) and explicit model/stage descriptors.

---

## 2. Architecture & Layer Boundaries

**Acyclic layer dependency graph (`native/src/`):**

```text
core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> apps/tela/
  |         |                  ^               |                     |           ^
  +-> text/ -------------------+               +-> spec/ -> serve/ --+-----------+
  +-> plan/ -------------------+ (via models/common; text/, spec/, serve/ are pure-host, zero CUDA)
  +-> gpu/ --------------------+
```

- **Strict layer boundaries:**
  1. `core/` — OS (`os.h` + `os/`), GPU RAII (`cuda_raii.h`, `pinned_uploader.{h,cpp}`), `Arena`, `Bump`, `Heap`, `Ring`, `Safetensors`, `capacity.{h,cpp}`, `admission.{h,cpp}` (`Ledger`), `Perf`. Zero ML or tensor concepts.
  2. `text/` — Layer 1 pure-host text subsystem (`tela_text`: `EncodePool`, ByteLevel BPE, SentencePiece BPE, JSON/legacy tokenizer loaders). Zero CUDA; links only `tela_os_host` + `tela_seppia_text` + `tela_utf8proc`, above `core/os`, below `models/`.
  3. `kernels/` — Hand-tuned CUDA/PTX primitives (`common/`, `linear/`, `flash/`, `attn/`, `norm/`, `conv/`, `moe/`, `rope/`). Never includes `nn/` or `models/`.
  4. `lora/` — LoRA factor math and `:branch` fusion kernels. Never hardcodes model dimensions.
  5. `nn/` — Model-agnostic PyTorch-style building blocks. **One primitive per file pair** (`tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `flash.h`) — never dump primitives into a kitchen-sink `nn.cpp`. Keep headers NVCC-free and zero-`virtual`.
  6. `models/` (**Rule of Two:** code used by 1 model lives inside `models/<family>/`; once 2+ models need it, promote it to `models/common/` or a shared encoder folder `models/<encoder>/`):
     - `models/common/` — Shared, 100% model-agnostic runtime (`graph`, `sampler`, `quantize`, `hessian`, `fit`, `tile`, `resample`). **Never** includes `models/<family>/` and **never** uses `#ifdef TELA_HAS_CUDA` / `#ifdef SEPPIA_HAS_CUDA` dual-mode headers.
     - `models/<encoder>/` — Shared encoders reused across families (e.g., `models/qwen3vl/` with `Config::load(const Safetensors&)` deriving layer counts, dims, and prefixes directly from the checkpoint).
     - `models/<family>/` — **One self-contained folder per model family, one file (or zero-stutter subfolder) per component** (`models/h3/{config,pipeline,options,prompt_format,layout,dit,dwd_head,video_vae,image_vae,audio_vae,refmod,refmod_build}`). Family-specific `.cu`/`.cuh` kernels live inside `models/<family>/kernels/`.
  7. `spec/` & `serve/` — Pure-host render specification (`spec/`) and HTTP/SSE server library (`serve/`: `tela_serve_host` over byte-identical vendored `tela_seppia_serve`). Zero `<cuda*.h>`, zero `kernels/`, `lora/`, `nn/`, `models/<family>/`, or `apps/` includes; sits above `core/` / `models/common/` / `engine/` and below `apps/tela/`.
  8. `engine/` — Family-agnostic runtime facade: `pipeline.h` (`Family`, `Pipeline`, `ModelSpec`), `options.{h,cpp}` (`engine::Options` base + flat config structs), `c_api.cpp`, `media.{h,cpp}`, `inpaint.{h,cpp}`, `banner.{h,cpp}`. **Only `engine/registry.cpp` includes `models/<family>/` headers.** **Zero `argc`/`argv` parsing anywhere in `native/src/`.**
  9. `apps/tela/` — Thin CLI & warm HTTP server, **one file per subcommand** (`main.cpp`, `render.cpp`, `decode.cpp`, `quantize.cpp`, `refmod.cpp`, `pull.{h,cpp}`, `serve.{h,cpp}`, `doctor.h`, `preview.{h,cpp}`, `output_name.h`, `cli.h`). Zero `models/<family>/` includes; passes plain value structs or C ABI options into `engine/`.
- **Single source of truth for model definitions — zero hardcoded dimensions:**
  - Every model family owns ONE config header (`models/<family>/config.h`) or `Config::load(const Safetensors&)` probe as its single source of truth for layer counts, dims, heads, channels, and defaults.
  - Family options live in `models/<family>/options.{h,cpp}` extending `engine::Options` via `extra`; prompt templates live in `models/<family>/prompt_format.{h,cpp}` calling `Tokenizer::special_id()`.
  - Shared layers (`core/`, `gpu/`, `text/`, `kernels/`, `nn/`, `lora/`, `plan/`, `models/common/`, `spec/`, `serve/`, `engine/`, `apps/tela/`) NEVER hardcode model dimensions or magic byte literals — pass dims via value structs or explicit parameters, query `ModelSpec`, and derive byte budgets from `Placer` / `nn::Ctx::measure()` / `Slots`.
- **Explicit per-model CMake targets:** List sources explicitly for `tela_nn`, `tela_common`, and each model target — zero `GLOB_RECURSE` on `models/`. Keep standalone `tela_w4a4` isolated.
- **Move-only RAII, `nn::Ctx`, convergent mutators & single-source planning:**
  - Every GPU/host resource (`gpu::Stream`, `gpu::Event`, `gpu::DeviceGuard`, `Ring::Guard`, `Ring::DualGuard`, `Heap`, `Arena`, `Pinned`) is move-only (`= delete` copy) with `noexcept` teardown. Use `Ring::lease_pair(p0, p1)` (`DualGuard`) whenever two ring pieces are live simultaneously so teardown and partial-failure rollback stay FIFO.
  - Size every scratch arena through `nn::Ctx::measure()` and execute through `nn::Ctx::over(ptr, bytes, stream)` with scoped `c.scope()` lifetimes. Never pass a fake 0-byte `Ctx::over(ptr, 0, stream)` or keep legacy raw scratch structs alongside it.
  - Route every stage's VRAM budget and residency selection through model-agnostic `core/capacity.{h,cpp}` (`vram::usable_bytes()`, `vram::fit_resident()`, `vram::pick()`).
  - Every shape/topology/precision knob (`device`, `rows`, `qkv_chunk`, `head_groups`, `swiglu_chunk`, precision) MUST be a member of both `WarmShapeKey` and `GraphKey`; live binding addresses (`buffer pointers`, `stream`, `weights_hash`) MUST be members of `GraphKey`, and any residency/shape transition must clear `graph_cache`.

### Porting a New Model Family — Unified Memory & Multi-Request Contract

Every model family pipeline in `models/<family>/` must obey four non-negotiable residency invariants:
1. **Zero persistent phase scratch across requests:** Share the pipeline `Arena` or release transient activation/conditioning scratch at stage exit via `ScopeGuard` so idle VRAM holds only retained weights.
2. **One unified phase-transition eviction seam:** Route every stage handoff through one budget-checked helper that evicts all competing stages against the full incoming footprint (`resident_heap + ring_arena + workspace`, including `resident_blocks == 0`) with zero duplicated magic slack constants.
3. **Mandatory `rebudget()` on DiT restore/unpark:** Never blindly remap stale `resident_blocks_` on restore; re-evaluate `vram::usable_bytes()` + `vram::pick_ring_plan()` against live VRAM and peer residency.
4. **Mandatory tight-budget multi-request serve test:** Ship an L0 regression test running 2+ consecutive `Pipeline::render()` requests under a tight `--vram-budget` simulating a 12 GB GPU across resident, parked, and `resident_blocks == 0` streamed paths.

---

## 3. Structs, Headers & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`gpu::Facts`, `Slot`, `DenseGemm`, `Bump`) over class hierarchies. Zero virtual dispatch or RTTI on inference paths.
- **Keep `.h` and `.cpp` NVCC-free.** Put host interfaces/code in `.h`/`.cpp` (compiled by `g++`/`clang++`/`cl`; CUDA Toolkit C headers like `<cuda_runtime_api.h>` and `<cuda_bf16.h>` are allowed where GPU runtime is owned, but zero `__device__`, `__global__`, `<<<>>>`, or PTX) and device/PTX templates strictly in `.cu`/`.cuh`. Never place `#ifdef TELA_HAS_CUDA` / `#ifdef SEPPIA_HAS_CUDA` dual-mode guards in shared headers (`spec/`, `models/common/`, `serve/`, `text/`, `plan/`).
- **Windows MSVC `/W4` and CUDA 12.8 portability.** Keep designated initializers in strict declaration order, avoid unused parameters, use explicit `int` and `std::size_t` conversions without narrowing, avoid Windows macro collisions (`min`, `max`, `near`, `far`), and never capture `constexpr` locals inside nested generic lambdas (`msvc-nested-lambda-capture` enforced by `scripts/perf_lint.py`).
- **Explicit bounds everywhere.** Every arena, ring, cache, and loop carries an explicit byte or count bound (`Bump::limit`, `slot_bytes`, `k_max_*`). Zero unbounded host or VRAM allocations inside render loops.
- **Cohesive functions (no hard LOC cap).** Split by execution phase (`validate -> plan -> launch`) when phases are distinct, never into arbitrary one-line wrappers or callback bags just to shrink line count.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, grids, and precision at runtime from `gpu::Facts` (`cc`, `sms`, `l2`, `smem`, `vram`, `has_fp8`, `has_fp4`) — never `#ifdef` or `if (sms >= 100)` / `if (cc == 89)` GPU-model branches in host code. `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890` is allowed **only** inside low-level `.cu`/`.cuh` PTX/intrinsic leaves (always guard with `defined(__CUDA_ARCH__)`).

```cpp
// BAD: speculative virtual hierarchy + 1-line pass-through forwarder
struct IHeadAdapter { virtual ~IHeadAdapter() = default; virtual void apply(float* o) = 0; };
struct AdapterManager { std::unique_ptr<IHeadAdapter> head; };
__device__ void rescale_o16(uint32_t (&o)[4], float s) { ptx::rescale_o16(o, s); }

// GOOD: flat value struct + exhaustive switch + RAII lifetime wrapper + direct primitive
enum class HeadKind { standard, pdd, dwd };
struct StepHead { HeadKind kind; const void* weights; int pdd_steps; };

void launch_head(const StepHead& h, DeviceBuf& scratch, cudaStream_t s) {
  switch (h.kind) {
    case HeadKind::standard: launch_linear(h.weights, scratch.ptr(), s); break;
    case HeadKind::pdd:      launch_pdd(h.weights, h.pdd_steps, scratch.ptr(), s); break;
    case HeadKind::dwd:      launch_dwd(h.weights, scratch.ptr(), s); break;
  }
}
```

---

## 4. Naming, Types & Units (Zero Stutter)

- **Folder = Namespace Law (`native/src/<dir>/` = `tela::<dir>`):** Every folder owns ONE matching namespace (`native/src/core/` → `tela::core` / `tela::os`, `native/src/gpu/` → `tela::gpu`, `native/src/text/` → `tela::text`, `native/src/spec/` → `tela::spec`, `native/src/serve/` → `tela::serve`, `native/src/engine/` → `tela::engine`, `native/src/models/<family>/` → `tela::<family>`). Never split singular vs plural or leave nested stutter namespaces.
- **Namespace = noun, function = 1–2 word canonical verb.** Never repeat the module or type name, never use vague verbs (`put`, `place`, `do_work`, `execute`, `attempt`, `process_result`), and never write opaque booleans (`fast_lagged`).
- **Canonical Verb Table (One Locked Verb Per Operation — Zero Ad-Hoc Synonyms):**

  | Category | Canonical Verb | Use For | Banned Synonyms |
  | :--- | :--- | :--- | :--- |
  | **Inspect (pure)** | `probe` | Inspect hardware, file, or checkpoint metadata | `inspect`, `detect`, `discover`, `query_hw` |
  | | `parse` | Decode text/JSON/Safetensors/CLI into typed struct | `decode_cfg`, `read_json`, `extract` |
  | | `pick` | Pure router returning an `enum class` path | `select`, `choose`, `resolve_path`, `decide` |
  | | `plan` | Pure Sans-I/O computation (`Input -> Plan`) | `compute_plan`, `build_plan`, `decide` |
  | | `format` | Render typed struct to string/JSON/table | `stringify`, `to_pretty`, `render_str` |
  | **Lifecycle** | `init` / `reset` / `close` | Initialize state / clear for reuse / tear down | `setup`, `teardown`, `destroy`, `shutdown_all` |
  | | `load` / `upload` | Disk→CPU / CPU→GPU transfer | `fetch`, `hydrate`, `materialize`, `ingest` |
  | | `start` / `stop` / `resume` / `cancel` | Begin phase/loop, halt cleanly, unpause, abort in-flight | `begin`, `enter`, `mark_stopped`, `terminate`, `abort_if_*` |
  | **State & sync** | noun getter / `set` | Cheap accessor (`phase()`, `in_flight()`) / direct mutation | `current_*`, `mark_*`, `update_*`, `fetch_*` |
  | | `try_*` | Non-blocking or fallible attempt (`bool` / `optional` / `Pin`) | `attempt_*`, `maybe_*` |
  | | `wait_*` / `sync` | Block host thread until condition / drain GPU stream or event | `await_*`, `block_until`, `flush_wait` |
  | | `on_*` | Lifecycle or event hook (`on_disconnect`) | `handle_event_*` |
  | **Memory** | `admit` / `commit` / `rollback` | Reserve budget / atomic `noexcept` swap / undo staged deltas | `acquire_budget`, `apply_staged`, `revert` |
  | | `pack` / `copy` | Arrange layout/pages / duplicate slot state | `place`, `put`, `clone_slot`, `dup` |
  | | `evict` / `reclaim` / `trim` | Drop cached entry / free VRAM to floor / shrink pool | `purge`, `prune_mem`, `shrink_free`, `release_vram` |
  | **Inference / GPU** | `emit` / `launch` | Record work into stream or CUDA graph / invoke `__global__` kernel | `dispatch_kernel`, `invoke_gpu`, `enqueue_op` |

- **Avoid `std::` / C collisions.** Keep 1-word verbs as methods (`heap.trim()`, `ring.acquire()`) or sub-namespace-qualified calls (`lora::fold()`, `geometry::fit_mp()`). Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols always keep the flat prefix (`tela_*`).
- **Units last, descending significance (`TIGER_STYLE`).** Attach `_bytes`, `_ms`, `_rows`, `_elems`, `_mb` when units are non-obvious, qualifiers last (`vram_bytes_max`, `step_ms`, `slot_stride_bytes`, `workspace_bytes`).
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions and loop indices (`rows`, `cols`, `heads`, `step`); promote to `std::size_t` before multiplying for byte offsets (`std::size_t(rows) * cols * sizeof(T)`) to prevent 32-bit overflow.
- **Casing:** `PascalCase` types/enums/aliases, `snake_case` functions/variables/enum values, `member_` trailing underscore for private fields, `k_snake_case` for `constexpr` constants, `is_`/`has_` for booleans, `supports_*` for capability predicates.
- **Single-Word Sibling Law:** Inside `native/src/models/<family>/`, the main entry carries the family/pipeline role (`<family>.{h,cpp}` or `pipeline.{h,cpp}`); every sibling file drops the folder prefix and stays a crisp single word (`load.cpp`, `forward.cpp`, `probe.{h,cpp}`, `prompt.{h,cpp}`, `names.{h,cpp}`, `vae.{h,cpp}`, `dit.{h,cpp}`; and `reactor.{h,cpp}`, `history.{h,cpp}` in `native/src/serve/`). **Never create new `*_host`, `*_core`, or `*_cuda` split files.** Compound `foo_bar.{h,cpp}` is permitted only for distinct sub-model prefixes within a multi-submodel family (`dit_weights.cpp`, `video_vae.{h,cpp}`, `audio_vae.{h,cpp}`) or until a subsystem reaches §1.2 4-file folder graduation into a zero-stutter subfolder.
- **Host Variable Discipline (Review Rule):**
  - **Spell out host locals:** Outside tight `for` loop indices (`i, j, k`), `ctx` for `nn::Ctx`, and standard math/CUDA tensor+PTX coords inside `.cu`/`.cuh` (`m, n, k, q, v, d, b, t, h, r, c, l, s, p, x, y, w, pi, tid, wid, bid, lane, cta, warp`), ban truncated or vowel-stripped host identifiers (`hdrs`, `req`, `res`, `cfg`, `di`, `si`, `sid`, `cnt`, `p_cnts`, `src_t`, `dst_t`, `n_dec`, `rem_gen`, `rem_ctx`). Spell them out (`headers`, `request`, `response`, `config`, `slot_id`, `frame_count`, `active_slots`, `remaining_steps`).
  - **No meaningless suffixes:** Never append `_result`, `_data`, or `_payload` when the domain noun is clear (`const auto plan = vram::pick(...)`, not `plan_result`; `const auto meta = safetensors::read_meta(...)`, not `meta_data`).
  - **IDs vs objects & maps by key:** Suffix ID vectors with `_ids` (`slot_ids`, `token_ids`); name maps `<value>_by_<key>` (`model_by_id`, `job_by_request_id`) so lookups never read like arrays.
- **Java-Enterprise & Callback-Bag Ban (`java_slop_name` + `callback_bag_struct` enforced by `scripts/style_scan.py --strict`):** Never name C++ types, enums, or `using` aliases with enterprise filler (`*Manager`, `*Controller`, `*Coercer`, `*Policy`, `*PolicyConfig`, `*Engine`, `*Base`, `*Desc`, `*Machine`, `*Tx`, `*Factory`, `*Service`, `*Provider`, `*Lease`, `*Registry`, `*Handler`, `*Strategy`, `*Tracker`, `*Subscriber`, `*Bank`, `*BankSnapshot`, `*Banks`; bare `Engine` is allowed by the prefix rule and `JAVA_SLOP_NAME_ALLOWLIST` stays empty). **Ban new callback-bag structs (`>= 3` `std::function` fields OR `void* self` + function pointers).** Put the subsystem in the namespace and enforce **1 Clean Postfix = 1 Exact C++20 Category**:

| C++20 Category | Locked Postfix | Canonical Examples |
| :--- | :--- | :--- |
| Behavioral `enum class` | `*Mode` | `HttpMode`, `SpecMode`, `MetadataMode`, `CfgMode` |
| Plain tuning / feature-flag struct | `*Config` (NEVER `*Cfg`) | `TailConfig`, `ServeOptionConfig`, `LaunchConfig` |
| CUDA kernel-launch / device POD | `*Args` | `StepLaunchArgs`, `TileArgs` |
| Static memory / plane layout POD | `*Spec` / `*Offsets` | `ModelSpec`, `TileSpec`, `WindowSpec` |
| Single callback alias (NOT a bag!) | `*Fn` | `ModelLoaderFn`, `MakeRuntimeFn`, `WatchFn` |
| RAII refcount / buffer pin | `*Pin` | `ModelPin`, `SlotPin` |
| Stateful class / container | bare noun | `ProgressBands`, `QkvStats`, `Int8GemmCore`, `GraphCache` |
| 0-byte static-method-only class | delete type, use free functions | `vram::pick()`, `lora::fold()` |

- **Symmetric Sibling Postfix Rule:** Sibling types representing the same role across formats or backends MUST share the same postfix (`GgufMeta` + `JsonMeta`, never `PrimaryGguf` + `JsonFile`). Prefer an illegal-state-free `std::variant<A, B>` over an optional-field bag:

```cpp
// BAD — Java-style optional bag; allows impossible half-empty states & swallows errors
struct CheckpointProbe {
    fs::path resolved;
    ContainerKind kind;
    std::optional<nlohmann::json> meta;
    std::string error;
};

// STILL BAD — right shape (variant), wrong sibling naming: PrimaryGguf vs JsonFile hide that both are metadata
using Meta = std::variant<PrimaryGguf, JsonFile>;

// GOOD — symmetric sibling postfixes + illegal states unrepresentable (throws on corruption)
using Meta = std::variant<GgufMeta, JsonMeta>;
```

| Avoid (Java-Enterprise Filler) | Prefer (Blunt `tela` C++20) |
| :--- | :--- |
| `HttpPolicy`, `SpecPolicy` | `engine::HttpMode`, `cli::SpecMode` |
| `TailPolicy`, `ServeOptionPolicy` | `spectral::TailConfig`, `cli::ServeOptionConfig` |
| `TileDesc`, `WindowDesc` | `moe::TileSpec`, `dwd::WindowSpec` |
| `ProgressBandTracker`, `QkvStatsBank`, `GemmBase` | `engine::ProgressBands`, `h3::QkvStats`, `Int8GemmCore` |
| `ResidencyManager`, `StreamChannelRouter`, `CacheRegistry` | `vram::pick()`, `text::Channels`, `serve::Caches` |
| `DmaLease`, `DiskTx`, `FaultOutcome` | `cuda::DmaSlot`, `core::DiskWrite`, `fault::Kind` |

### Model Pipeline Verbs

Keep lifecycle and execution entry points uniform across every model family (`h3`, `qwen3vl`, `seedvr2`, `relayvsr`, `ideogram4`, future families). Use the namespace or class for the noun and one verb for the action; overload on distinct parameter types instead of adding `_tokens`, `_multimodal`, `_host`, `_sheet`, or `_guide` suffixes.

| Role | Namespace / Class | Canonical Verbs | Contract |
| --- | --- | --- | --- |
| **Diffusion / DiT** | `models/<family>/dit.h` (`<family>::`) | `load`, `prepare`, `evaluate`, `render` | `load` weights; `prepare` scratch & layouts; `evaluate` one denoise step; `render` full sampling loop. |
| **Text / VLM Encoder** | `models/<encoder>/` (`text_encoder::`) | `open`, `load`, `encode` | `open` lazy handle + tokenizer; `load` eager host weights; overloaded `encode(...)` across input shapes. |
| **Codecs / VAEs** | `vae::Encoder`, `vae::Decoder`, `vae::ImageDecoder`, `audio_vae::*`, `SolH3DWDHead` | `load`, `encode`, `decode` | Static `T::load(...)` returns `std::unique_ptr<T>`; overloaded `encode(...)` / `decode(...)` on distinct input types. |
| **Layers** | `nn::` | `forward` (`operator()`) | Stateless layer compute over `nn::Ctx` (`RmsNorm`, `LayerNorm`, `Linear`, `Mlp`). |

### Model Folder & File Layout

Every folder under `native/src/models/` follows one zero-stutter file layout:

- **Entry header carries the component name:** Shared encoders and VAEs keep the folder name on their public entry pair, such as `models/qwen3vl/qwen3vl.h` or `models/wan_vae/wan_vae.h`. That keeps `#include "models/<name>/<name>.h"` unambiguous across include lists, build logs, and IDE tabs. Full generative pipelines use uniform `pipeline.h`, `config.h`, and `options.h` entry points instead.
- **Sibling files drop the folder name:** The folder already carries the namespace. Name sibling files `weights.cpp`, `tokens.{h,cpp}`, `encode.cpp`, and `kernels/ops.{h,cu}` — never `qwen3vl_weights.cpp` or `qwen3vl_kernels.cu`.
- **Sub-component prefixes stay only for distinct sub-models:** Keep prefixes such as `dit_weights.cpp`, `vae_weights.cpp`, or `audio_vae_weights.cpp` when one family folder holds multiple sub-models. Never smash unrelated files together or cross host `.cpp` and CUDA `.cu` CMake target boundaries just to force fewer files.

| Role | Full Model Family (`models/<family>/`) | Shared Component (`models/<component>/`) |
| --- | --- | --- |
| **Public entry** | `config.h`, `options.{h,cpp}`, `pipeline.{h,cpp}` | `<component>.h`, `<component>.cpp` |
| **Backbone & weights** | `dit.{h,cpp}`, `dit_weights.cpp` | `weights.cpp` |
| **Optional sub-models & helpers** | `vae.{h,cpp}`, `vae_weights.cpp`, `names.{h,cpp}` | `tokens.{h,cpp}`, `encode.cpp` |
| **Family-local CUDA kernels** | `kernels/ops.{h,cu}` | `kernels/ops.{h,cu}` |

**Creating a new model checklist:**

1. **Create the folder with canonical filenames:** Use `models/<family>/` for a generative pipeline or `models/<component>/` for a shared encoder or VAE, dropping folder-name prefixes on sibling files.
2. **Reuse `core/capacity.{h,cpp}` and `models/common/` primitives:** Build on shared `core/capacity.{h,cpp}` (`vram::*`), `graph`, `sampler`, `fit`, `tile`, `hessian`, and `quantize` primitives instead of duplicating runtime code.
3. **Register `engine::Family` cleanly:** Wire the new family only in `engine/registry.cpp`, with zero model-specific branches in `core/`, `engine/`, `lora/`, `serve/`, or `apps/tela/`.
4. **Wire explicit CMake targets:** List NVCC-free `.cpp` files and CUDA `.cu` files explicitly in `native/CMakeLists.txt` with zero `GLOB_RECURSE`.
5. **Add tests and run the gate:** Add CPU unit tests and L0 GPU oracle tests under `native/tests/`, then verify with `python3 scripts/premerge_gate.py --build build --mode gpu`.

---

## 5. CUDA & Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `Heap`, `Arena`, `Bump`, `Pinned`, `Ring`, or local RAII descriptor guards (`linear::Descs`) with deleted copy and explicit move. No paired raw `cudaMalloc` / `cudaFree`.
- **Zero stalls or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, or uncached `cublasLtMatmulAlgoGetHeuristic` per block or per step. Pass non-owning views (`std::span<const T>`, raw pointers + counts).
- **Cache cuBLASLt plans** keyed by `{m, n, k, dtype, bias, batches}` in `kernels/linear/blas.cpp` (`O(1)` hot-path lookup).
- **Check every CUDA call and kernel launch.** Wrap CUDA APIs in `CUDA_CHECK(...)` (`core/check.h`, throws `std::runtime_error` with `format_oom` on OOM) and cuBLASLt in `check_blas(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())` — async, zero sync, immediate launch validation. Never swallow `cudaGetLastError()`.
- **Semantic cold-path helpers over inline pragmas.** `scripts/perf_lint.py --strict` scans `native/src/` and `native/apps/` with zero file-level exemptions. Never sprinkle `// perf-lint-ok:` in hot model/kernel/plan/LoRA files for routine cold paths — route through `core/check.h` (`gpu::sync_download`, `gpu::sync_setup`, `gpu::sync_diagnostic`, `gpu::drain_teardown`), `Arena`+`Bump`, and `tela::try_pin(bytes)`. Reserve `// perf-lint-ok: <reason>` strictly for genuinely irreducible raw barriers (`cudaDeviceSynchronize()` in VMM unmap teardown `core/heap.cpp` or benchmark timing fences in `native/apps/bench/`).
- **Zero silent fallbacks — emit `[tela:perf]` once.** Every degraded path (VRAM staging skip, precision fallback, cuBLASLt fallback) must emit one structured `[tela:perf]` line latched per render (`bool`) or process (`std::call_once`).
- **Pack scratch with `Arena` + `Bump`, not raw `cudaMalloc` lists.**
- **Device kernel hygiene & zero hot spills:** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>`, vectorize loads (`float4`, `uint4`), never use STL containers/allocators on device (`<cstdint>`, `<cmath>`, `<cassert>`, `memcpy` are fine), and verify `python3 scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json` reports `0` hot register spills across all target arches (`sm_86`/`sm_89`/`sm_120`/`sm_120a`). Do not merge distinct hot `__global__` kernels with different tile shapes, `launch_bounds`, or L2 schedules into unreadable `if constexpr` mega-templates.

---

## 6. Safety, Assertions, Concurrency & Tests

- **Three-tier assertions (strict on host, zero overhead in release kernels):**
  1. **Compile-time (`static_assert`):** Real ABI/kernel layout invariants (`sizeof`, `alignof`, `is_trivially_copyable_v` on GPU-uploaded PODs, tile divisibility, warp counts). Never paste cargo-cult `!std::is_polymorphic_v<T>` on ordinary host structs.
  2. **Host boundaries (always on, throw `std::runtime_error`):** Check non-null pointers, positive dims, alignment, and non-overlapping workspaces (when `__restrict__` requires disjointness) *before* kernel launch — never rely on `assert()`, which compiles out under `-DNDEBUG`.
  3. **Device hot loops:** **Zero** runtime `assert()` in Release `__global__`/`__device__` kernels; gate device invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation:** Throw `std::runtime_error` on runtime/CUDA/I/O/invalid-input errors; never throw from destructors (`noexcept`) or across `extern "C"` (`engine/c_api.cpp::guarded` catches and populates `tela_error()`). Validate invalid options and incompatible feature combinations upfront before loading weights.
- **Concurrency & device discipline:** Every device-bound object stores its `device_` and wraps device ops in `gpu::DeviceGuard(device_)`. Protect shared mutable caches and HTTP/worker state cleanly — verify under ThreadSanitizer (`-DTELA_SANITIZER=tsan`, `5×` `-L mt` loops, `0` reports) and ASan/UBSan (`-DTELA_SANITIZER=asan`).
- **Test oracle & production-code discipline:**
  - Tests execute **real production code** (zero toy simulators). Never place host reference oracles inside `native/src/` — put them in `native/tests/*_oracle.h`.
  - Derive numeric tolerances strictly from measured FP64/FP32 oracles (never loosen bars to pass), prove every new test once by breaking the code it guards, and never use wall-clock `sleep()` for thread synchronization.
  - **Mandatory general regression test for every issue:** Every bug or user-issue fix must ship with a general regression test covering the full failure class (fails before the fix, passes after, `0` silent `exit 77` skips in `-L cpu` on Linux and Windows) — never a narrow single-case mock.
- **Mandatory hardware proof gates (no optimization, memory policy, or kernel ships unverified):**
  - **Determinism & CUDA Graph:** Any GEMM, SwiGLU, attention, or reduction change must pass `test_model_cuda_graph` bit-exact (`max_abs_diff == 0.0`, CFG=1 and CFG=2 — no cross-CTA FP `atomicAdd` non-determinism).
  - **Multi-warp sanitizers, spills & prod-reachability:** Every new or modified multi-warp CUDA kernel must be covered by `scripts/check_cuda_sanitizers.py --build build` (`0` `memcheck`/`synccheck`/`racecheck` hazards; `--full` adds `initcheck`), pass `scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json` (`0` hot spills across target arches), and pass `scripts/check_dead_kernels.py --build build` on a `sm_120a`-enabled Linux build (`0` new dead or test-only kernel exports across production libraries). **Zero-Skip Test Loop Law:** never filter parameterized test cases with `if (!supports_*(...)) continue;` plus an aggregate `ran > 0` check — assert an explicit per-cell `expect_supported(facts, ...)` predicate and print every cell verbosely so a broken shape (`M=1`, split-K, narrow tile) can never silently skip (`silent-skip-test-loop` in `scripts/perf_lint.py`).
  - **Host RAM, SSD writes & VRAM leaks:** Any loader, cache, mmap, NVMe spill, or VRAM/RAM planner change must pass `scripts/profile_mem.py` (including `--repeat 2 --max-vram-leak-mb 0 --warm-max-write-mb` and `--ram-cap`) with `0` VRAM leak and zero unexpected warm SSD writes; low-VRAM/low-RAM paths must never regress normal 16–24 GB VRAM / 32–64 GB RAM machines (test `50/50` resident `:branch` LoRA and warm repeat renders).
  - **Dual-GPU visual & PSNR A/B renders:** Any precision, attention, quantization, LoRA, or sampler change must pass same-seed canonical renders (`docs/calibration/canonical_scenes.md`) on both `sm_86` and `sm_89` with measured PSNR/SSIM and 1:1 visual verification before merge.

---

## 7. Comments & Pre-Merge Unslop

- **Zero explanatory prose comments.** Code must be self-documenting via crisp names (`namespace::verb`) and types. Delete every narration comment, section banner, and stale comment.
- **Keep ONLY rare, verified non-obvious invariants (1–2 lines, verified against the code below):**
  1. **Super-cryptic hardware / PTX / MMA / SMEM-swizzle / compiler-spill / concurrency-TSan / ABI invariants** stating what breaks if removed:
     ```cpp
     // Zero-instruction dependency stops ptxas hoisting all 4 ni2 fb[4][4] sets (0 spills).
     asm volatile("" : "+r"(br) : "r"(dep));
     ```
  2. **Irreducible raw barrier guards:** `// perf-lint-ok: <reason>` strictly for VMM unmap teardown or benchmark timing fences.
- **Pre-merge unslop gates:** Run `python3 scripts/premerge_gate.py --build build --mode cpu` (or `--mode gpu` on GPU edits — runs `style_scan.py . --include-tests --strict` enforcing `java_slop_name`, `slop_filename`, `shared_family_filename`, `canonical_filename` incl. `CANONICAL_SERVE_FILENAME_DENYLIST`, `cuda_ifdef_in_shared_header`, `callback_bag_struct`, `host_split_filename`, `stale_allowlist`, `dead_wiring`, and header/source reachability plus advisory `large_files`, `perf_lint.py --strict`, 0-skip CPU + `5×` MT CTest, `abi_exports`, and on GPU: `check_spills.py --strict-hot`, `check_dead_kernels.py`, L0, and CUDA sanitizers). For multi-file moves/splits, run `scripts/check_refactor_parity.py snapshot` before and `compare [--rename-map old=new]` after. Verify clean Git and HuggingFace file trees, and net `-LOC` where possible.

---

## 8. Windows & Host Memory Invariants

1. **OS Quarantine (`core/os.h` + `core/os/` only):** Zero `#ifdef _WIN32` outside `core/os*` (and `core/check.cpp` signal/stack helpers). Route file writes (`os::open_file_write`, `os::sync_file`, `os::atomic_replace`), dynamic library loading (`os::load_library`, `os::load_symbol`), host VA management (`reserve_host`/`commit_host`/`decommit_host`/`release_host`), and memory queries (`os::host_mem_info`) through `core/os.h`.
2. **Single-Source Pin Budget & Default Headroom:** Never hardcode `TELA_HOST_PIN_LIMIT_MB` parsing in model/plan code. `Pinned(bytes)` defaults `headroom_bytes = 0` to `os::host_pin_headroom_bytes()` inside `Pinned::pin()`, which enforces both `os::host_pin_limit_for_total()` / `os::host_pin_free_bytes()` and `os::host_mem_info()`.
3. **Commit-Charge Awareness:** Bound host allocations and residency caches by `std::min(mem.available_bytes, mem.commit_available_bytes)` so Windows `ullAvailPageFile` exhaustion is prevented before `VirtualAlloc` fails. Use lazy-commit VA (`Pinned::reserved` + `commit`/`decommit`) for sparse or partially GPU-resident host shadows (`Heap`).
4. **Zero Working-Set Bloat on Warm Reads:** On Windows, stream warm file reads through `MappedFile::read_cached()` (`FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN` with a `thread_local` event) rather than faulting gigabytes of `MapViewOfFile` pages into the Working Set. Pair `advise_dontneed()` with guarded `os::trim_working_set(min_reclaimable_bytes)`.
5. **Stage-Scoped Pin Lifetimes:** Never keep dead stage weights pinned across stages on tight hosts (`16–32 GiB`). Defer DiT tail pinning until `commit_resident()`, unpin non-resident VAE decoders on exit, release plan caches and DiT pins via `release_dit_host_pins()` when `host_ram_tight_for()` triggers, and park heaps with `HostPin::unpinned` on `POST /free` or eviction.
6. **Zero Pin Retry Storms & Idempotent Tail Pinning:** Latch failed tail-pin attempts in `Heap` so `alloc_unmapped()` never retries `cudaHostRegister` per tensor. Check pin-range idempotency *before* calling `unpin()`, and tolerate `<= granularity_` tail slack in `Heap::pin_host_tail()`.
7. **Unicode-Safe & Atomic File I/O:** Never call narrow `std::fopen(..., "wb")` or bare `std::filesystem::rename` on cache/checkpoint outputs. Always use `os::open_file_write()`, `os::sync_file()`, and `os::atomic_replace()`.
