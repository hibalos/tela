# Task: Low-VRAM (3–16 GB), Low-RAM (8–16 GiB) & Engine Speedups

**When to use:** Fit renders inside 3–16 GB GPUs or 8–16 GiB host RAM without OOM kills, tune sparse attention, step caching, or static CUDA graphs, and pace GPU power/thermals. For model-specific checkpoints, distilled LoRAs, and schedules, read your target model guide in `../models/`.

## Pick your knob

| Goal | Mechanism | Exact Flags |
|---|---|---|
| **Tight VRAM (3–16 GB GPU)** | Roofline VRAM planner + async block streaming | `--vram-budget 6gb` (`3gb`, `4gb`, `8gb`, `12gb`, `5500mb`) |
| **Smaller Text Encoder (`2B/4B/8B`)** | Dynamic Qwen3-VL sizing + linear Plato Key (`41–81 MB`) | `--text-encoder Qwen3-VL-2B-Instruct --plato-key <key.safetensors>` |
| **Tight Host RAM (8–16 GiB RAM)** | NVMe `O_DIRECT` weight spillover + cgroup-v2 cap | `--ram-budget 8gb --spill-dir /var/tmp/tela-spill` |
| **Block-sparse attention** | Top-k sparse attention for video and `>= 8 MP` stills | `--spark on` (tune `--spark-topk`, `--spark-warmup`) |
| **Multi-step caching (10+ steps)** | LiteCa low-rank AdaLN cache or TeaCache / Taylor / reuse skipping | `--step-cache liteca` or `--step-cache tea --step-cache-thresh 0.30` |
| **Peak Blackwell throughput (`sm_120`/`sm_121`)** | NVFP4 weights + FP4 attention | `--quant dit=nvfp4 --quant attn=fp4` (or `dit=nvfp4a8` for higher quality) |
| **Quieter / cooler GPU** | Closed-loop duty pacing | `--gpu-limit 70%` (`10..100`, `off`, `auto`) |

## Memory budgets: VRAM & Host RAM spillover

- **`--vram-budget <spec>`** (env `TELA_VRAM_BUDGET`, default `auto`): Accepts `auto`, `3gb`, `4gb`, `6gb`, `8gb`, `12gb`, `16gb`, `24gb`, `<N>mb`/`<N>mib`, or `<N>gb`/`<N>gib`. `auto` plans resident vs streamed diffusion and ControlNet blocks via `gpu/memory_plan` + the unified admission `Ledger` for any VRAM size (e.g., on 24 GB cards an 11.8 GB INT4 DiT stays 50/50 resident, while a 21 GB INT8 DiT + 4.3 GB ControlNet streams non-resident blocks cleanly via disjoint `Ring` buffers without OOM; text encoders run in their own phase and stream layers as needed). Under `2500mb–3gb` VRAM, standard `0.92mp` clips (`73–107` frames) run single-pass via async block streaming; auto-windowing triggers only when even the attention arena alone exceeds VRAM. On a GPU sharing VRAM with a desktop display, subtract ~500 MB (e.g., `2500mb` on a 3 GB desktop card or `5500mb` on a 6 GB laptop).
- **`--ram-budget <spec>`** (env `TELA_RAM_BUDGET`, default `auto`) & **`TELA_HOST_PIN_LIMIT_MB`** (legacy `H3_HOST_PIN_LIMIT_MB`): Caps host RAM/commit charge (`8gb` and `8gib` both parse as binary `8 GiB`; `mb`/`mib` = MiB) and pinned host memory, automatically respecting Linux cgroup-v2 `memory.max` and Windows commit limits. Under tight RAM, `tela` streams decoded frames O(1)-RAM straight to the writer/spill sink, safely evicts and reloads DiT weights across stages (preserving LoRAs/overlays), and spills non-resident diffusion blocks, folded LoRAs, VAE decoder layers, and text-encoder weights to demand-backed `O_DIRECT` NVMe `.spill` shards (deleted cleanly on exit). Unchanged tensors are borrowed from the source checkpoint instead of being copied into spill. `:branch` LoRAs stay small (~100–300 MB) and fit alongside spilled weights. On a desktop OS sharing 8 GiB total physical RAM, subtract ~1.5–2 GiB for the OS/desktop (use `--ram-budget 6gb`); pass `8gb` inside an explicit cgroup-v2 container or dedicated headless server.
- **`--spill-dir <dir>`** (env `TELA_SPILL_DIR`, default `$TELA_CACHE/spill`): Directory for NVMe spillover shards (missing directories are auto-created on startup). Spill files grow as converted weights are actually written, so reserve space for the spilling tensors; allow up to the full packed text-encoder size when its cache is not reusable. Always point this at a real local NVMe SSD, never a `tmpfs` RAM disk or slow network mount (verify with `df -T <dir>`).
- **`--qkv-chunk <auto|off|N>`**: Chunked QKV single-pass producer (`auto` uses `4096` above `32,768` tokens; explicit `N` must be a multiple of 64).
- **`--preload-codecs <on|off>`** (env `TELA_PRELOAD_CODECS`, default `off` on CLI, `on` on `tela serve`): Keeps text encoder and VAEs resident in host RAM when memory budgets allow.

## Engine speed knobs

- **Sparse attention (`--spark`):** `--spark on` defaults to `--spark-topk 0.2 --spark-warmup 0.2 --spark-min-rows 12288` and harmlessly falls back to dense attention below `12,288` rows (aggressive 25-step setting: `--spark-topk 0.15 --spark-warmup 0.12`).
- **Step caching (`--step-cache`):** `off`, `reuse`, `tea`, `taylor`, `reuse+tea`, `reuse+taylor`, or `liteca`. For `tea`/`taylor`, pair with `--step-cache-thresh 0.22` or `0.30` on 25-step runs. `--step-cache liteca` requires zero threshold knobs, targets 10+ step un-distilled base schedules with a deterministic ODE sampler (e.g., `--sampler euler`), keeps CUDA Graphs on for anchor steps, and automatically bypasses 6-step distilled schedules and stochastic samplers (`lcm`, `er_sde`, `*_sde`, `euler_ancestral`). On 25-step Base MiniMax-H3, LiteCa delivers `1.88×` DiT speedup on `CFG=2.5` at `29.52 dB` PSNR and `1.56×–1.80×` DiT speedup on `CFG=1.0` with `0.0 dB` audio drift.
- **Static CUDA Graph (`--cuda-graph`):** `auto` (default), `on`, or `off` (bit-exact with eager execution). On H3, `auto` captures dense resident runs with `steps >= 2` and `>= 100 MiB` VRAM headroom, skipping only when `cc < 90 && tokens > 16,384 && steps < 8`.
- **Hardware precision guards:**
  - Ampere (`sm_86`): `dit=w4a8|int8`, `attn=int8`. Rejects `nvfp4`, `nvfp4a8`, `attn=fp4`.
  - Ada (`sm_89`): `dit=w4a8|int8`, `attn=fp8|int8`. Rejects `nvfp4`, `nvfp4a8`, `attn=fp4`.
  - Blackwell (`sm_120`/`sm_121`): `dit=nvfp4|nvfp4a8|w4a8|int8`, `attn=fp8|fp4`. Rejects `dit=w4a4` and `vae-video-dec=int4` (`s4x4` MMA was removed on `sm_90+`).

## Concrete examples

- **3 GB VRAM + 8 GiB Host RAM desktop render with NVMe spillover (leaving ~500 MB VRAM and ~2 GiB OS RAM headroom):**
  ```bash
  tela render \
    --vram-budget 2500mb --ram-budget 6gb --spill-dir /var/tmp/tela-spill \
    --checkpoint <model-int4.safetensors> --spark on \
    --lora <distilled-lora.safetensors>:1.0:branch \
    --size 736x1312 --frames 73 --seed 42 \
    --prompt @/abs/prompt.txt -o /abs/lowmem_out.mp4
  ```
- **6 GB Laptop GPU + 12 GiB RAM with GPU thermal cap (`--gpu-limit 75%`):**
  ```bash
  tela render \
    --vram-budget 5500mb --ram-budget 12gb --spill-dir "$HOME/.cache/tela-spill" \
    --gpu-limit 75% --checkpoint <model-int4.safetensors> --spark on \
    --size 736x1024 --frames 73 --seed 42 \
    --prompt @/abs/prompt.txt -o /abs/laptop_out.mp4
  ```
- **25-step undistilled render with aggressive Spark + TeaCache:**
  ```bash
  tela render \
    --checkpoint <base-int4.safetensors> \
    --spark on --spark-topk 0.15 --spark-warmup 0.12 \
    --step-cache tea --step-cache-thresh 0.30 \
    --sampler euler --steps 25 --cfg 1.0 --size 736x1312 --frames 124 --seed 42 \
    --prompt @/abs/prompt.txt -o /abs/fast_25step.mp4
  ```

## Gotchas & hard limits

- **Never put `--spill-dir` on `tmpfs` (RAM disk).** On many Linux systems `/tmp` is `tmpfs` (check with `df -T /tmp`); use `/var/tmp/tela-spill` or `$HOME/.cache/tela-spill` on a real NVMe volume so spillover actually frees RAM.
- **4-bit text encoders spill much less than INT8.** Both INT4 and INT8 text encoders spill cleanly under `--ram-budget`, but an INT4 text encoder is faster and writes ~10 GB less to NVMe.
- **`--step-cache` and `--ref-cache` auto-disable in windowed renders.** `--ref-cache` respects memory planning and auto-disables if tight VRAM triggers auto-windowing.
- **For distilled 4-step adapters or decoder-free speedups**, check your target model's guide in `../models/` and task files in `tasks/<model>/`.
