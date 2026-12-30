#!/usr/bin/env python3
"""Static performance & correctness linter for tela (native/src/ + native/apps/).

Fails (exit 1) on any unannotated violation with zero file-level exemptions.
Justify genuine cold-path exceptions inline with `// perf-lint-ok: <reason>`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, deque
from pathlib import Path, PurePosixPath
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
LAYER_BOUNDARY_DIRS = (
    "native/src/core/",
    "native/src/text/",
    "native/src/gpu/",
    "native/src/kernels/",
    "native/src/lora/",
    "native/src/nn/",
    "native/src/plan/",
    "native/src/models/common/",
    "native/src/serve/",
)
RAW_SM_DISPATCH_ALLOWED_FILES = {
    "native/src/gpu/profile.cpp",
    "native/src/gpu/profile_host.cpp",
    "native/src/kernels/linear/blas.cpp",
}
RAW_MEM_GET_INFO_ALLOWED_PREFIXES = ("native/src/core/",)
MODEL_LEAK_LEGACY_ALLOWLIST: dict[str, int] = {
    "native/src/lora/keys.cpp": 1,
    "native/src/models/common/horizon_basis.cu": 1,
    "native/src/models/common/plato_key.cpp": 1,
    "native/src/models/common/quant_meta.cpp": 2,
}
OPT_DATA_MEMCPY_LEGACY_ALLOWLIST: dict[str, int] = {
    "native/src/models/h3/audio_vae.cpp": 2,
    "native/src/models/h3/audio_vae_weights.cpp": 1,
    "native/src/models/h3/image_vae.cpp": 1,
    "native/src/models/h3/ref_lora.cpp": 1,
    "native/src/models/h3/video_vae_encode.cpp": 3,
}
PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST: dict[str, int] = {
    "native/src/kernels/linear/nvfp4_quant_120a.cu": 8,
}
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
FFMPEG_SHORTEST_RE = re.compile(r'"-shortest"')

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
PDL_LAUNCH_RE = re.compile(r"\b(pdl_launch|launch_pdl)\s*\(")
PDL_NONCOHERENT_LDG_RE = re.compile(r"\b(__ldg|load_ro_(?:f32|i32|u32|u4))\s*\(")
DSMEM_STORE_RE = re.compile(r"\bst\.(?:async\.)?shared::cluster\b")
CLUSTER_ARRIVE_RELAXED_RE = re.compile(r"\bbarrier\.cluster\.arrive\.relaxed\b")
SPLITK_RELAXED_DONE_RE = re.compile(
    r"\batomicAdd\s*\(\s*[^,;\n)]*\b(?:done|split_done|done_ctas)\b"
)
SYS_RELEASE_RE = re.compile(
    r"\b__threadfence_system\s*\(|\bst\.release\.sys\b|\bfence(?:\.sc|\.acq_rel)?\.sys\b|\batom\.[^\s;\"']*\.sys\b"
)
SYS_ACQUIRE_RE = re.compile(
    r"\bld\.acquire\.sys\b|\bfence(?:\.sc|\.acq_rel)?\.sys\b|\batom\.[^\s;\"']*\.sys\b"
)
SYS_WEAK_LOAD_RE = re.compile(
    r"\b(__ldcv|__ldcg|__ldg)\s*\(|\bld\.global\.(?:cv|cg|ca)\b"
)
HOST_MAPPED_NAME_RE = re.compile(
    r"(?:^|_)(?:host|mapped|bell|doorbell|mailbox|pinned)(?:$|_)", re.IGNORECASE
)
SYS_ADDR_MEMBER_RE = re.compile(
    r"&\s*([A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*->\s*[A-Za-z_]\w*"
)
PTR_ALIAS_DECL_RE = re.compile(
    r"\b(?:const\s+)?(?:volatile\s+)?[A-Za-z_][\w:<>]*\s*\*\s*(?:__restrict__\s+)?([A-Za-z_]\w*)\s*=\s*([^;]+);"
)
PLAIN_PTR_STORE_RE = re.compile(
    r"(?:"
    r"(?P<arrow>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*->\s*[A-Za-z_]\w*"
    r"|(?P<subexpr>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)\s*\[[^\]\n;]+\]"
    r"|\*\s*(?P<deref>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)"
    r")\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)"
)
LOCAL_KERNEL_ALIAS_RE = re.compile(
    r"\b(?:constexpr\s+)?(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=\s*&?\s*([A-Za-z_][\w:]*)"
)
L2_PERSIST_MEMBER_RE = re.compile(r"\b(?:(?:cuda|gpu|tela)::)?L2PersistPartition\s+([A-Za-z_]\w*)\s*(?:\{\s*\})?\s*;")
L2_PERSIST_CTOR_RE = re.compile(r"\b(?:(?:cuda|gpu|tela)::)?L2PersistPartition\s*\(\s*[^)\s]")
L2_APPLY_WINDOW_RE = re.compile(r"\bapply_l2_access_window\s*\(")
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
RAW_MEM_GET_INFO_RE = re.compile(r"\b(cudaMemGetInfo|cuMemGetInfo)\s*\(")
TOK_ID_LOAD_RE = re.compile(
    r"\b(tok\w*)\s*=\s*[^;\n]*(?:\btokens\b|\btoken_ids\b|\bdev_tokens\b|\bids\b)"
)
GRAPH_FALLBACK_CHECK_RE = re.compile(r"\bGraphReplay::fallback\b")
STATIC_DEV_MAILBOX_RE = re.compile(
    r"(?:\bstatic\s+(?:void|char|int|unsigned|float|double|std::(?:byte|u?int\d+_t)|__nv_bfloat16|__half)\s*\*\s*(?:d_|dev_)\w*"
    r"|\bstatic\s+__device__\s+(?!const\b|constexpr\b|__constant__\b|__forceinline__|__noinline__)(?:volatile\s+)?[^(;]*\s*(?:=|;|\[)"
    r"|\b__device__\s+static\s+(?!const\b|constexpr\b|__constant__\b|__forceinline__|__noinline__)(?:volatile\s+)?[^(;]*\s*(?:=|;|\[)"
    r"|\b__device__\s+(?!const\b|constexpr\b|__constant__\b|inline\b|__forceinline__\b|__noinline__\b|__host__\b)(?:alignas\s*\([^)]*\)\s*)?[^(;]*\[)"
)
CUDA_RAII_TYPE_RE = (
    r"(?:(?:tela|cuda|gpu)::)?(?:DeviceBuf|DeviceBuffer|Arena|Heap|Pinned|PinnedHost|MappedHost|Stream|Event|Graph)\b"
)
CUDA_RAII_WRAPPED_TYPE_RE = (
    rf"(?:std::(?:array|vector|unique_ptr|optional)\s*<[^;{{}}]*\b{CUDA_RAII_TYPE_RE}[^;{{}}]*>"
    rf"|\b{CUDA_RAII_TYPE_RE})"
)
STATIC_GPU_BUFFER_RE = re.compile(
    rf"\bstatic\s+(?:inline\s+)?(?:const\s+)?{CUDA_RAII_WRAPPED_TYPE_RE}\s+([A-Za-z_]\w*)\b"
)
NAMESPACE_GPU_BUFFER_RE = re.compile(
    rf"^\s*(?:inline\s+)?(?:const\s+)?{CUDA_RAII_WRAPPED_TYPE_RE}\s+([A-Za-z_]\w*)\s*(?:[={{;\[]|\([^;{{}}]*\)\s*;)"
)
FN_SIG_TAIL_RE = re.compile(r"^\s*\([^;{}]*\)\s*(?:const\b|noexcept\b|override\b|final\b|->|\{)")
STICKY_CUDA_ERR_RE = re.compile(r"(?:!=\s*cudaSuccess\b|\bcudaSuccess\s*!=)")
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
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
OPT_DATA_MEMCPY_RE = re.compile(
    r"\b(?:std::memcpy|memcpy|cudaMemcpy(?:Async)?)\s*\([^;\n]*"
    r"\b([A-Za-z_]\w*)(?:\.value\s*\(\s*\)\s*\.\s*data|->\s*data)\s*\(\s*\)"
)
PIN_CALL_START_RE = re.compile(r"(?:\btry_pin|\bmake_unique\s*<\s*Pinned\s*>)\s*\(")
BAD_TRIM_GATE_RE = re.compile(r"direct_align_bytes\s*\(\s*\)\s*==\s*0[^\n]*trim_working_set")
ADVISE_DONTNEED_RE = re.compile(r"(?:\.|->)advise_dontneed\s*\(")
WIN32_NARROW_IO_RE = re.compile(r"(?:(?:\bstd::|(?<!\w)::)\s*fopen\s*\(|\b(?:std::filesystem|fs)::rename\s*\()")
LAYER_INCLUDE_LEAK_BY_LAYER = {
    "core": re.compile(r'#\s*include\s*["<](?:text/|gpu/|kernels/|lora/|nn/|plan/|models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "text": re.compile(
        r'#\s*include\s*["<](?:gpu/|kernels/|lora/|nn/|plan/|models/|engine/|serve/|tela/engine\.h|h3/engine\.h'
        r'|cuda_runtime|cuda_bf16|cublas|curand|nvtx3'
        r'|core/(?:arena|capacity|check|cuda_raii|duty|fetch|heap|log|perf|pinned_uploader|ring|safetensors|spill_file)\.h)'
    ),
    "gpu": re.compile(r'#\s*include\s*["<](?:lora/|nn/|plan/|models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "kernels": re.compile(r'#\s*include\s*["<](?:lora/|nn/|plan/|models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "lora": re.compile(r'#\s*include\s*["<](?:nn/|plan/|models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "nn": re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "plan": re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "common": re.compile(r'#\s*include\s*["<](?:models/(?!common/)|engine/|serve/|tela/engine\.h|h3/engine\.h)'),
    "serve": re.compile(
        r'#\s*include\s*["<](?:kernels/|lora/|nn/|apps/|models/(?!common/)|cuda_runtime|cuda_bf16|cuda_fp16|cuda\.h|cublas|curand|nvtx3)'
    ),
}
MODEL_PRED_LEAK_RE = re.compile(
    r"\b(?:is|has)_(?:h3|qwen\w*|pih3|dit|vae|minimax|wan\w*|flux\w*|magi\w*|hunyuan\w*|ltx\w*|ideogram\w*|relayvsr\w*|seedvr\w*|moss\w*|z_image\w*)\s*(?:\(|=)",
    re.IGNORECASE,
)


def _build_model_name_leak_re(root: Path = ROOT) -> re.Pattern[str]:
    terms: list[str] = [
        r"minimax", r"qwen\w*", r"pih3", r"pi_h3", r"ostris", r"bigvgan", r"vit3d",
        r"fl2va", r"ref2va", r"singularity", r"pika", r"taomate",
        r"wan(?:\d\w*|_vae\w*)", r"flux\w*", r"magi(?:[0-9_]\w*)", r"ideogram\w*",
        r"relayvsr\w*", r"seedvr\w*", r"moss\w*", r"z_image\w*", r"qwen_image\w*",
        r"h3-act-scales", r"transformer_blocks", r"diffusion_model", r"refiner_blocks",
        r"video_patch_proj", r"audio_patch_proj", r"adaln_t_table",
    ]
    models_dir = root / "native" / "src" / "models"
    if models_dir.is_dir():
        for child in sorted(models_dir.iterdir()):
            if not child.is_dir() or child.name == "common":
                continue
            fam = child.name.lower()
            if fam in ("h3", "wan_vae") or len(fam) < 4:
                continue
            terms.append(re.escape(fam) + r"\w*")
    uniq = sorted(set(terms))
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(uniq) + r")(?![A-Za-z0-9])", re.IGNORECASE)


MODEL_NAME_LEAK_RE = _build_model_name_leak_re(ROOT)

NEG_CAP_TERM_RE = re.compile(
    r"!\s*(?:"
    r"(?:[A-Za-z_]\w*(?:\s*\(\s*\))?\s*(?:\.|->)\s*)*(?:has_(?:fp8|fp4|block_scaled_mma|clusters|pdl)|block_scaled_mma)\b"
    r"|(?:[A-Za-z_]\w*::)*supports_block_gemm_120a\s*\("
    r"|(?:[A-Za-z_]\w*::)*wgemm_(?:nvfp4|mxfp4|mxfp4_w4a8|mxfp8_120a|fp8)_supported\s*\("
    r")"
)
FAST_PATH_PRED_RE = re.compile(
    r"\b(?:supports_\w+|wgemm_\w+_supported|can_(?:prefill|w8a8|native|gemv|prepare)\w*)\s*\("
)
EARLY_REJECT_BODY_RE = re.compile(
    r"^\s*(?:\{\s*)?(?:return\s*(?:false|0|nullptr|std::nullopt|\{\s*\})?\s*;|continue\s*;|break\s*;|throw\b)"
)
BOOL_DECL_STMT_RE = re.compile(r"\b(?:const\s+)?bool\s+[A-Za-z_]\w*\s*=\s*([^;{}]+);")
IF_KW_RE = re.compile(r"\bif\s*\(")
RAW_SM_DISPATCH_RE = re.compile(
    r"\b(?:[A-Za-z_]\w*(?:\s*\(\s*\))?\s*(?:\.|->)\s*)*(?:"
    r"(?:cc(?:\s*\(\s*\))?|[A-Za-z_]\w*device_cc\s*\([^)]*\))\s*(?:==|!=)\s*(?:86|89|120|121)\b"
    r"|(?:cc(?:\s*\(\s*\))?|[A-Za-z_]\w*device_cc\s*\([^)]*\))\s*(?:>=|>|<=|<)\s*(?:120|121)\b"
    r"|cc_major\s*(?:>=|>|==|!=)\s*(?:12|13)\b"
    r")"
)
TERNARY_BF16_SHORTCIRCUIT_RE = re.compile(
    r"\breturn\b[^;{}]*\?[^;{}]*(?:\b(?:bf16|bf16_dequant)\b[^;{}]*:|:\s*[^;{}]*\b(?:bf16|bf16_dequant)\b)[^;{}]*;"
)
PP_IF_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")
SILENT_SKIP_CONTINUE_RE = re.compile(
    r"\bif\s*\(\s*!\s*(?:[A-Za-z0-9_:]*supports_[A-Za-z0-9_]*|gpu::supported)\s*\([^;{}]*\)\s*\)\s*(?:\{\s*)?continue\s*;"
)
SILENT_SKIP_L0_GUARD_RE = re.compile(
    r"(?<!else\s)\bif\s*\(\s*(?:(?:tela::)?(?:kernels|linear|attn|flash|norm|conv|embed|nn|gpu)::)+(?:supports_[A-Za-z0-9_]*|supported)\s*\([^;{}]*\)\s*\)\s*\{"
)
EXPECT_SUPPORTED_ASSERT_RE = re.compile(
    r"\b(?:expect_supported|TELA_TEST_(?:EQ|CHECK)\s*\([^;\n]*(?:supports_|supported))"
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
    body_start: int
    body_end: int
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
                    "hot-device-buffer-alloc",
                    f"DeviceBuf/DeviceBuffer allocation inside hot {fn.short_name}() triggers synchronous cudaMalloc/cudaFree; "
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
        funcs.append(CudaFunc(kind, func_name, start_line, end_line, body_start, body_end, direct_wait, callees))
        cursor = body_end
    return funcs


def parse_pdl_launch_calls(masked: str) -> list[tuple[str, int, int, list[str]]]:
    """Return (callee, start_line, end_line, args) for each pdl_launch/launch_pdl call."""
    calls: list[tuple[str, int, int, list[str]]] = []
    for m in PDL_LAUNCH_RE.finditer(masked):
        if masked[max(0, m.start() - 32) : m.start()].rstrip().endswith(("cudaError_t", "void", "auto")):
            continue
        callee = m.group(1)
        min_args = 5 if callee == "launch_pdl" else 6
        args, close_pos, closed = _split_call_args(masked, m.end() - 1, allow_angle_first_arg=True)
        if closed and len(args) >= min_args:
            calls.append((callee, masked.count("\n", 0, m.start()) + 1, masked.count("\n", 0, close_pos) + 1, args))
    return calls


def resolve_local_kernel_alias(masked_lines: list[str], start_ln: int, kname: str) -> str:
    """Resolve `auto fn = some_kernel<...>;` within the preceding 24 lines."""
    lo = max(0, start_ln - 25)
    window = "\n".join(masked_lines[lo : start_ln - 1])
    resolved = kname
    for m in LOCAL_KERNEL_ALIAS_RE.finditer(window):
        if m.group(1) == kname:
            resolved = m.group(2).rsplit("::", 1)[-1].strip()
    return resolved


def _collect_sys_helpers(funcs: list[CudaFunc], comment_free: str) -> tuple[set[str], set[str]]:
    """Find __device__ helpers that transitively perform .sys release or acquire operations."""
    dev_bodies: dict[str, str] = {}
    for fn in funcs:
        if fn.kind == "__device__":
            dev_bodies[fn.name] = dev_bodies.get(fn.name, "") + "\n" + comment_free[fn.body_start : fn.body_end]

    rel_helpers = {nm for nm, body in dev_bodies.items() if SYS_RELEASE_RE.search(body)}
    acq_helpers = {nm for nm, body in dev_bodies.items() if SYS_ACQUIRE_RE.search(body)}
    changed = True
    while changed:
        changed = False
        for nm, body in dev_bodies.items():
            if nm not in rel_helpers and any(re.search(rf"\b{re.escape(h)}\s*\(", body) for h in rel_helpers):
                rel_helpers.add(nm)
                changed = True
            if nm not in acq_helpers and any(re.search(rf"\b{re.escape(h)}\s*\(", body) for h in acq_helpers):
                acq_helpers.add(nm)
                changed = True
    return rel_helpers, acq_helpers


def _expr_is_host_mapped(expr: str, sys_bases: set[str], host_aliases: set[str]) -> bool:
    norm = re.sub(r"\s+", "", expr)
    if norm in sys_bases or norm in host_aliases:
        return True
    parts = [p for p in re.split(r"\.|->", norm) if p]
    if not parts:
        return False
    if parts[0] in host_aliases:
        return True
    return any(HOST_MAPPED_NAME_RE.search(p) for p in parts)


def find_cuda_kernel_hazards(
    rel: str,
    funcs: list[CudaFunc],
    comment_free: str,
    masked: str,
    raw_lines: list[str],
) -> list[Finding]:
    """Detect cluster relaxed barriers after DSMEM stores, relaxed split-K done atomics, and .sys mapped-host races."""
    findings: list[Finding] = []
    sys_rel_helpers, sys_acq_helpers = _collect_sys_helpers(funcs, comment_free)
    sys_rel_call_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(h) for h in sorted(sys_rel_helpers)) + r")\s*\(")
        if sys_rel_helpers
        else None
    )
    sys_acq_call_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(h) for h in sorted(sys_acq_helpers)) + r")\s*\(")
        if sys_acq_helpers
        else None
    )
    for fn in funcs:
        body_cf = comment_free[fn.body_start : fn.body_end]
        body_mk = masked[fn.body_start : fn.body_end]

        if store_m := DSMEM_STORE_RE.search(body_cf):
            for rel_m in CLUSTER_ARRIVE_RELAXED_RE.finditer(body_cf):
                if rel_m.start() <= store_m.start():
                    continue
                ln = masked.count("\n", 0, fn.body_start + rel_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "cluster-relaxed-after-dsmem",
                        f"barrier.cluster.arrive.relaxed after st.shared::cluster in {fn.name}(); "
                        "use barrier.cluster.arrive.release.aligned",
                    )
                )

        for atom_m in SPLITK_RELAXED_DONE_RE.finditer(body_mk):
            ln = masked.count("\n", 0, fn.body_start + atom_m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "splitk-relaxed-done",
                    f"relaxed atomicAdd on completion counter in {fn.name}(); "
                    "use atom_add_acq_rel_gpu / splitk_arrive_last_u32 + __ldcg",
                )
            )

        if fn.kind != "__global__":
            continue

        rel_positions = [m.start() for m in SYS_RELEASE_RE.finditer(body_cf)]
        if sys_rel_call_re is not None:
            rel_positions.extend(m.start() for m in sys_rel_call_re.finditer(body_mk))
        is_sys_acq = bool(SYS_ACQUIRE_RE.search(body_cf)) or (
            sys_acq_call_re is not None and bool(sys_acq_call_re.search(body_mk))
        )

        if is_sys_acq:
            for weak_m in SYS_WEAK_LOAD_RE.finditer(body_cf):
                ln = masked.count("\n", 0, fn.body_start + weak_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                tok = weak_m.group(1) or weak_m.group(0)
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "sys-acquire-weak-load",
                        f"{tok} in .sys-synchronized {fn.name}(); "
                        "use ld.relaxed.sys.global.* / ld.acquire.sys.global.* for GPU<-CPU mapped-host reads",
                    )
                )

        if rel_positions:
            last_rel_pos = max(rel_positions)
            sys_bases: set[str] = set()
            for helper_re in (sys_rel_call_re, sys_acq_call_re):
                if helper_re is None:
                    continue
                for cm in helper_re.finditer(body_mk):
                    call_args, _, _ = _split_call_args(body_mk, cm.end() - 1)
                    for arg in call_args:
                        for am in SYS_ADDR_MEMBER_RE.finditer(arg):
                            sys_bases.add(re.sub(r"\s+", "", am.group(1)))
            host_aliases: set[str] = set()
            for decl_m in PTR_ALIAS_DECL_RE.finditer(body_mk, 0, last_rel_pos):
                alias = decl_m.group(1)
                rhs = decl_m.group(2)
                rhs_idents = re.findall(r"[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*", rhs)
                if any(_expr_is_host_mapped(id_expr, sys_bases, host_aliases) for id_expr in rhs_idents):
                    host_aliases.add(alias)
            for st_m in PLAIN_PTR_STORE_RE.finditer(body_mk, 0, last_rel_pos):
                if st_m.group("deref"):
                    stmt_start = max(
                        body_mk.rfind(";", 0, st_m.start()),
                        body_mk.rfind("{", 0, st_m.start()),
                        body_mk.rfind("}", 0, st_m.start()),
                    ) + 1
                    prefix = body_mk[stmt_start : st_m.start()].strip()
                    if prefix and not prefix.endswith(")") and prefix != "else":
                        continue
                base = st_m.group("arrow") or st_m.group("subexpr") or st_m.group("deref") or ""
                if not base or not _expr_is_host_mapped(base, sys_bases, host_aliases):
                    continue
                ln = masked.count("\n", 0, fn.body_start + st_m.start()) + 1
                if is_allowed(raw_lines, ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        ln,
                        "sys-release-plain-store",
                        f"plain store to mapped-host '{base}' before .sys release in {fn.name}(); "
                        "use st.relaxed.sys.global.* before __threadfence_system()/st.release.sys",
                    )
                )
        seen_tok_vars: set[str] = set()
        for tok_m in TOK_ID_LOAD_RE.finditer(body_mk):
            tok_var = tok_m.group(1)
            if tok_var in seen_tok_vars:
                continue
            seen_tok_vars.add(tok_var)
            gather_re = re.compile(
                rf"(?:\b(?:table|embed|emb)\w*\s*\+[^;\n]*\b{re.escape(tok_var)}\b"
                rf"|\b(?:load_row_scale|load_block)\s*\([^;\n]*\b{re.escape(tok_var)}\b)"
            )
            gather_m = gather_re.search(body_mk, tok_m.end())
            if not gather_m:
                continue
            bounds_re = re.compile(
                rf"(?:static_cast\s*<[^>]+>\s*\(\s*{re.escape(tok_var)}\s*\)|\b{re.escape(tok_var)}\b)"
                rf"\s*(?:<|>=|<=|>)"
            )
            if bounds_re.search(body_mk[tok_m.end() : gather_m.start()]):
                continue
            ln = masked.count("\n", 0, fn.body_start + gather_m.start()) + 1
            if is_allowed(raw_lines, ln - 1):
                continue
            findings.append(
                Finding(
                    rel,
                    ln,
                    "unguarded-tok-gather",
                    f"unguarded token ID '{tok_var}' gather into table/embed in {fn.name}(); "
                    "bounds-check static_cast<uint64_t>(tok) < static_cast<uint64_t>(vocab_rows)",
                )
            )
    return findings


def find_family_tree_hazards(
    masked_by_file: dict[str, str],
    raw_lines_by_file: dict[str, list[str]],
) -> list[Finding]:
    """Cross-file per-family structural checks: dead L2PersistPartition members."""
    families: dict[str, list[str]] = {}
    for rel in masked_by_file:
        parts = PurePosixPath(rel.replace("\\", "/")).parts
        if len(parts) >= 5 and parts[0:3] == ("native", "src", "models") and parts[3] != "common":
            families.setdefault(parts[3], []).append(rel)

    findings: list[Finding] = []
    for fam, rels in sorted(families.items()):
        fam_masked = "\n".join(masked_by_file[r] for r in rels)
        if L2_PERSIST_CTOR_RE.search(fam_masked) or L2_APPLY_WINDOW_RE.search(fam_masked):
            continue
        for r in sorted(rels):
            if not r.endswith(".h"):
                continue
            mk = masked_by_file[r]
            raw = raw_lines_by_file[r]
            for m in L2_PERSIST_MEMBER_RE.finditer(mk):
                ln = mk.count("\n", 0, m.start()) + 1
                if not is_allowed(raw, ln - 1):
                    findings.append(
                        Finding(
                            r,
                            ln,
                            "dead-l2-persist-member",
                            f"L2PersistPartition member '{m.group(1)}' in family '{fam}' is never constructed or applied via apply_l2_access_window()",
                        )
                    )
    return findings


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


def layer_of(rel: str) -> str | None:
    if rel.startswith("native/src/core/"):
        return "core"
    if rel.startswith("native/src/text/"):
        return "text"
    if rel.startswith("native/src/gpu/"):
        return "gpu"
    if rel.startswith("native/src/kernels/"):
        return "kernels"
    if rel.startswith("native/src/lora/"):
        return "lora"
    if rel.startswith("native/src/nn/"):
        return "nn"
    if rel.startswith("native/src/plan/"):
        return "plan"
    if rel.startswith("native/src/models/common/"):
        return "common"
    if rel.startswith("native/src/serve/"):
        return "serve"
    return None


def _is_range_allowed(raw_lines: list[str], start_ln: int, end_ln: int) -> bool:
    return any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1))


def _neg_cap_guards_fast_path(expr: str) -> bool:
    if "&&" not in expr:
        return False
    neg_matches = list(NEG_CAP_TERM_RE.finditer(expr))
    if not neg_matches:
        return False
    chars = list(expr)
    for m in neg_matches:
        end = m.end()
        if end > 0 and expr[end - 1] == "(":
            end = _skip_balanced(expr, end - 1, "(", ")")
        for k in range(m.start(), min(end, len(chars))):
            chars[k] = " "
    return bool(FAST_PATH_PRED_RE.search("".join(chars)))


def find_dispatch_monotonicity_hazards(
    rel: str,
    masked: str,
    raw_lines: list[str],
    device_ranges: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    """Block GPU capability-inversion patterns: negated-capability dispatch, raw SM dispatch, and ternary BF16 short-circuits."""
    norm_rel = rel.replace("\\", "/")
    findings: list[Finding] = []
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    in_dispatch_tree = norm_rel.startswith(("native/src/nn/", "native/src/kernels/", "native/src/models/"))
    fname = PurePosixPath(norm_rel).name

    if in_dispatch_tree and not fname.startswith("load") and fname != "probe.cpp":
        for m in IF_KW_RE.finditer(masked):
            open_p = m.end() - 1
            close_p = _skip_balanced(masked, open_p, "(", ")")
            cond = masked[open_p + 1 : max(open_p + 1, close_p - 1)]
            if not _neg_cap_guards_fast_path(cond):
                continue
            if EARLY_REJECT_BODY_RE.match(masked[close_p:]):
                continue
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, close_p) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "neg-capability-dispatch",
                    "negated GPU capability guard gates a fast-path dispatch (causes capability inversion); "
                    "order higher-capability fast paths first and fall through instead",
                )
            )
        for m in BOOL_DECL_STMT_RE.finditer(masked):
            expr = m.group(1)
            if not _neg_cap_guards_fast_path(expr):
                continue
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, m.end()) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "neg-capability-dispatch",
                    "negated GPU capability guard gates a fast-path boolean (causes capability inversion); "
                    "order higher-capability fast paths first and fall through instead",
                )
            )

    if in_dispatch_tree and norm_rel not in RAW_SM_DISPATCH_ALLOWED_FILES:
        mk_lines = masked.split("\n")
        pp_stack: list[bool] = []
        raw_sm_hits: list[Finding] = []
        for idx, code in enumerate(mk_lines):
            if pm := PP_IF_RE.match(code):
                kw, rest = pm.group(1), pm.group(2)
                if kw == "endif":
                    if pp_stack:
                        pp_stack.pop()
                elif kw == "else":
                    if pp_stack:
                        pp_stack[-1] = False
                elif kw == "elif":
                    is_dev_pp = "__CUDA_ARCH__" in rest and "!defined(__CUDA_ARCH__)" not in rest.replace(" ", "")
                    if pp_stack:
                        pp_stack[-1] = is_dev_pp
                elif kw == "ifndef":
                    pp_stack.append(False)
                else:
                    is_dev_pp = "__CUDA_ARCH__" in rest and "!defined(__CUDA_ARCH__)" not in rest.replace(" ", "")
                    pp_stack.append(is_dev_pp)
                continue
            if not code.strip() or any(pp_stack):
                continue
            ln = idx + 1
            if in_device_body(ln) or is_allowed(raw_lines, idx):
                continue
            if sm_m := RAW_SM_DISPATCH_RE.search(code):
                raw_sm_hits.append(
                    Finding(
                        rel,
                        ln,
                        "raw-sm-dispatch",
                        f"raw SM dispatch '{sm_m.group(0).strip()}' in host code; "
                        "use typed gpu::Facts capability flags or gpu::has_sm120a_image()",
                    )
                )
        findings.extend(raw_sm_hits)

    if norm_rel.startswith("native/src/nn/"):
        for m in TERNARY_BF16_SHORTCIRCUIT_RE.finditer(masked):
            start_ln = masked.count("\n", 0, m.start()) + 1
            end_ln = masked.count("\n", 0, m.end()) + 1
            if _is_range_allowed(raw_lines, start_ln, end_ln):
                continue
            findings.append(
                Finding(
                    rel,
                    start_ln,
                    "ternary-bf16-shortcircuit",
                    "ternary return short-circuits directly to bf16/bf16_dequant, skipping intermediate fast paths; "
                    "fold threshold into the if-condition and fall through",
                )
            )

    return findings


def _is_static_gpu_buffer_fn_decl(code: str, ident_end: int) -> bool:
    tail = code[ident_end:]
    if FN_SIG_TAIL_RE.match(tail):
        return True
    if tail.lstrip().startswith("("):
        m_par = re.match(r"^\s*\(([^()]*)\)\s*;", tail)
        if m_par:
            inner = m_par.group(1).strip()
            if inner == "":
                return True
            if re.search(
                r"\b(?:const\s+)?(?:void|bool|int|unsigned|float|double|std::\w+|Stream|cudaStream_t|int\d+_t|uint\d+_t)\s+[*&]?\s*[A-Za-z_]\w*",
                inner,
            ):
                return True
    return False


def find_static_gpu_buffers(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect static or file/namespace-scope owning CUDA RAII buffers in HOT_DIRS."""
    if not rel.startswith(HOT_DIRS):
        return []
    mk_lines = masked.split("\n")
    hits: list[Finding] = []
    scope_stack: list[str] = []
    pending_ns = False
    for idx, _raw in enumerate(raw_lines):
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if code.strip() and not is_allowed(raw_lines, idx):
            ln = idx + 1
            in_ns_only = all(k == "ns" for k in scope_stack)
            m = STATIC_GPU_BUFFER_RE.search(code)
            if m and not _is_static_gpu_buffer_fn_decl(code, m.end(1)):
                hits.append(
                    Finding(
                        rel,
                        ln,
                        "static-gpu-buffer",
                        f"static owning CUDA RAII buffer '{m.group(1)}' in hot-path file; "
                        "pass caller-owned nn::Ctx/Arena scratch instead",
                    )
                )
            elif in_ns_only and (m_ns := NAMESPACE_GPU_BUFFER_RE.search(code)):
                if not _is_static_gpu_buffer_fn_decl(code, m_ns.end(1)):
                    hits.append(
                        Finding(
                            rel,
                            ln,
                            "static-gpu-buffer",
                            f"file/namespace-scope owning CUDA RAII buffer '{m_ns.group(1)}' in hot-path file; "
                            "pass caller-owned nn::Ctx/Arena scratch instead",
                        )
                    )
        pos = 0
        line_len = len(code)
        if re.search(r"\bnamespace\b", code):
            pending_ns = True
        while pos < line_len:
            ch = code[pos]
            if ch == "{":
                if pending_ns:
                    scope_stack.append("ns")
                    pending_ns = False
                else:
                    scope_stack.append("other")
            elif ch == "}":
                if scope_stack:
                    scope_stack.pop()
                pending_ns = False
            elif ch == ";":
                pending_ns = False
            pos += 1
    return hits


def _matching_brace_end(text: str, open_pos: int) -> int:
    depth = 1
    i = open_pos + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_silent_skip_test_loops(rel: str, masked: str, raw_lines: list[str]) -> list[Finding]:
    """Detect silent `if (!supports_*(...)) continue;` or unasserted `if (supports_*(...)) {` in native/tests/."""
    norm_rel = rel.replace("\\", "/")
    if not norm_rel.startswith(("native/tests/", "tests/")):
        return []
    mk_lines = masked.splitlines()
    hits: list[Finding] = []
    flagged_lines: set[int] = set()

    def has_expect_nearby(line_no: int) -> bool:
        lo = max(0, line_no - 7)
        hi = min(len(mk_lines), line_no + 3)
        return any(EXPECT_SUPPORTED_ASSERT_RE.search(mk_lines[j]) for j in range(lo, hi))

    for m in SILENT_SKIP_CONTINUE_RE.finditer(masked):
        ln = masked.count("\n", 0, m.start()) + 1
        if is_allowed(raw_lines, ln - 1) or has_expect_nearby(ln):
            continue
        flagged_lines.add(ln)
        hits.append(
            Finding(
                rel,
                ln,
                "silent-skip-test-loop",
                "silent `if (!supports_*(...)) continue;` in tests/ without explicit per-case "
                "`expect_supported` assertion (can hide unreachable dispatch regressions)",
            )
        )

    if norm_rel.startswith(("native/tests/l0/", "tests/l0/")):
        for m in SILENT_SKIP_L0_GUARD_RE.finditer(masked):
            ln = masked.count("\n", 0, m.start()) + 1
            if ln in flagged_lines or is_allowed(raw_lines, ln - 1) or has_expect_nearby(ln):
                continue
            brace_pos = m.end() - 1
            close_pos = _matching_brace_end(masked, brace_pos)
            if close_pos >= 0:
                after = masked[close_pos + 1 :].lstrip()
                if after.startswith("else"):
                    continue
            flagged_lines.add(ln)
            hits.append(
                Finding(
                    rel,
                    ln,
                    "silent-skip-test-loop",
                    "silent `if (supports_*(...)) { ... }` in l0 tests without `else` or explicit "
                    "per-case `expect_supported` assertion",
                )
            )
    return hits


def _find_model_leak_line_hit(
    rel: str,
    ln: int,
    no_comment: str,
    layer: str | None = None,
    name_re: re.Pattern[str] = MODEL_NAME_LEAK_RE,
) -> Finding | None:
    target = layer or "shared layer"
    text_to_check = re.sub(r"\bSplitRule::qwen2\b", "", no_comment) if layer == "text" else no_comment
    if m := MODEL_PRED_LEAK_RE.search(text_to_check):
        return Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in {target}")
    if m := name_re.search(text_to_check):
        return Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in {target}")
    return None


def _count_model_leak_hits(
    rel: str,
    lines: list[str],
    cf_lines: list[str],
    mk_lines: list[str],
    name_re: re.Pattern[str] = MODEL_NAME_LEAK_RE,
) -> int:
    layer = layer_of(rel)
    if layer is None:
        return 0
    count = 0
    for idx in range(len(lines)):
        code = mk_lines[idx] if idx < len(mk_lines) else ""
        if not code.strip() or is_allowed(lines, idx):
            continue
        nc = cf_lines[idx] if idx < len(cf_lines) else ""
        if _find_model_leak_line_hit(rel, idx + 1, nc, layer, name_re) is not None:
            count += 1
    return count


def scan_file(
    path: Path,
    root: Path = ROOT,
    device_ranges: list[tuple[int, int]] | None = None,
    lines: list[str] | None = None,
    comment_free: str | None = None,
    masked: str | None = None,
    family_arena_names: frozenset[str] = frozenset(),
    model_name_re: re.Pattern[str] = MODEL_NAME_LEAK_RE,
    apply_allowlist: bool = True,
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
    model_leak_hits: list[Finding] = []
    raw_mem_hits: list[Finding] = []
    opt_data_hits: list[Finding] = []
    in_encode = False
    is_hot = rel.startswith(HOT_DIRS)
    is_dit = bool(DIT_FILE_RE.match(rel)) or rel.startswith(DIT_PREFIXES)
    is_pin = rel.startswith(PIN_DIRS)
    layer = layer_of(rel)
    is_layer_core = layer is not None
    layer_inc_re = LAYER_INCLUDE_LEAK_BY_LAYER.get(layer) if layer else None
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
            if layer_inc_re is not None and (m := layer_inc_re.search(no_comment)):
                out.append(Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in {layer}"))
            if hit := _find_model_leak_line_hit(rel, ln, no_comment, layer, model_name_re):
                model_leak_hits.append(hit)
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if m := RAW_HOST_PIN_RE.search(code):
            out.append(Finding(rel, ln, "raw-host-pin", f"{m.group(1)}() bypasses core::Pinned budget/headroom"))
        if not rel.startswith(RAW_MEM_GET_INFO_ALLOWED_PREFIXES) and (m := RAW_MEM_GET_INFO_RE.search(code)):
            raw_mem_hits.append(
                Finding(
                    rel,
                    ln,
                    "raw-mem-get-info",
                    f"{m.group(1)}() bypasses core::capacity / Ledger VRAM observation",
                )
            )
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
                out.append(Finding(rel, ln, "hot-getenv", "uncached getenv()/std::getenv() in hot kernel/model path"))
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
        if is_hot and (m := OPT_DATA_MEMCPY_RE.search(code)):
            ident = m.group(1)
            if ident != "this":
                guard = re.compile(
                    rf"(?:\bif\s*\(\s*!?\s*{re.escape(ident)}\b"
                    rf"|\b{re.escape(ident)}\s*\?"
                    rf"|\b{re.escape(ident)}\s*(?:\.|->)\s*(?:has_value|empty|size)\s*\("
                    rf"|\b{re.escape(ident)}\s*(?:==|!=)\s*(?:nullptr|std::nullopt)\b"
                    rf"|\bTELA_CHECK\s*\([^;\n]*\b{re.escape(ident)}\b)"
                )
                if not any(guard.search(mk_lines[j]) for j in range(max(0, idx - 15), idx + 1)):
                    opt_data_hits.append(
                        Finding(
                            rel,
                            ln,
                            "unguarded-optional-data",
                            f"{ident}->data()/.value().data() read in memcpy/cudaMemcpy without nearby empty/null/has_value guard",
                        )
                    )
        if rel.startswith("native/src/models/") and rel != "native/src/models/common/graph.h" and GRAPH_FALLBACK_CHECK_RE.search(code):
            if not re.search(r"\breturn\b", no_comment):
                lo = max(0, idx - 4)
                hi = min(len(cf_lines), idx + 13)
                window = "\n".join(cf_lines[lo:hi])
                prev_raw = "\n".join(lines[max(0, idx - 3) : idx + 1])
                untracked_graph = bool(re.search(r"record_cuda_graph\s*=?\s*(?:\*/\s*)?false\b", prev_raw))
                if not untracked_graph and not re.search(r"\b(?:perf::state\(\)|ps)\s*\.\s*note\s*\(", window):
                    out.append(
                        Finding(
                            rel,
                            ln,
                            "silent-graph-fallback",
                            "GraphReplay::fallback branch without perf::state().note(...) telemetry",
                        )
                    )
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
        if rel.startswith("native/src/engine/media") and FFMPEG_SHORTEST_RE.search(no_comment):
            out.append(
                Finding(
                    rel,
                    ln,
                    "ffmpeg-shortest-truncation",
                    '"-shortest" in engine/media drops trailing video frames when audio is shorter than video; '
                    "trim audio input with rational -t instead",
                )
            )
    if model_leak_hits:
        cap = MODEL_LEAK_LEGACY_ALLOWLIST.get(rel, 0)
        if len(model_leak_hits) > cap:
            out.extend(model_leak_hits[cap:])
    if raw_mem_hits:
        out.extend(raw_mem_hits)
    if opt_data_hits:
        cap = OPT_DATA_MEMCPY_LEGACY_ALLOWLIST.get(rel, 0) if apply_allowlist else 0
        if len(opt_data_hits) > cap:
            out.extend(opt_data_hits[cap:])
    out.extend(find_unchecked_cuda_calls(rel, masked, lines))
    out.extend(find_model_fastpath_hazards(rel, masked, lines, family_arena_names=family_arena_names))
    out.extend(find_static_gpu_buffers(rel, masked, lines))
    out.extend(find_dispatch_monotonicity_hazards(rel, masked, lines, device_ranges=dev_spans))
    return out


def scan_tree(root: Path = ROOT, check_stale_allowlists: bool | None = None) -> tuple[list[Finding], dict[str, int]]:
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
    globals_by_name: dict[str, list[str]] = {}
    for rel_f, fns_f in funcs_by_file.items():
        for fn in fns_f:
            if fn.kind == "__global__":
                globals_by_name.setdefault(fn.name, []).append(rel_f)
    pdl_globals: set[tuple[str, str]] = set()

    family_arenas: dict[str, set[str]] = {}
    for _, rel in files:
        parts = Path(rel).parts
        if len(parts) >= 4 and parts[0:3] == ("native", "src", "models") and parts[3] != "common":
            if rel.endswith((".h", ".hpp")):
                family_arenas.setdefault(parts[3], set()).update(
                    m.group(1) for m in ARENA_DECL_RE.finditer(masked_by_file[rel])
                )

    model_name_re = _build_model_name_leak_re(root)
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
                model_name_re=model_name_re,
            )
        )

        if path.suffix in {".cu", ".cuh"}:
            findings.extend(
                find_cuda_kernel_hazards(
                    rel,
                    funcs_by_file[rel],
                    cf_by_file[rel],
                    masked_by_file[rel],
                    raw_lines_by_file[rel],
                )
            )
            findings.extend(
                find_msvc_nested_lambda_captures(
                    rel, masked_by_file[rel], raw_lines_by_file[rel], device_ranges=dev_spans
                )
            )

        if (
            path.suffix in {".cu", ".cuh"}
            and rel != "native/src/kernels/common/pdl.cuh"
            and ("pdl_launch" in masked_by_file[rel] or "launch_pdl" in masked_by_file[rel])
        ):
            raw_lines = raw_lines_by_file[rel]
            masked_lines = masked_by_file[rel].splitlines()
            for callee, start_ln, end_ln, args in parse_pdl_launch_calls(masked_by_file[rel]):
                if any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1)):
                    continue
                enable_idx = 4 if callee == "launch_pdl" else 5
                if re.fullmatch(r"(?:false|0)", args[enable_idx].strip()):
                    continue
                kname = extract_kernel_name(args[0])
                resolved = resolve_local_kernel_alias(masked_lines, start_ln, kname)
                if resolved != kname:
                    kname = resolved
                has_wait = wait_by_file.get((rel, kname), wait_global.get(kname, False))
                cands = globals_by_name.get(kname, [])
                if rel in cands:
                    pdl_globals.add((rel, kname))
                else:
                    cuh_cands = [r for r in cands if r.endswith(".cuh")]
                    for r in cuh_cands or cands:
                        pdl_globals.add((r, kname))
                if not has_wait:
                    findings.append(
                        Finding(
                            rel,
                            start_ln,
                            "pdl-missing-wait",
                            f"{callee}({kname}, ...) enables PDL but kernel lacks pdl_wait()/pdl_wait_fenced()",
                        )
                    )

    pdl_ldg_counts: dict[str, int] = {}
    for rel, fns in sorted(funcs_by_file.items()):
        if rel in {"native/src/kernels/common/pdl.cuh", "native/src/kernels/common/l2.cuh"}:
            continue
        pdl_in_file = [fn for fn in fns if fn.kind == "__global__" and (rel, fn.name) in pdl_globals]
        if not pdl_in_file:
            continue
        dev_by_name: dict[str, list[CudaFunc]] = {}
        for fn in fns:
            if fn.kind == "__device__":
                dev_by_name.setdefault(fn.name, []).append(fn)
        checked: list[CudaFunc] = list(pdl_in_file)
        seen_dev: set[str] = set()
        queue: deque[str] = deque(sorted({c for fn in pdl_in_file for c in fn.callees}))
        while queue:
            dname = queue.popleft()
            if dname in seen_dev or dname not in dev_by_name:
                continue
            seen_dev.add(dname)
            for dfn in dev_by_name[dname]:
                checked.append(dfn)
                for callee in sorted(dfn.callees):
                    if callee not in seen_dev:
                        queue.append(callee)
        mk_lines = masked_by_file[rel].splitlines()
        raw_lines = raw_lines_by_file[rel]
        seen_lines: set[int] = set()
        file_pdl_hits: list[Finding] = []
        for fn in checked:
            for ln in range(fn.start_line, fn.end_line + 1):
                if ln in seen_lines or ln - 1 >= len(mk_lines):
                    continue
                if is_allowed(raw_lines, ln - 1):
                    continue
                if m := PDL_NONCOHERENT_LDG_RE.search(mk_lines[ln - 1]):
                    seen_lines.add(ln)
                    file_pdl_hits.append(
                        Finding(
                            rel,
                            ln,
                            "pdl-noncoherent-ldg",
                            f"{m.group(1)}() inside PDL-launched {fn.kind} {fn.name}(); "
                            "use pdl_load_gpu_relaxed_* for mutable inter-kernel buffers or "
                            "ld_ro_weight_* for immutable weights",
                        )
                    )
        file_pdl_hits.sort(key=lambda f: f.line)
        pdl_ldg_counts[rel] = len(file_pdl_hits)
        cap = PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.get(rel, 0)
        if len(file_pdl_hits) > cap:
            findings.extend(file_pdl_hits[cap:])

    findings.extend(find_family_tree_hazards(masked_by_file, raw_lines_by_file))

    for tests_root in (root / "native" / "tests", root / "tests"):
        if not tests_root.is_dir():
            continue
        for path in sorted(tests_root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            _, mk = strip_comments_and_mask(text)
            findings.extend(find_silent_skip_test_loops(rel, mk, text.splitlines()))

    check_stale = check_stale_allowlists if check_stale_allowlists is not None else (root.resolve() == ROOT)
    if check_stale:
        scanned_rels = {rel for _, rel in files}
        for allow_rel, cap in sorted(MODEL_LEAK_LEGACY_ALLOWLIST.items()):
            if allow_rel not in scanned_rels:
                findings.append(
                    Finding(
                        allow_rel,
                        1,
                        "stale-model-leak-allowlist",
                        "deleted/renamed file still listed in MODEL_LEAK_LEGACY_ALLOWLIST; remove stale entry",
                    )
                )
            else:
                hits = _count_model_leak_hits(
                    allow_rel,
                    raw_lines_by_file[allow_rel],
                    cf_by_file[allow_rel].split("\n"),
                    masked_by_file[allow_rel].split("\n"),
                    model_name_re,
                )
                if hits < cap:
                    findings.append(
                        Finding(
                            allow_rel,
                            1,
                            "stale-model-leak-allowlist",
                            f"file now has {hits} model-leak-identifier hits (< cap {cap}); tighten or remove MODEL_LEAK_LEGACY_ALLOWLIST entry",
                        )
                    )
        for allow_rel, cap in sorted(PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST.items()):
            hits = pdl_ldg_counts.get(allow_rel, 0)
            if allow_rel not in scanned_rels or hits < cap:
                findings.append(
                    Finding(
                        allow_rel,
                        1,
                        "stale-pdl-ldg-allowlist",
                        f"file now has {hits} pdl-noncoherent-ldg hits (< cap {cap}); tighten or remove PDL_NONCOHERENT_LDG_LEGACY_ALLOWLIST entry",
                    )
                )
        for allow_rel, cap in sorted(OPT_DATA_MEMCPY_LEGACY_ALLOWLIST.items()):
            if allow_rel not in scanned_rels:
                findings.append(
                    Finding(
                        allow_rel,
                        1,
                        "stale-opt-data-allowlist",
                        "deleted/renamed file still listed in OPT_DATA_MEMCPY_LEGACY_ALLOWLIST; remove stale entry",
                    )
                )
            else:
                hits = sum(
                    1
                    for f in scan_file(
                        root / allow_rel,
                        root=root,
                        lines=raw_lines_by_file[allow_rel],
                        comment_free=cf_by_file[allow_rel],
                        masked=masked_by_file[allow_rel],
                        model_name_re=model_name_re,
                        apply_allowlist=False,
                    )
                    if f.rule == "unguarded-optional-data" and "->data()/.value().data()" in f.message
                )
                if hits < cap:
                    findings.append(
                        Finding(
                            allow_rel,
                            1,
                            "stale-opt-data-allowlist",
                            f"file now has {hits} unguarded-optional-data hits (< cap {cap}); tighten or remove OPT_DATA_MEMCPY_LEGACY_ALLOWLIST entry",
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
