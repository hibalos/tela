#!/usr/bin/env python3
"""Cross-Release JSON Parameter-Matrix GPU Gate for Tela (Schema v2).

Supports tiered canonical-scene runs (`--tier quick|release`), per-case GPU lock
wrapping (`--guard-cmd "sfumato-guard gpu"`), NVML exclusive-GPU checks, full
video+audio decode/mux integrity (`nb_read_frames`, RGB24 Laplacian/PSNR noise
floor, Hann-Welch 40 Hz audio comb PSD), heterogeneous hardware descriptors,
`xfail_until_wave` promotion, and fail-closed same-silicon `--compare-baseline`
+ `--hwm-baseline` dual ratchets.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compare_latents as cl  # noqa: E402

SCHEMA_VERSION = 2

DEFAULT_RATCHET_POLICY: dict[str, float] = {
    "max_dit_ratio": 1.05,
    "max_total_ratio": 1.10,
    "max_wall_ratio": 1.10,
    "max_vram_ratio": 1.05,
    "max_rss_ratio": 1.05,
    "max_comb_40hz_delta_db": 1.5,
    "max_laplacian_ratio": 1.35,
    "min_psnr_same_quant_db": 34.0,
    "min_psnr_quant_parity_db": 26.0,
    "min_luma_std": 1.0,
    "min_chroma_std": 1.0,
    "min_audio_rms_dbfs": -60.0,
    "max_vram_leak_mb": 0.0,
    "max_orphans": 0,
    "max_heap_parks": 0,
}

CASE_ALLOWED_WARN_PREFIXES: dict[str, tuple[str, ...]] = {
    "A3_h3_ugc_cara_quant_parity": ("cuda_graph=OFF(streamed_blocks)",),
    "C1_h3_tight_12g_streaming": ("cuda_graph=OFF(streamed_blocks)", "heap_parks=", "text_evictions="),
    "h3_ref2va_tight_ram_cgroup": ("text_evictions=", "heap_parks="),
    "h3_ref2va_ram_budget_24gb": ("text_evictions=", "heap_parks="),
    "relayvsr_x2_tight_vram": ("cuda_graph=OFF(streamed_blocks)", "heap_parks="),
    "h3_controlnet_8gb_65f": ("cuda_graph=OFF(streamed_blocks)", "heap_parks=", "text_evictions="),
}

_H3_REF2VA_BASE: tuple[str, ...] = (
    "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced",
    "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0",
)
_H3_IMAGE_BASE: tuple[str, ...] = (
    "--quant", "dit=w4a8", "--quant", "text=int8", "--lora", "none", "--image-vae", "auto",
    "--spark", "on", "--size", "3552x4736", "--frames", "1", "--audio", "none",
)


def _spec(
    cid: str,
    *,
    family: str,
    tiers: tuple[str, ...],
    scene: str,
    required_slots: tuple[str, ...],
    optional_slots: tuple[str, ...] = (),
    args: tuple[str, ...],
    opt_args: tuple[tuple[str, tuple[str, ...]], ...] = (),
    quant: str,
    lora_mode: str,
    spark: str,
    vram_budget: str = "auto",
    ram_budget: str = "auto",
    decode_mode: str = "full_mux",
    compare_mode: str = "tight",
    save_request: bool = False,
    quant_pair: bool = False,
    replay_mem_check: bool = False,
    extend_chain: bool = False,
    extend_overlap_frames: int = 5,
    serve_soak: bool = False,
    min_vram_gib: int = 12,
    resident_min_vram_gib: int = 24,
    min_ram_gib: int = 16,
    required_cc: int = 86,
    supported_os: tuple[str, ...] = ("linux", "windows"),
    xfail_until_wave: int = 0,
    expected_frames: int | None = None,
    fps: float = 24.0,
    audio_mode: str = "forced",
    ram_cap_mode: str = "none",
) -> dict[str, Any]:
    return {
        "id": cid,
        "family": family,
        "tiers": tiers,
        "scene": scene,
        "required_slots": required_slots,
        "optional_slots": optional_slots,
        "args": args,
        "opt_args": opt_args,
        "compare_mode": compare_mode,
        "save_request": save_request,
        "quant_pair": quant_pair,
        "replay_mem_check": replay_mem_check,
        "extend_chain": extend_chain,
        "extend_overlap_frames": extend_overlap_frames,
        "serve_soak": serve_soak,
        "min_vram_gib": min_vram_gib,
        "resident_min_vram_gib": resident_min_vram_gib,
        "min_ram_gib": min_ram_gib,
        "required_cc": required_cc,
        "supported_os": supported_os,
        "xfail_until_wave": xfail_until_wave,
        "expected_frames": expected_frames,
        "fps": fps,
        "audio_mode": audio_mode,
        "ram_cap_mode": ram_cap_mode,
        "params": {
            "model_family": family,
            "quant": quant,
            "lora_mode": lora_mode,
            "spark": spark,
            "vram_budget": vram_budget,
            "ram_budget": ram_budget,
            "decode_mode": decode_mode,
        },
    }


CASE_SPECS: tuple[dict[str, Any], ...] = (
    # --- Preserved Existing Gates (never dropped) ---
    _spec(
        "A1_h3_ref2va_crush_int8", family="h3", tiers=("quick", "release"),
        scene="Scene 1 · 2 · crush (Ref2VA, seed 1489)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", decode_mode="off",
        save_request=True, audio_mode="none",
    ),
    _spec(
        "A2_h3_ref2va_nightcar_int8", family="h3", tiers=("release",),
        scene="Scene 2 · 3 · Night Car (Ref2VA, seed 1490)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_nightcar", "prompt_02_nightcar"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_nightcar}", "--prompt", "@{prompt_02_nightcar}", "--seed", "1490"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", decode_mode="off",
        save_request=True, audio_mode="none",
    ),
    _spec(
        "A3_h3_ugc_cara_quant_parity", family="h3", tiers=("quick", "release"),
        scene="Scene 4 · Cara Bed Whisper (INT8 vs quantized DiT parity, seed 42)",
        required_slots=("h3_ckpt", "h3_ckpt_quant", "cara_face", "prompt_04_cara"),
        optional_slots=("pika_lora", "realism_lora"),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--ref", "{cara_face}", "--ref-tokens", "full", "--prompt", "@{prompt_04_cara}", "--size", "736x1312", "--frames", "73", "--audio", "generate", "--seed", "42"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0:branch")), ("realism_lora", ("--lora", "{realism_lora}:1.0:branch"))),
        quant="dit=int8_vs_w4a8,text=int8", lora_mode="branch", spark="on", decode_mode="off",
        compare_mode="quant", save_request=True, quant_pair=True, audio_mode="none",
    ),
    _spec(
        "B1_h3_image_diner_16mp", family="h3_image", tiers=("quick", "release"),
        scene="H3-Image 1 · ig_01_diner_cara (16.82 MP W4A8, seed 101)",
        required_slots=("h3_image_ckpt", "cara_face", "prompt_05_diner"),
        args=("--checkpoint", "{h3_image_ckpt}", *_H3_IMAGE_BASE, "--ref", "{cara_face}:640x768", "--prompt", "@{prompt_05_diner}", "--seed", "101"),
        quant="dit=w4a8,text=int8", lora_mode="none", spark="on", decode_mode="off",
        save_request=True, audio_mode="none",
    ),
    _spec(
        "B2_h3_image_t2i_16mp", family="h3_image", tiers=("release",),
        scene="H3-Image 5 · ig_03_golden_hallway_t2i (16.82 MP W4A8 T2I, seed 303)",
        required_slots=("h3_image_ckpt", "prompt_09_hallway_t2i"),
        args=("--checkpoint", "{h3_image_ckpt}", *_H3_IMAGE_BASE, "--prompt", "@{prompt_09_hallway_t2i}", "--seed", "303"),
        quant="dit=w4a8,text=int8", lora_mode="none", spark="on", decode_mode="off",
        save_request=True, audio_mode="none",
    ),
    _spec(
        "C1_h3_tight_12g_streaming", family="h3", tiers=("release",),
        scene="Scene 1 · 2 · crush under --vram-budget 12gb streaming",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--vram-budget", "12gb", "--strict-fastpath", "off"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", vram_budget="12gb", decode_mode="off",
        resident_min_vram_gib=24, audio_mode="none",
    ),
    _spec(
        "D1_ideogram4_decode_off", family="ideogram4", tiers=("release",),
        scene="Ideogram 4.6 --decode=off latent parity (1024x1024, seed 101)",
        required_slots=("ideogram4_ckpt", "prompt_09_hallway_t2i"),
        optional_slots=("ideogram4_vae", "ideogram4_text_encoder"),
        args=("--checkpoint", "{ideogram4_ckpt}", "--prompt", "@{prompt_09_hallway_t2i}", "--size", "1024x1024", "--seed", "101"),
        opt_args=(("ideogram4_vae", ("--vae", "{ideogram4_vae}")), ("ideogram4_text_encoder", ("--text-encoder", "{ideogram4_text_encoder}"))),
        quant="dit=int8", lora_mode="none", spark="n/a", decode_mode="off", audio_mode="none",
    ),
    _spec(
        "E1_mem_leak_and_request_replay", family="h3", tiers=("quick", "release"),
        scene="profile_mem 0 MiB VRAM leak + --request replay latent parity",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", decode_mode="off",
        save_request=True, replay_mem_check=True, audio_mode="none",
    ),
    # --- Schema v2 Full-Decode + Mux & LoRA/Quant Parameter Matrix ---
    _spec(
        "h3_ref2va_int8_spark_off", family="h3", tiers=("quick", "release"),
        scene="Scene 1 · 2 · crush full decode+mux (INT8, canonical Pika LoRA + knots, spark off)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced", "--spark", "off", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--strict-fastpath", "on"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8,vae-video-dec=bf16", lora_mode="fold", spark="off", decode_mode="full_mux",
        expected_frames=73, audio_mode="forced",
    ),
    _spec(
        "h3_ref2va_int8_spark_on", family="h3", tiers=("quick", "release"),
        scene="Scene 1 · 2 · crush full decode+mux (INT8, fold LoRA, spark on)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced", "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8,vae-video-dec=bf16", lora_mode="fold", spark="on", decode_mode="full_mux",
        expected_frames=73, audio_mode="forced",
    ),
    _spec(
        "h3_ref2va_int8_lora_branch", family="h3", tiers=("release",),
        scene="Scene 4 · Cara Bed Whisper full decode+mux (INT8, branch LoRA, spark on)",
        required_slots=("h3_ckpt", "cara_face", "prompt_04_cara", "pika_lora"),
        optional_slots=("realism_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--lora", "{pika_lora}:1.0:branch", "--ref", "{cara_face}", "--ref-tokens", "full", "--prompt", "@{prompt_04_cara}", "--size", "736x1312", "--frames", "73", "--audio", "generate", "--spark", "on", "--seed", "42"),
        opt_args=(("realism_lora", ("--lora", "{realism_lora}:1.0:branch")),),
        quant="dit=int8,text=int8,vae-video-dec=bf16", lora_mode="branch", spark="on", decode_mode="full_mux",
        expected_frames=73, audio_mode="generate",
    ),
    _spec(
        "h3_ref2va_int8_vae_int8", family="h3", tiers=("release",),
        scene="Scene 1 · 2 · crush full decode+mux (INT8 DiT + INT8 video VAE decoder, canonical Pika LoRA + knots)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--quant", "vae-video-dec=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced", "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8,vae-video-dec=int8", lora_mode="fold", spark="on", decode_mode="full_mux",
        expected_frames=73, audio_mode="forced",
    ),
    _spec(
        "h3_ref2va_bf16_canonical", family="h3", tiers=("release",),
        scene="Scene 1 · 2 · crush full decode+mux (BF16 DiT, canonical Pika LoRA + knots, spark on)",
        required_slots=("h3_ckpt_bf16", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt_bf16}", "--quant", "dit=bf16", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced", "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=bf16,text=int8,vae-video-dec=bf16", lora_mode="fold", spark="on", decode_mode="full_mux",
        min_vram_gib=24, resident_min_vram_gib=48, expected_frames=73, audio_mode="forced",
    ),
    _spec(
        "h3_fl2va_w4a8_turbo8", family="h3", tiers=("quick", "release"),
        scene="Scene 4 · Cara Bed Whisper FL2VA W4A8 turbo8 (gates #523 40 Hz audio comb)",
        required_slots=("h3_ckpt_quant", "cara_face", "prompt_04_cara"),
        optional_slots=("turbo8_lora",),
        args=("--checkpoint", "{h3_ckpt_quant}", "--quant", "dit=w4a8", "--quant", "text=int8", "--ref", "{cara_face}", "--ref-tokens", "full", "--prompt", "@{prompt_04_cara}", "--size", "736x1312", "--frames", "73", "--audio", "generate", "--spark", "on", "--seed", "42"),
        opt_args=(("turbo8_lora", ("--lora", "{turbo8_lora}:1.0:branch")),),
        quant="dit=w4a8,text=int8,vae-video-dec=bf16", lora_mode="branch", spark="on", decode_mode="full_mux",
        compare_mode="quant", expected_frames=73, audio_mode="generate", xfail_until_wave=2,
    ),
    _spec(
        "h3_int8_mixed_scale_dtype", family="h3", tiers=("release",),
        scene="Scene 1 · mixed-scale-dtype INT8 checkpoint loader parity (gates #525, canonical Pika LoRA + knots)",
        required_slots=("h3_ckpt_mixed_scale", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt_mixed_scale}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "73", "--audio", "forced", "--spark", "on", "--knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8(mixed_scale),text=int8", lora_mode="fold", spark="on", decode_mode="full_mux",
        expected_frames=73, audio_mode="forced", xfail_until_wave=2,
    ),
    _spec(
        "h3_ref2va_tight_ram_cgroup", family="h3", tiers=("release",),
        scene="Scene 1 · 2 · crush under Linux cgroup v2 tight host RAM cap (gates #497/#501/#502)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", ram_budget="cgroup_v2", decode_mode="full_mux",
        supported_os=("linux",), expected_frames=73, audio_mode="forced", ram_cap_mode="cgroup_v2", xfail_until_wave=4,
    ),
    _spec(
        "h3_ref2va_ram_budget_24gb", family="h3", tiers=("release",),
        scene="Scene 1 · 2 · crush cross-platform --ram-budget 24gb streaming decode (gates #497/#502)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", *_H3_REF2VA_BASE, "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489", "--ram-budget", "{ram_budget_flag}"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", ram_budget="24gb", decode_mode="full_mux",
        expected_frames=73, audio_mode="forced", ram_cap_mode="ram_budget_flag", xfail_until_wave=4,
    ),
    _spec(
        "h3_extend_latent_chain_decode", family="h3", tiers=("release",),
        scene="Scene 1 · 2-segment .safetensors --extend:5 + continuous tela decode (22+22-5=39f)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.57mp", "--frames", "22", "--audio", "forced", "--spark", "on", "--spark-min-rows", "0", "--ref", "{dama_sheet}:0.57mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", decode_mode="extend_decode",
        extend_chain=True, extend_overlap_frames=5, expected_frames=39, audio_mode="forced",
    ),
    _spec(
        "h3_stage2_split_upscale", family="h3", tiers=("release",),
        scene="Scene 1 · stage-2 split latent upscaler :spark-warmup=0 (gates #531)",
        required_slots=("h3_ckpt", "h3_latent_upscaler", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.92mp", "--frames", "22", "--audio", "forced", "--spark", "on", "--spark-min-rows", "0", "--steps", "6", "--latent-upscaler", "{h3_latent_upscaler}:4+2:spark-warmup=0", "--ref", "{dama_sheet}:0.92mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="split:warmup=0", decode_mode="full_mux",
        expected_frames=22, audio_mode="forced", xfail_until_wave=2,
    ),
    _spec(
        "h3_codecopsd_image_only", family="h3", tiers=("release",),
        scene="Scene 3 · La Dama Milan Café image-only --ref-tokens codec (gates #503)",
        required_slots=("h3_ckpt", "codecopsd_lora", "dama_sheet", "prompt_03_milan"),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--lora", "{codecopsd_lora}:1.0:ref", "--ref", "{dama_sheet}:736x1024", "--ref-tokens", "codec", "--prompt", "@{prompt_03_milan}", "--width", "736", "--height", "1024", "--frames", "22", "--audio", "generate", "--spark", "on", "--spark-min-rows", "0", "--seed", "1494"),
        quant="dit=int8,text=int8", lora_mode="ref", spark="on", decode_mode="full_mux",
        expected_frames=22, audio_mode="generate", xfail_until_wave=2,
    ),
    _spec(
        "h3_image_int8", family="h3_image", tiers=("release",),
        scene="H3-Image 1 · ig_01_diner_cara full PNG decode (INT8, seed 101)",
        required_slots=("h3_image_ckpt_int8", "cara_face", "prompt_05_diner"),
        args=("--checkpoint", "{h3_image_ckpt_int8}", "--quant", "dit=int8", "--quant", "text=int8", "--lora", "none", "--image-vae", "auto", "--spark", "on", "--size", "3552x4736", "--frames", "1", "--audio", "none", "--ref", "{cara_face}:640x768", "--prompt", "@{prompt_05_diner}", "--seed", "101"),
        quant="dit=int8,text=int8", lora_mode="none", spark="on", decode_mode="png",
        expected_frames=1, audio_mode="none",
    ),
    _spec(
        "ideogram4_int8", family="ideogram4", tiers=("release",),
        scene="Ideogram 4.6 full PNG decode (INT8, 1024x1024, seed 101)",
        required_slots=("ideogram4_ckpt", "prompt_09_hallway_t2i"),
        optional_slots=("ideogram4_vae", "ideogram4_text_encoder"),
        args=("--checkpoint", "{ideogram4_ckpt}", "--quant", "dit=int8", "--prompt", "@{prompt_09_hallway_t2i}", "--size", "1024x1024", "--seed", "101"),
        opt_args=(("ideogram4_vae", ("--vae", "{ideogram4_vae}")), ("ideogram4_text_encoder", ("--text-encoder", "{ideogram4_text_encoder}"))),
        quant="dit=int8", lora_mode="none", spark="n/a", decode_mode="png",
        expected_frames=1, audio_mode="none",
    ),
    _spec(
        "relayvsr_x2_short_audio", family="relayvsr", tiers=("quick", "release"),
        scene="RelayVSR x2 full decode+mux with audio 0.5s shorter than video (gates #527 & #514)",
        required_slots=("relayvsr_clip_short_audio",),
        args=("-i", "{relayvsr_clip_short_audio}", "--upscaler", "relayvsr:quant=int8", "--seed", "42"),
        quant="upscaler=int8", lora_mode="none", spark="n/a", decode_mode="full_mux",
        min_vram_gib=8, resident_min_vram_gib=12, expected_frames=None, audio_mode="forced", xfail_until_wave=2,
    ),
    _spec(
        "relayvsr_x2_long_audio", family="relayvsr", tiers=("release",),
        scene="RelayVSR x2 full decode+mux with audio 2.0s longer than video (gates audio tail cap)",
        required_slots=("relayvsr_clip_long_audio",),
        args=("-i", "{relayvsr_clip_long_audio}", "--upscaler", "relayvsr:quant=int8", "--seed", "42"),
        quant="upscaler=int8", lora_mode="none", spark="n/a", decode_mode="full_mux",
        min_vram_gib=8, resident_min_vram_gib=12, expected_frames=None, audio_mode="forced",
    ),
    _spec(
        "relayvsr_x2_tight_vram", family="relayvsr", tiers=("release",),
        scene="RelayVSR x2 streamed under --vram-budget 8gb (gates #514 streaming parity)",
        required_slots=("relayvsr_clip_short_audio",),
        args=("-i", "{relayvsr_clip_short_audio}", "--upscaler", "relayvsr:quant=int8", "--vram-budget", "8gb", "--seed", "42"),
        quant="upscaler=int8", lora_mode="none", spark="n/a", vram_budget="8gb", decode_mode="full_mux",
        min_vram_gib=8, resident_min_vram_gib=12, expected_frames=None, audio_mode="forced", xfail_until_wave=2,
    ),
    _spec(
        "seedvr2_x2_canonical", family="seedvr2", tiers=("release",),
        scene="SeedVR2 x2 canonical full decode+mux",
        required_slots=("guide_crush",),
        args=("-i", "{guide_crush}", "--upscaler", "seedvr2:quant=int8", "--seed", "42"),
        quant="upscaler=int8", lora_mode="none", spark="n/a", decode_mode="full_mux",
        min_vram_gib=12, resident_min_vram_gib=24, expected_frames=73, audio_mode="forced",
    ),
    _spec(
        "h3_controlnet_8gb_65f", family="h3", tiers=("release",),
        scene="H3 ControlNet 65f under --vram-budget 8gb streaming ring parity (gates #465)",
        required_slots=("h3_ckpt", "controlnet_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        args=("--checkpoint", "{h3_ckpt}", "--controlnet", "{controlnet_ckpt}", "--control", "{guide_crush}", "--quant", "dit=int8", "--quant", "text=int8", "--size", "0.57mp", "--frames", "65", "--audio", "forced", "--vram-budget", "8gb", "--ref", "{dama_sheet}:0.57mp", "--ref", "{guide_crush}", "--prompt", "@{prompt_01_crush}", "--seed", "1489"),
        quant="dit=int8,text=int8", lora_mode="none", spark="on", vram_budget="8gb", decode_mode="full_mux",
        min_vram_gib=8, resident_min_vram_gib=24, expected_frames=65, audio_mode="forced", xfail_until_wave=5,
    ),
    _spec(
        "serve_v2_soak_gpu", family="h3", tiers=("release",),
        scene="Server v2 real-GPU soak (--start-free multi-cycle Ref2VA + SSE /events + /content + ffprobe + DELETE + POST /free park/reload + 0 MiB VRAM drift + /metrics + SIGTERM drain)",
        required_slots=("h3_ckpt", "dama_sheet", "guide_crush", "prompt_01_crush"),
        optional_slots=("pika_lora",),
        args=("--checkpoint", "{h3_ckpt}", "--quant", "dit=int8", "--quant", "text=int8", "--start-free"),
        opt_args=(("pika_lora", ("--lora", "{pika_lora}:1.0")),),
        quant="dit=int8,text=int8", lora_mode="fold", spark="on", decode_mode="serve_soak",
        serve_soak=True, expected_frames=73, audio_mode="forced",
    ),
)

PERF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def _strip_suffix_float(raw: str, suffix: str) -> float | None:
    try:
        return float(raw[: -len(suffix)] if suffix and raw.endswith(suffix) else raw)
    except ValueError:
        return None


def _file_sha256(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "unknown"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_tela_version() -> str:
    for name in ("version.h", "engine.h"):
        hdr = ROOT / "native" / "include" / "tela" / name
        if hdr.is_file():
            m = re.search(r'#define\s+TELA_VERSION\s+"([^"]+)"', hdr.read_text(encoding="utf-8", errors="replace"))
            if m:
                return m.group(1)
    return "unknown"


def _host_ram_total_mib() -> int:
    if sys.platform.startswith("linux"):
        try:
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemTotal:"):
                    kib = int(ln.split()[1])
                    return kib // 1024
        except OSError:
            pass
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MemoryStatusEx()
            st.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullTotalPhys // (1024 * 1024))
        except (AttributeError, OSError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        pgsz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and pgsz > 0:
            return (pages * pgsz) // (1024 * 1024)
    except (AttributeError, ValueError, OSError):
        pass
    return 0


def probe_gpu_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "gpu_name": "unknown",
        "sm_arch": "unknown",
        "vram_total_mib": 0,
        "driver_version": "unknown",
        "cuda_version": "unknown",
    }
    smi = shutil.which("nvidia-smi")
    if not smi:
        return meta
    try:
        q = subprocess.run(
            [smi, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10.0, check=False,
        )
        if q.returncode == 0 and q.stdout.strip():
            parts = [p.strip() for p in q.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                meta["gpu_name"] = parts[0]
                cc_digits = parts[1].replace(".", "")
                if cc_digits.isdigit():
                    meta["sm_arch"] = f"sm_{cc_digits}"
                if parts[2].isdigit():
                    meta["vram_total_mib"] = int(parts[2])
                meta["driver_version"] = parts[3]
        banner = subprocess.run([smi], capture_output=True, text=True, timeout=10.0, check=False)
        if banner.returncode == 0:
            m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)", banner.stdout)
            if m:
                meta["cuda_version"] = m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return meta


def probe_competing_gpu_pids(ignore_pids: set[int] | None = None) -> list[int]:
    """Return active GPU compute PIDs other than this process / ignore_pids."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    skip = {os.getpid(), *(ignore_pids or ())}
    try:
        r = subprocess.run(
            [smi, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10.0, check=False,
        )
        if r.returncode != 0:
            return []
        pids: list[int] = []
        for ln in r.stdout.splitlines():
            s = ln.strip()
            if s.isdigit():
                pid = int(s)
                if pid not in skip:
                    pids.append(pid)
        return sorted(set(pids))
    except (OSError, subprocess.SubprocessError):
        return []


def collect_metadata(tela_bin: Path | None, page_cache: str = "warm") -> dict[str, Any]:
    gpu = probe_gpu_metadata()
    os_name = "windows" if os.name == "nt" else ("linux" if sys.platform.startswith("linux") else platform.system().lower())
    return {
        "schema_version": SCHEMA_VERSION,
        "git_sha": _git_rev(),
        "version": _read_tela_version(),
        "binary_sha256": _file_sha256(tela_bin),
        "cuda_version": gpu["cuda_version"],
        "driver_version": gpu["driver_version"],
        "gpu_name": gpu["gpu_name"],
        "sm_arch": gpu["sm_arch"],
        "vram_total_mib": gpu["vram_total_mib"],
        "host_ram_total_mib": _host_ram_total_mib(),
        "os": os_name,
        "page_cache": page_cache,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "zero_tuning_flags": True,
    }


def compute_tight_ram_targets(host_ram_mib: int) -> tuple[str, str]:
    """Compute dual-mode tight-RAM caps (Linux cgroup v2, cross-platform --ram-budget)."""
    host_gib = max(8, host_ram_mib // 1024) if host_ram_mib > 0 else 32
    cgroup_gib = max(4, min(28, int(0.8 * host_gib)))
    flag_gib = max(4, min(24, int(0.75 * host_gib)))
    return f"{cgroup_gib}G", f"{flag_gib}gb"


# --- Deterministic Media / Video / Audio Metric Calculators (Pure Stdlib) ---

def _goertzel_power(windowed: list[float], sample_rate: int, freq_hz: float) -> float:
    n = len(windowed)
    if n == 0:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / float(sample_rate)
    coeff = 2.0 * math.cos(omega)
    s0 = s1 = s2 = 0.0
    for x in windowed:
        s0 = x + coeff * s1 - s2
        s2 = s1
        s1 = s0
    real = s1 - s2 * math.cos(omega)
    imag = s2 * math.sin(omega)
    return real * real + imag * imag


def compute_audio_comb_40hz_db(
    samples: list[float],
    sample_rate: int = 32000,
    nfft: int = 8000,
    silent_floor_dbfs: float = -60.0,
) -> dict[str, Any]:
    """Hann-windowed Welch PSD with NFFT=8000 @ 32 kHz (4.0 Hz bin spacing, 50% overlap).

    comb_40hz_db = (1/10) * sum_{k=1..10} 10*log10(P(40k Hz) / median P(40k +- [8..16] Hz))
    Skips silent windows (< -60 dBFS). Pure stdlib Python (zero numpy dependency).
    """
    n_total = len(samples)
    if n_total == 0:
        return {"audio_comb_40hz_db": None, "audio_rms_dbfs": -120.0, "active_windows": 0, "total_windows": 0}
    overall_ms = sum(x * x for x in samples) / float(n_total)
    overall_rms_db = 10.0 * math.log10(max(overall_ms, 1e-12))

    if n_total < nfft:
        return {
            "audio_comb_40hz_db": None,
            "audio_rms_dbfs": round(overall_rms_db, 3),
            "active_windows": 0,
            "total_windows": 0,
        }

    hop = nfft // 2
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / float(nfft))) for i in range(nfft)]
    harmonics = [40.0 * k for k in range(1, 11)]
    flank_offsets = (-16.0, -12.0, -8.0, 8.0, 12.0, 16.0)
    all_freqs = sorted({f for h in harmonics for f in (h, *(h + off for off in flank_offsets))})

    psd_accum = {f: 0.0 for f in all_freqs}
    total_windows = 0
    active_windows = 0
    for start in range(0, n_total - nfft + 1, hop):
        total_windows += 1
        seg = samples[start : start + nfft]
        seg_ms = sum(x * x for x in seg) / float(nfft)
        seg_rms_db = 10.0 * math.log10(max(seg_ms, 1e-12))
        if seg_rms_db < silent_floor_dbfs:
            continue
        active_windows += 1
        win = [seg[i] * hann[i] for i in range(nfft)]
        for f in all_freqs:
            psd_accum[f] += _goertzel_power(win, sample_rate, f)

    if active_windows == 0:
        return {
            "audio_comb_40hz_db": None,
            "audio_rms_dbfs": round(overall_rms_db, 3),
            "active_windows": 0,
            "total_windows": total_windows,
        }

    ratios_db: list[float] = []
    eps = 1e-24
    for h in harmonics:
        p_harm = psd_accum[h] / float(active_windows)
        flanks = [psd_accum[h + off] / float(active_windows) for off in flank_offsets]
        med_flank = max(statistics.median(flanks), eps)
        ratios_db.append(10.0 * math.log10(max(p_harm, eps) / med_flank))

    return {
        "audio_comb_40hz_db": round(sum(ratios_db) / float(len(ratios_db)), 3),
        "audio_rms_dbfs": round(overall_rms_db, 3),
        "active_windows": active_windows,
        "total_windows": total_windows,
    }


def extract_audio_pcm_32k(media_path: Path) -> list[float] | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not media_path.is_file():
        return None
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "32000", "-f", "s16le", "pipe:1"],
        capture_output=True, check=False, timeout=60.0,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    n_samples = len(proc.stdout) // 2
    if n_samples == 0:
        return []
    ints = struct.unpack(f"<{n_samples}h", proc.stdout[: n_samples * 2])
    inv = 1.0 / 32768.0
    return [v * inv for v in ints]


def _decode_first_frame_rgb24(media_path: Path, width: int = 0, height: int = 0) -> tuple[bytes, int, int] | None:
    """Decode frame 0 of a video or image as packed RGB24 bytes."""
    if not media_path.is_file():
        return None
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    if width < 3 or height < 3:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return None
        vp = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(media_path)],
            capture_output=True, text=True, timeout=30.0, check=False,
        )
        if vp.returncode != 0:
            return None
        streams = (json.loads(vp.stdout) or {}).get("streams") or []
        if not streams:
            return None
        width = int(streams[0].get("width") or 0)
        height = int(streams[0].get("height") or 0)
        if width < 3 or height < 3:
            return None
    dec = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(media_path), "-frames:v", "1", "-vf", "format=rgb24", "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=60.0, check=False,
    )
    need = width * height * 3
    if dec.returncode != 0 or len(dec.stdout) < need:
        return None
    return dec.stdout[:need], width, height


def _stride_downsample_rgb24(rgb_bytes: bytes, width: int, height: int, step: int) -> tuple[bytes, int, int]:
    if step <= 1:
        return rgb_bytes[: width * height * 3], width, height
    new_h = (height + step - 1) // step
    new_w = (width + step - 1) // step
    buf = bytearray(new_w * new_h * 3)
    dst = 0
    row_stride = width * 3
    for r in range(0, height, step):
        ro = r * row_stride
        for c in range(0, width, step):
            so = ro + c * 3
            buf[dst : dst + 3] = rgb_bytes[so : so + 3]
            dst += 3
    return bytes(buf), new_w, new_h


def compute_frame_metrics_rgb24(
    rgb_bytes: bytes,
    width: int,
    height: int,
    ref_rgb_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Compute luma/chroma std, high-frequency Laplacian energy, and optional PSNR on RGB24 frame."""
    expected_len = width * height * 3
    if width < 3 or height < 3 or len(rgb_bytes) < expected_len:
        raise ValueError(f"invalid RGB24 frame buffer: {len(rgb_bytes)} bytes for {width}x{height}")

    # Optional vectorized numpy fast path (handles 16 MP frames in < 10 ms).
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None  # type: ignore[assignment]

    if np is not None:
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8, count=expected_len).reshape((height, width, 3)).astype(np.float64)
        r_c, g_c, b_c = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        y_arr = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        cb_arr = -0.168736 * r_c - 0.331264 * g_c + 0.5 * b_c + 128.0
        cr_arr = 0.5 * r_c - 0.418688 * g_c - 0.081312 * b_c + 128.0
        nan_inf_count = int((~np.isfinite(y_arr)).sum() + (~np.isfinite(cb_arr)).sum() + (~np.isfinite(cr_arr)).sum())
        luma_std = float(np.std(y_arr))
        chroma_std = float(max(np.std(cb_arr), np.std(cr_arr)))
        lap_arr = 4.0 * y_arr[1:-1, 1:-1] - y_arr[1:-1, :-2] - y_arr[1:-1, 2:] - y_arr[:-2, 1:-1] - y_arr[2:, 1:-1]
        laplacian_energy = float(np.mean(lap_arr * lap_arr))
        out: dict[str, Any] = {
            "luma_std": round(luma_std, 4),
            "chroma_std": round(chroma_std, 4),
            "laplacian_energy": round(laplacian_energy, 4),
            "nan_inf_count": nan_inf_count,
        }
        if ref_rgb_bytes is not None and len(ref_rgb_bytes) >= expected_len:
            ref_arr = np.frombuffer(ref_rgb_bytes, dtype=np.uint8, count=expected_len).reshape((height, width, 3)).astype(np.float64)
            mse = float(np.mean((arr - ref_arr) ** 2))
            psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
            ref_y = 0.299 * ref_arr[:, :, 0] + 0.587 * ref_arr[:, :, 1] + 0.114 * ref_arr[:, :, 2]
            ref_lap = 4.0 * ref_y[1:-1, 1:-1] - ref_y[1:-1, :-2] - ref_y[1:-1, 2:] - ref_y[:-2, 1:-1] - ref_y[2:, 1:-1]
            ref_lap_raw = float(np.mean(ref_lap * ref_lap))
            lap_ratio = 1.0 if (ref_lap_raw <= 1e-6 and laplacian_energy <= 1e-6) else (laplacian_energy / max(ref_lap_raw, 1e-6))
            out["frame_psnr_vs_baseline"] = round(psnr, 3)
            out["laplacian_ratio_vs_baseline"] = round(lap_ratio, 4)
        return out

    # Pure-stdlib path: bound pixel work for multi-megapixel PNGs (e.g. 16 MP H3-Image) via deterministic stride.
    n_pix_raw = width * height
    if n_pix_raw > 262144:
        orig_w, orig_h = width, height
        step = max(2, math.isqrt(n_pix_raw // 262144))
        rgb_bytes, width, height = _stride_downsample_rgb24(rgb_bytes, orig_w, orig_h, step)
        if ref_rgb_bytes is not None and len(ref_rgb_bytes) >= expected_len:
            ref_rgb_bytes, _, _ = _stride_downsample_rgb24(ref_rgb_bytes, orig_w, orig_h, step)
        expected_len = width * height * 3

    n_pix = width * height
    y_plane = [0.0] * n_pix
    cb_sum = cb_sq = cr_sum = cr_sq = y_sum = y_sq = 0.0
    nan_inf_count = 0
    for idx in range(n_pix):
        off = idx * 3
        r = float(rgb_bytes[off])
        g = float(rgb_bytes[off + 1])
        b = float(rgb_bytes[off + 2])
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
        if not (math.isfinite(y) and math.isfinite(cb) and math.isfinite(cr)):
            nan_inf_count += 1
        y_plane[idx] = y
        y_sum += y
        y_sq += y * y
        cb_sum += cb
        cb_sq += cb * cb
        cr_sum += cr
        cr_sq += cr * cr

    inv_n = 1.0 / float(n_pix)
    luma_std = math.sqrt(max(0.0, y_sq * inv_n - (y_sum * inv_n) ** 2))
    cb_std = math.sqrt(max(0.0, cb_sq * inv_n - (cb_sum * inv_n) ** 2))
    cr_std = math.sqrt(max(0.0, cr_sq * inv_n - (cr_sum * inv_n) ** 2))
    chroma_std = max(cb_std, cr_std)

    lap_sum = 0.0
    lap_cnt = (height - 2) * (width - 2)
    for r in range(1, height - 1):
        row_off = r * width
        for c in range(1, width - 1):
            i = row_off + c
            lap = 4.0 * y_plane[i] - y_plane[i - 1] - y_plane[i + 1] - y_plane[i - width] - y_plane[i + width]
            lap_sum += lap * lap
    laplacian_energy = lap_sum / float(max(1, lap_cnt))

    out = {
        "luma_std": round(luma_std, 4),
        "chroma_std": round(chroma_std, 4),
        "laplacian_energy": round(laplacian_energy, 4),
        "nan_inf_count": nan_inf_count,
    }

    if ref_rgb_bytes is not None and len(ref_rgb_bytes) >= expected_len:
        mse_sum = 0.0
        for i in range(expected_len):
            d = float(rgb_bytes[i]) - float(ref_rgb_bytes[i])
            mse_sum += d * d
        mse = mse_sum / float(expected_len)
        psnr = 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
        ref_m = compute_frame_metrics_rgb24(ref_rgb_bytes[:expected_len], width, height, ref_rgb_bytes=None)
        ref_lap_raw = float(ref_m["laplacian_energy"])
        if ref_lap_raw <= 1e-6 and laplacian_energy <= 1e-6:
            lap_ratio = 1.0
        else:
            lap_ratio = laplacian_energy / max(ref_lap_raw, 1e-6)
        out["frame_psnr_vs_baseline"] = round(psnr, 3)
        out["laplacian_ratio_vs_baseline"] = round(lap_ratio, 4)

    return out


def _probe_video_frame_count(media_path: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.is_file():
        return None
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json", str(media_path),
        ],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        streams = (json.loads(proc.stdout) or {}).get("streams") or []
    except json.JSONDecodeError:
        return None
    if not streams:
        return None
    raw = str(streams[0].get("nb_read_frames", ""))
    return int(raw) if raw.isdigit() else None


def _resolve_expected_frames(spec: dict[str, Any], manifest: dict[str, Any]) -> int | None:
    exp = spec.get("expected_frames")
    if exp is not None:
        return int(exp)
    args = spec.get("args") or ()
    for i, tok in enumerate(args):
        if tok == "-i" and i + 1 < len(args):
            m = re.fullmatch(r"\{([A-Za-z0-9_]+)\}", str(args[i + 1]))
            if m:
                slot = m.group(1)
                p = manifest.get(slot)
                if p is None and isinstance(manifest.get("assets"), dict):
                    p = manifest["assets"].get(slot)
                if p is not None:
                    return _probe_video_frame_count(Path(p))
    return None


def probe_media_integrity(
    media_path: Path,
    *,
    expected_frames: int | None = None,
    fps: float = 24.0,
    audio_mode: str = "forced",
) -> dict[str, Any]:
    """Audit decoded video/audio container using ffprobe `-count_frames` (NEVER `nb_frames`)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.is_file():
        return {"probed": False, "failures": [f"ffprobe or media missing: {media_path}"]}

    v_proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,duration,codec_name,width,height,avg_frame_rate",
            "-of", "json", str(media_path),
        ],
        capture_output=True, text=True, timeout=60.0, check=False,
    )
    if v_proc.returncode != 0:
        return {"probed": False, "failures": [f"ffprobe video failed: {v_proc.stderr.strip()}"]}
    v_streams = (json.loads(v_proc.stdout) or {}).get("streams") or []
    if not v_streams:
        return {"probed": False, "failures": ["no video stream found in output"]}
    vs = v_streams[0]
    nb_read = int(vs["nb_read_frames"]) if str(vs.get("nb_read_frames", "")).isdigit() else None
    v_dur = float(vs["duration"]) if vs.get("duration") not in (None, "N/A", "") else None
    resolved_codec = str(vs.get("codec_name") or "unknown")
    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)

    a_dur: float | None = None
    a_proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=duration,codec_name", "-of", "json", str(media_path),
        ],
        capture_output=True, text=True, timeout=30.0, check=False,
    )
    if a_proc.returncode == 0:
        a_streams = (json.loads(a_proc.stdout) or {}).get("streams") or []
        if a_streams and a_streams[0].get("duration") not in (None, "N/A", ""):
            a_dur = float(a_streams[0]["duration"])

    failures: list[str] = []
    if expected_frames is not None:
        if nb_read is None or nb_read != expected_frames:
            failures.append(f"actual_nb_read_frames={nb_read} != expected_frames={expected_frames}")
        if v_dur is not None and fps > 0 and expected_frames > 1:
            target_dur = expected_frames / fps
            if abs(v_dur - target_dur) > (1.5 / fps):
                failures.append(f"video_duration_s={v_dur:.3f} deviates from expected {target_dur:.3f}s (> {1.5/fps:.3f}s)")
    if audio_mode != "none":
        if a_dur is None:
            failures.append(f"missing audio stream for audio_mode={audio_mode}")
        elif v_dur is not None and a_dur > v_dur + 0.05:
            failures.append(f"audio_duration_s={a_dur:.3f} > video_duration_s+0.05 ({v_dur + 0.05:.3f})")

    out: dict[str, Any] = {
        "probed": True,
        "actual_nb_read_frames": nb_read,
        "video_duration_s": round(v_dur, 4) if v_dur is not None else None,
        "audio_duration_s": round(a_dur, 4) if a_dur is not None else None,
        "resolved_codec": resolved_codec,
        "width": width,
        "height": height,
        "failures": failures,
    }

    # Deterministic RGB24 first-frame noise-floor check (fail closed if decode fails or Laplacian collapses).
    decoded = _decode_first_frame_rgb24(media_path, width, height)
    if decoded is None:
        failures.append(f"failed to decode first RGB24 frame from {media_path.name}")
    else:
        rgb_buf, fw, fh = decoded
        fm = compute_frame_metrics_rgb24(rgb_buf, fw, fh)
        out["noise_floor"] = fm
        if fm["luma_std"] <= DEFAULT_RATCHET_POLICY["min_luma_std"]:
            failures.append(f"luma_std={fm['luma_std']} <= {DEFAULT_RATCHET_POLICY['min_luma_std']}")
        if fm["chroma_std"] <= DEFAULT_RATCHET_POLICY["min_chroma_std"]:
            failures.append(f"chroma_std={fm['chroma_std']} <= {DEFAULT_RATCHET_POLICY['min_chroma_std']}")
        if fm["laplacian_energy"] <= 0.0:
            failures.append(f"laplacian_energy={fm['laplacian_energy']} <= 0.0 (collapsed/flat output)")
        if fm["nan_inf_count"] != 0:
            failures.append(f"nan_inf_count={fm['nan_inf_count']} != 0")

    if audio_mode != "none":
        pcm = extract_audio_pcm_32k(media_path)
        if pcm is None or len(pcm) == 0:
            failures.append(f"failed to decode audio PCM from {media_path.name} for audio_mode={audio_mode}")
        else:
            comb = compute_audio_comb_40hz_db(pcm)
            out["audio_comb_40hz_db"] = comb["audio_comb_40hz_db"]
            out["audio_rms_dbfs"] = comb["audio_rms_dbfs"]
            if comb["audio_rms_dbfs"] < DEFAULT_RATCHET_POLICY["min_audio_rms_dbfs"]:
                failures.append(
                    f"audio_rms_dbfs={comb['audio_rms_dbfs']:.2f} < {DEFAULT_RATCHET_POLICY['min_audio_rms_dbfs']:.1f} dBFS"
                )
    else:
        out["audio_comb_40hz_db"] = None
    return out


def discover_tela_bin() -> Path | None:
    for rel in (
        "native/build/sm89/tela",
        "native/build/sm120/tela",
        "native/build/sm86/tela",
        "native/build/dev/tela",
        "native/build/release/tela",
        "build/tela",
        "build/Release/tela.exe",
        "build/tela.exe",
    ):
        if (cand := ROOT / rel).is_file():
            return cand
    found = shutil.which("tela")
    return Path(found) if found else None


def parse_perf_lines(stderr_text: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    warns: list[str] = []
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if "[tela:perf:warn]" in line:
            if body := line.partition("[tela:perf:warn]")[2].strip():
                warns.append(body)
            continue
        if "[tela:perf]" not in line:
            continue
        fields = dict(PERF_KV_RE.findall(line.partition("[tela:perf]")[2]))
        streamed, total_blocks = 0, 0
        if "/" in fields.get("streamed_blocks", ""):
            s_part, t_part = fields["streamed_blocks"].split("/", 1)
            if s_part.isdigit() and t_part.isdigit():
                streamed, total_blocks = int(s_part), int(t_part)
        peak_vram_gib = _strip_suffix_float(fields.get("peak_vram", ""), "GiB")
        enc_s = _strip_suffix_float(fields.get("enc", ""), "s") or 0.0
        dit_s = _strip_suffix_float(fields.get("dit", ""), "s") or 0.0
        vae_s = _strip_suffix_float(fields.get("vae", ""), "s") or 0.0
        load_s = _strip_suffix_float(fields.get("load", ""), "s") or 0.0
        total_s = _strip_suffix_float(fields.get("total", ""), "s") or 0.0
        records.append({
            "qkv_chunk": fields.get("qkv_chunk", "N/A"),
            "quant_norm": fields.get("quant_norm", "N/A"),
            "attn_gate": fields.get("attn_gate", "N/A"),
            "swiglu_quant": fields.get("swiglu_quant", "N/A"),
            "mlp_gate": fields.get("mlp_gate", "N/A"),
            "cuda_graph": fields.get("cuda_graph", "N/A"),
            "text_evictions": int(fields["text_evictions"]) if fields.get("text_evictions", "").isdigit() else 0,
            "heap_parks": int(fields["heap_parks"]) if fields.get("heap_parks", "").isdigit() else 0,
            "streamed_blocks": streamed,
            "total_blocks": total_blocks,
            "enc_s": enc_s,
            "dit_s": dit_s,
            "vae_s": vae_s,
            "load_s": load_s,
            "total_s": total_s,
            "stage_ms": {
                "load": round(load_s * 1000.0, 2),
                "encode": round(enc_s * 1000.0, 2),
                "dit": round(dit_s * 1000.0, 2),
                "decode": round(vae_s * 1000.0, 2),
                "mux": 0.0,
            },
            "peak_vram_mib": round(peak_vram_gib * 1024.0, 1) if peak_vram_gib is not None else None,
            "vram_plan": fields.get("vram_plan", ""),
        })
    return {"records": records, "perf_warns": warns}


_CASE_SPECS_BY_ID: dict[str, dict[str, Any]] = {spec["id"]: spec for spec in CASE_SPECS}


def allowed_warn_prefixes_for_case(case_id: str) -> tuple[str, ...]:
    prefixes = list(CASE_ALLOWED_WARN_PREFIXES.get(case_id, ()))
    spec = _CASE_SPECS_BY_ID.get(case_id)
    spark = str((spec or {}).get("params", {}).get("spark", ""))
    if (spark == "on" or spark.startswith("split:")) and "cuda_graph=OFF(spark_reblock)" not in prefixes:
        prefixes.append("cuda_graph=OFF(spark_reblock)")
    return tuple(prefixes)


def filter_unexpected_perf_warns(warns: list[str], allowed_prefixes: tuple[str, ...] = ()) -> list[str]:
    return [
        item
        for raw in warns
        for part in str(raw).split(";")
        if (item := part.strip()) and not any(item.startswith(pfx) for pfx in allowed_prefixes)
    ]


def evaluate_case_floors(case_id: str, metrics: dict[str, Any], policy: dict[str, float] | None = None) -> list[str]:
    pol = {**DEFAULT_RATCHET_POLICY, **(policy or {})}
    if metrics.get("status") == "ERROR":
        return [f"{case_id}: execution error: {metrics.get('error', 'unknown')}"]
    failures: list[str] = []
    if metrics.get("exclusive_gpu") is False:
        failures.append(f"{case_id}: GPU was NOT exclusive (competing compute PIDs contaminated timing/VRAM)")
    allowed_prefixes = allowed_warn_prefixes_for_case(case_id)
    if unexpected := filter_unexpected_perf_warns(metrics.get("perf_warns") or [], allowed_prefixes):
        failures.append(f"{case_id}: unexpected [tela:perf:warn]: {unexpected}")
    if "heap_parks" in metrics and not any(p.startswith("heap_parks=") for p in allowed_prefixes):
        if int(metrics["heap_parks"]) > int(pol["max_heap_parks"]):
            failures.append(f"{case_id}: heap_parks={int(metrics['heap_parks'])} > {int(pol['max_heap_parks'])}")
    for key in ("latent_compare", "request_compare", "quant_compare"):
        if metrics.get(key) is not None and not bool(metrics[key].get("passed")):
            failures.append(f"{case_id}: {key} failed: {metrics[key].get('failures', [])}")
    if metrics.get("media_failures"):
        for mf in metrics["media_failures"]:
            failures.append(f"{case_id}: media: {mf}")
    nf = metrics.get("noise_floor")
    if isinstance(nf, dict) and nf.get("laplacian_energy") is not None and float(nf["laplacian_energy"]) <= 0.0:
        failures.append(f"{case_id}: laplacian_energy={float(nf['laplacian_energy']):.4f} <= 0.0 (collapsed/flat output)")
    if metrics.get("vram_leak_mb") is not None and float(metrics["vram_leak_mb"]) > float(pol["max_vram_leak_mb"]):
        failures.append(f"{case_id}: vram_leak_mb={float(metrics['vram_leak_mb']):.2f} > {float(pol['max_vram_leak_mb']):.2f}")
    if metrics.get("orphan_count") is not None and int(metrics["orphan_count"]) > int(pol["max_orphans"]):
        failures.append(f"{case_id}: orphan_count={int(metrics['orphan_count'])} > {int(pol['max_orphans'])}")
    if metrics.get("oom_killed"):
        failures.append(f"{case_id}: cgroup OOM kill detected")
    return failures


def _compare_golden_pair(cid: str, label: str, base_p: str | None, cur_p: str | None, mode: str) -> tuple[dict[str, Any] | None, str | None]:
    if not base_p:
        return None, None
    if not Path(base_p).is_file():
        return None, f"{cid}: baseline {label} missing on disk: {base_p}"
    if not cur_p or not Path(cur_p).is_file():
        return None, f"{cid}: current {label} missing on disk: {cur_p}"
    rep = cl.compare_files(Path(base_p), Path(cur_p), mode=mode)
    return rep, (None if rep["passed"] else f"{cid}: golden {label} drift vs baseline ({mode}): {rep['failures']}")


def check_same_silicon_metadata(
    current_meta: dict[str, Any] | None,
    baseline_meta: dict[str, Any] | None,
    *,
    allow_cross_arch: bool = False,
) -> list[str]:
    if allow_cross_arch:
        return []
    if not current_meta:
        return ["current metadata missing/empty (required for same-silicon comparison)"]
    if not baseline_meta:
        return ["baseline metadata missing/empty (required for same-silicon comparison)"]
    mismatches: list[str] = []
    for key in ("sm_arch", "gpu_name", "cuda_version", "os"):
        b_val = str(baseline_meta.get(key) or "").strip()
        c_val = str(current_meta.get(key) or "").strip()
        if not b_val or b_val.lower() == "unknown":
            mismatches.append(f"baseline metadata.{key} missing/unknown ({baseline_meta.get(key)!r})")
        elif not c_val or c_val.lower() == "unknown":
            mismatches.append(f"current metadata.{key} missing/unknown ({current_meta.get(key)!r})")
        elif b_val != c_val:
            mismatches.append(f"metadata.{key} mismatch: baseline={b_val!r} vs current={c_val!r}")
    return mismatches


def compare_against_baseline(
    current_cases: dict[str, dict[str, Any]],
    baseline_doc: dict[str, Any],
    policy_override: dict[str, float] | None = None,
    *,
    current_metadata: dict[str, Any] | None = None,
    quality_only: bool = False,
    allow_cross_arch: bool = False,
    allow_subset: bool = False,
    label_prefix: str = "",
) -> tuple[list[str], bool]:
    """Compare current cases against baseline_doc. Returns (failures, is_silicon_mismatch)."""
    ver = int(baseline_doc.get("schema_version") or 0)
    if ver not in (1, SCHEMA_VERSION):
        return [f"{label_prefix}baseline schema_version={baseline_doc.get('schema_version')!r} unsupported (expected {SCHEMA_VERSION})"], False
    if baseline_doc.get("dry_run"):
        return [f"{label_prefix}baseline JSON was produced by --dry-run (refusing non-measured baseline)"], False
    if baseline_doc.get("partial_subset") and not allow_subset:
        return [f"{label_prefix}baseline JSON was produced as a partial_subset (refusing partial baseline without --allow-subset)"], False
    base_cases = baseline_doc.get("cases")
    if not isinstance(base_cases, dict) or not base_cases:
        return [f"{label_prefix}baseline JSON missing non-empty 'cases' object"], False

    cross = quality_only or allow_cross_arch
    silicon_errs = check_same_silicon_metadata(current_metadata, baseline_doc.get("metadata"), allow_cross_arch=cross)
    if silicon_errs:
        return [f"{label_prefix}SAME-SILICON GUARD FAILED: {e}" for e in silicon_errs], True

    pol = {**DEFAULT_RATCHET_POLICY, **(baseline_doc.get("ratchet_policy") or {}), **(policy_override or {})}
    failures: list[str] = []
    for cid, b in base_cases.items():
        if cid not in current_cases:
            if b.get("status") == "SKIPPED":
                continue
            if not allow_subset:
                failures.append(f"{label_prefix}{cid}: present in baseline but missing from current run")
            continue
        cur = current_cases[cid]
        if b.get("status") == "SKIPPED":
            # Both skipped (e.g. Linux-only cgroup case on Windows self-baseline) or baseline skipped -> no baseline to compare.
            continue
        if cur.get("status") == "SKIPPED":
            if not allow_subset:
                failures.append(f"{label_prefix}{cid}: present in baseline but skipped in current run")
            continue

        # Per-case codec & ram_cap_mode guard on same-silicon runs.
        if not cross:
            for field in ("resolved_codec", "ram_cap_mode"):
                bv, cv = b.get(field), cur.get(field)
                if bv and cv and bv != cv:
                    return [f"{label_prefix}SAME-SILICON GUARD FAILED: {cid}.{field} baseline={bv!r} != current={cv!r}"], True

        # Skip timing/VRAM ratchets when --quality-only / --allow-cross-arch OR case is expected_fail.
        if not cross and cur.get("status") != "EXPECTED_FAIL":
            for metric, ratio_key, unit in (
                ("dit_s", "max_dit_ratio", "s"),
                ("total_s", "max_total_ratio", "s"),
                ("wall_ms", "max_wall_ratio", "ms"),
                ("peak_vram_mib", "max_vram_ratio", "MiB"),
                ("peak_host_rss_mib", "max_rss_ratio", "MiB"),
            ):
                if metric in b and b[metric] is not None and float(b[metric]) > 0.0 and cur.get(metric) is not None:
                    base_v, cur_v = float(b[metric]), float(cur[metric])
                    limit = base_v * float(pol[ratio_key])
                    if cur_v > limit:
                        failures.append(
                            f"{label_prefix}{cid}: {metric}={cur_v:.3f}{unit} > {pol[ratio_key]:.2f}x baseline ({base_v:.3f}{unit}, max={limit:.3f}{unit})"
                        )
            if "streamed_blocks" in b and cur.get("streamed_blocks") is not None and int(cur["streamed_blocks"]) > int(b["streamed_blocks"]):
                failures.append(f"{label_prefix}{cid}: streamed_blocks={int(cur['streamed_blocks'])} > baseline {int(b['streamed_blocks'])}")

        # Audio 40 Hz comb delta ratchet (checked in both same-silicon and quality-only modes).
        b_comb = b.get("audio_comb_40hz_db")
        c_comb = cur.get("audio_comb_40hz_db")
        if b_comb is not None and c_comb is not None:
            delta_db = float(c_comb) - float(b_comb)
            if delta_db > float(pol["max_comb_40hz_delta_db"]):
                failures.append(
                    f"{label_prefix}{cid}: audio_comb_40hz_db regressed +{delta_db:.2f} dB "
                    f"({float(b_comb):.2f} -> {float(c_comb):.2f} dB, max +{pol['max_comb_40hz_delta_db']:.1f} dB)"
                )

        # Noise-floor Laplacian & PSNR checks against baseline media metrics (extracting f0 RGB24 when media artifacts exist).
        b_nf, c_nf = b.get("noise_floor") or {}, cur.get("noise_floor") or {}
        if c_nf.get("frame_psnr_vs_baseline") is None and b.get("media_path") and cur.get("media_path"):
            b_mp = Path(str(b["media_path"]))
            c_mp = Path(str(cur["media_path"]))
            if b_mp.is_file() and c_mp.is_file():
                b_dec = _decode_first_frame_rgb24(b_mp)
                c_dec = _decode_first_frame_rgb24(c_mp)
                if b_dec is None or c_dec is None:
                    failures.append(f"{label_prefix}{cid}: failed to decode baseline/current RGB24 frame for PSNR comparison")
                elif b_dec[1:] != c_dec[1:]:
                    failures.append(f"{label_prefix}{cid}: baseline/current frame dimensions mismatch: {b_dec[1:]} vs {c_dec[1:]}")
                else:
                    cmp_fm = compute_frame_metrics_rgb24(c_dec[0], c_dec[1], c_dec[2], ref_rgb_bytes=b_dec[0])
                    c_nf = {**c_nf, **cmp_fm}
                    cur["noise_floor"] = c_nf
        b_lap = b_nf.get("laplacian_energy")
        c_lap = c_nf.get("laplacian_energy")
        if c_lap is not None and float(c_lap) <= 0.0:
            failures.append(f"{label_prefix}{cid}: laplacian_energy={float(c_lap):.4f} <= 0.0 (collapsed/flat output)")
        elif b_lap is not None and c_lap is not None:
            if float(b_lap) <= 0.0:
                failures.append(f"{label_prefix}{cid}: baseline laplacian_energy={float(b_lap):.4f} <= 0.0 (invalid baseline)")
            else:
                lap_ratio = float(c_lap) / float(b_lap)
                if lap_ratio > float(pol["max_laplacian_ratio"]):
                    failures.append(
                        f"{label_prefix}{cid}: laplacian_energy ratio={lap_ratio:.2f}x > {pol['max_laplacian_ratio']:.2f}x"
                    )
        if c_nf.get("frame_psnr_vs_baseline") is not None:
            mode = str(cur.get("compare_mode") or b.get("compare_mode") or "tight")
            min_psnr = float(pol["min_psnr_quant_parity_db"] if mode == "quant" else pol["min_psnr_same_quant_db"])
            if float(c_nf["frame_psnr_vs_baseline"]) < min_psnr:
                failures.append(
                    f"{label_prefix}{cid}: frame_psnr_vs_baseline={float(c_nf['frame_psnr_vs_baseline']):.2f} dB < {min_psnr:.1f} dB"
                )

        mode = str(cur.get("compare_mode") or b.get("compare_mode") or "tight")
        if cross and mode == "tight":
            mode = "quant"
        for label, field, cmp_mode in (("latent", "latent_path", mode), ("request", "request_path", "tight")):
            rep, err = _compare_golden_pair(cid, label, b.get(field), cur.get(field), cmp_mode)
            if rep is not None:
                cur[f"baseline_{label}_compare"] = rep
            if err:
                failures.append(f"{label_prefix}{err}")
    return failures, False


def format_comparison_markdown(
    current_cases: dict[str, dict[str, Any]],
    baseline_doc: dict[str, Any] | None = None,
    hwm_doc: dict[str, Any] | None = None,
) -> str:
    """Format crisp Markdown Parameter-Matrix Delta Table across releases."""
    b_cases = (baseline_doc or {}).get("cases") or {}
    h_cases = (hwm_doc or {}).get("cases") or {}
    lines = [
        "| Case | Family | Quant | LoRA | Spark | Budget | DiT (s) | Wall (ms) | VRAM (MiB) | RSS (MiB) | 40Hz Comb (dB) | Status |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt_delta(cur_v: Any, base_v: Any, hwm_v: Any, fmt: str = ".2f") -> str:
        if cur_v is None:
            return "—"
        c = float(cur_v)
        parts = [f"{c:{fmt}}"]
        if base_v is not None and float(base_v) > 0:
            pct = 100.0 * (c - float(base_v)) / float(base_v)
            parts.append(f"({pct:+.1f}%)")
        if hwm_v is not None and float(hwm_v) > 0:
            pct_h = 100.0 * (c - float(hwm_v)) / float(hwm_v)
            parts.append(f"[hwm {pct_h:+.1f}%]")
        return " ".join(parts)

    for cid, cur in current_cases.items():
        p = cur.get("params") or {}
        b = b_cases.get(cid) or {}
        h = h_cases.get(cid) or {}
        budget = f"v={p.get('vram_budget', 'auto')},r={p.get('ram_budget', 'auto')}"
        comb_s = "—" if cur.get("audio_comb_40hz_db") is None else f"{float(cur['audio_comb_40hz_db']):.2f}"
        if b.get("audio_comb_40hz_db") is not None and cur.get("audio_comb_40hz_db") is not None:
            comb_s += f" ({float(cur['audio_comb_40hz_db']) - float(b['audio_comb_40hz_db']):+.2f})"
        lines.append(
            f"| `{cid}` | `{p.get('model_family', cur.get('family', '?'))}` | `{p.get('quant', '?')}` | "
            f"`{p.get('lora_mode', '?')}` | `{p.get('spark', '?')}` | `{budget}` | "
            f"{_fmt_delta(cur.get('dit_s'), b.get('dit_s'), h.get('dit_s'))} | "
            f"{_fmt_delta(cur.get('wall_ms'), b.get('wall_ms'), h.get('wall_ms'), '.0f')} | "
            f"{_fmt_delta(cur.get('peak_vram_mib'), b.get('peak_vram_mib'), h.get('peak_vram_mib'), '.0f')} | "
            f"{_fmt_delta(cur.get('peak_host_rss_mib'), b.get('peak_host_rss_mib'), h.get('peak_host_rss_mib'), '.0f')} | "
            f"{comb_s} | `{cur.get('status', '?')}` |"
        )
    return "\n".join(lines) + "\n"


def load_and_resolve_manifest(manifest_path: Path) -> dict[str, Path]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    slots = raw.get("assets", raw.get("models", raw)) if isinstance(raw, dict) else {}
    if not isinstance(slots, dict):
        raise ValueError("manifest JSON must be an object mapping slot -> path")
    return {
        str(k): Path(os.path.expanduser(os.path.expandvars(v.strip())))
        for k, v in slots.items()
        if isinstance(v, str) and v.strip()
    }


def select_cases(
    tier: str,
    filter_ids: list[str] | None = None,
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    wanted = {c.strip() for c in (filter_ids or []) if c.strip()}
    fam_set = {f.strip().lower() for f in (families or []) if f.strip()}
    out: list[dict[str, Any]] = []
    for s in CASE_SPECS:
        if wanted and s["id"] not in wanted:
            continue
        if not wanted and tier not in s["tiers"]:
            continue
        if fam_set and str(s.get("family", "")).lower() not in fam_set:
            continue
        out.append(s)
    return out


def validate_manifest_for_cases(
    manifest: dict[str, Path],
    cases: list[dict[str, Any]],
    *,
    tier: str,
    allow_missing: bool,
    check_exists: bool = True,
    host_os: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    if tier == "release" and allow_missing:
        return [], {}, ["--allow-missing is forbidden with --tier release (must fail closed)"]
    cur_os = host_os or ("windows" if os.name == "nt" else ("linux" if sys.platform.startswith("linux") else platform.system().lower()))
    runnable, skipped, errors = [], {}, []
    for spec in cases:
        if cur_os not in spec.get("supported_os", ("linux", "windows")):
            skipped[spec["id"]] = f"unsupported on OS '{cur_os}' (requires {spec['supported_os']})"
            continue
        missing = [
            f"{slot} ({'not in manifest' if slot not in manifest else f'missing path: {manifest[slot]}'})"
            for slot in spec["required_slots"]
            if slot not in manifest or (check_exists and not manifest[slot].exists())
        ]
        if missing:
            reason = "missing required assets: " + ", ".join(missing)
            if allow_missing and tier == "quick":
                skipped[spec["id"]] = reason
            else:
                errors.append(f"{spec['id']}: {reason}")
        else:
            runnable.append(spec)
    return runnable, skipped, errors


def _wrap_guard(cmd: list[str], guard_cmd: str | None) -> list[str]:
    if not guard_cmd or not guard_cmd.strip():
        return cmd
    return [*shlex.split(guard_cmd), *cmd]


def build_case_commands(
    spec: dict[str, Any],
    manifest: dict[str, Path],
    tela_bin: Path,
    work_dir: Path,
    *,
    guard_cmd: str | None = None,
    host_ram_mib: int | None = None,
) -> dict[str, Any]:
    cid = spec["id"]
    cgroup_cap, flag_cap = compute_tight_ram_targets(host_ram_mib if host_ram_mib is not None else _host_ram_total_mib())
    fmt = {k: str(v) for k, v in manifest.items()}
    fmt["ram_budget_flag"] = flag_cap
    models_args = ["--models", str(manifest["models_dir"])] if "models_dir" in manifest else []
    decode_mode = spec["params"]["decode_mode"]

    out_lat = work_dir / f"{cid}_latent.safetensors" if decode_mode in ("off", "extend_decode") else None
    out_media = (
        work_dir / f"{cid}.png"
        if decode_mode == "png"
        else (work_dir / f"{cid}.mp4" if decode_mode in ("full_mux", "extend_decode") else None)
    )
    out_req = work_dir / f"{cid}_request.safetensors" if spec.get("save_request") else None
    opt_resolved = [tok.format(**fmt) for slot, tpl in spec.get("opt_args", ()) if slot in manifest for tok in tpl]
    resolved_args = [tok.format(**fmt) for tok in spec["args"]]

    commands: list[list[str]] = []
    plan: dict[str, Any] = {
        "commands": commands,
        "latent_path": out_lat,
        "media_path": out_media,
        "request_path": out_req,
        "ram_cap_mode": spec.get("ram_cap_mode", "none"),
    }

    if spec.get("serve_soak"):
        soak_cfg = work_dir / f"{cid}_soak_cfg.json"
        soak_out = work_dir / f"{cid}_soak_out.json"
        soak_work = work_dir / f"{cid}_serve_work"
        serve_cmd = [
            str(tela_bin),
            "serve",
            *models_args,
            *resolved_args,
            *opt_resolved,
            "--work-dir",
            str(soak_work),
        ]
        c = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_run-serve-soak",
            str(soak_cfg),
            str(soak_out),
        ]
        commands.append(_wrap_guard(c, guard_cmd))
        plan["serve_soak_cfg"] = soak_cfg
        plan["serve_soak_out"] = soak_out
        plan["serve_soak_payload"] = {
            "serve_cmd": serve_cmd,
            "work_dir": str(work_dir),
            "serve_work_dir": str(soak_work),
            "dama_sheet": str(manifest["dama_sheet"]),
            "guide_crush": str(manifest["guide_crush"]),
            "prompt_path": str(manifest["prompt_01_crush"]),
            "expected_frames": int(spec.get("expected_frames") or 73),
            "fps": float(spec.get("fps", 24.0)),
            "audio_mode": str(spec.get("audio_mode", "forced")),
            "cycles": 2,
        }
    elif spec.get("extend_chain"):
        seg1 = work_dir / f"{cid}_seg1.safetensors"
        seg2 = work_dir / f"{cid}_seg2.safetensors"
        overlap = int(spec.get("extend_overlap_frames", 5))
        c1 = [str(tela_bin), "render", *models_args, *resolved_args, *opt_resolved, "--decode=off", "-o", str(seg1)]
        c2 = [str(tela_bin), "render", *models_args, *resolved_args, *opt_resolved, "--extend", f"{seg1}:{overlap}", "--decode=off", "-o", str(seg2)]
        c3 = [str(tela_bin), "decode", *models_args, str(seg1), str(seg2), "-o", str(out_media)]
        commands.extend([_wrap_guard(c1, guard_cmd), _wrap_guard(c2, guard_cmd), _wrap_guard(c3, guard_cmd)])
        plan["latent_path"] = seg2
    elif spec.get("ram_cap_mode") == "cgroup_v2":
        mem_json = work_dir / f"{cid}_profile_mem.json"
        inner = [str(tela_bin), "render", *models_args, *resolved_args, *opt_resolved, "-o", str(out_media)]
        c = [
            sys.executable, str(ROOT / "scripts/profile_mem.py"),
            "--ram-cap", cgroup_cap, "--forbid-nonzero", "--forbid-oom", "--forbid-orphans",
            "--json", str(mem_json), "--", *inner,
        ]
        commands.append(_wrap_guard(c, guard_cmd))
        plan["profile_mem_json"] = mem_json
    elif decode_mode == "off":
        c = [str(tela_bin), "render", *models_args, *resolved_args, *opt_resolved, "--decode=off", "-o", str(out_lat)]
        if out_req is not None:
            c.extend(["--save-request", str(out_req)])
        commands.append(_wrap_guard(c, guard_cmd))
    else:
        c = [str(tela_bin), "render", *models_args, *resolved_args, *opt_resolved, "-o", str(out_media)]
        if out_req is not None:
            c.extend(["--save-request", str(out_req)])
        commands.append(_wrap_guard(c, guard_cmd))

    if spec.get("quant_pair"):
        q_lat = work_dir / f"{cid}_quant_latent.safetensors"
        q_ckpt = manifest["h3_ckpt_quant"]
        dit_q = "nvfp4" if "nvfp4" in q_ckpt.name.lower() else "w4a8"
        qc = [
            str(tela_bin), "render", *models_args, "--checkpoint", str(q_ckpt),
            "--quant", f"dit={dit_q}", "--quant", "text=int8", "--request", str(out_req),
            *opt_resolved, "-o", str(q_lat),
        ]
        commands.append(_wrap_guard(qc, guard_cmd))
        plan["quant_latent_path"] = q_lat

    if spec.get("replay_mem_check"):
        r_lat = work_dir / f"{cid}_replay_latent.safetensors"
        inner_replay = [
            str(tela_bin), "render", *models_args, "--checkpoint", str(manifest["h3_ckpt"]),
            "--quant", "dit=int8", "--spark", "on", *opt_resolved,
            "--request", str(out_req), "-o", str(r_lat),
        ]
        if sys.platform.startswith("linux"):
            mem_json = work_dir / f"{cid}_profile_mem.json"
            rc_cmd = [
                sys.executable, str(ROOT / "scripts/profile_mem.py"), "--max-vram-leak-mb", "0",
                "--forbid-nonzero", "--forbid-oom", "--forbid-orphans", "--json", str(mem_json), "--",
                *inner_replay,
            ]
            commands.append(_wrap_guard(rc_cmd, guard_cmd))
            plan["profile_mem_json"] = mem_json
        else:
            # Windows / non-Linux: bypass Linux-only profile_mem.py and run direct --request replay parity.
            commands.append(_wrap_guard(inner_replay, guard_cmd))
        plan["replay_latent_path"] = r_lat

    return plan


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _encode_multipart_form(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    boundary = f"tela-soak-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, val in fields:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )
    for name, filename, content_type, data in files:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].split("{", 1)[0]
        try:
            val = float(parts[1])
        except ValueError:
            continue
        out[key] = out.get(key, 0.0) + val
    return out


def _probe_gpu_used_vram_mib(pid: int | None = None) -> float | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        if pid is not None:
            r = subprocess.run(
                [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if r.returncode == 0:
                matched = 0.0
                found = False
                for ln in r.stdout.splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                        try:
                            matched += float(parts[1])
                            found = True
                        except ValueError:
                            pass
                return matched if found else 0.0
        r = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            first = r.stdout.strip().splitlines()[0].strip()
            return float(first)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def _serve_popen_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {}


def _request_graceful_shutdown(proc: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        proc.send_signal(getattr(signal, "CTRL_BREAK_EVENT", 1))
    else:
        proc.send_signal(signal.SIGTERM)


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return int(resp.status), hdrs, data
    finally:
        conn.close()


def _read_sse_until_terminal(
    host: str,
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 600.0,
) -> tuple[str, list[dict[str, str]]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    events: list[dict[str, str]] = []
    try:
        req_headers = {"Accept": "text/event-stream", **(headers or {})}
        conn.request("GET", path, headers=req_headers)
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"SSE {path} returned HTTP {resp.status}: {body[:200]}")
        cur_event = ""
        cur_data: list[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if cur_event or cur_data:
                    ev = {"event": cur_event or "message", "data": "\n".join(cur_data)}
                    events.append(ev)
                    if ev["event"] in ("completed", "failed"):
                        return ev["event"], events
                    cur_event = ""
                    cur_data = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                cur_event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                cur_data.append(line[len("data:"):].strip())
        raise RuntimeError(f"SSE {path} ended without terminal event (seen={len(events)})")
    finally:
        conn.close()


def run_serve_v2_soak(cfg: dict[str, Any], out_path: Path | None = None) -> dict[str, Any]:
    """Run real-GPU multi-cycle Server v2 soak: --start-free, Ref2VA, SSE, /content, ffprobe, DELETE, /free, /metrics, SIGTERM."""
    host = "127.0.0.1"
    port = int(cfg.get("port") or _pick_free_tcp_port())
    api_key = str(cfg.get("api_key") or f"tela-soak-{uuid.uuid4().hex}")
    auth_hdr = {"Authorization": f"Bearer {api_key}"}
    cycles = max(2, int(cfg.get("cycles", 2)))
    startup_timeout_s = float(cfg.get("startup_timeout_s", 60.0))
    job_timeout_s = float(cfg.get("job_timeout_s", 600.0))
    drain_timeout_s = float(cfg.get("drain_timeout_s", 30.0))
    work_dir = Path(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg["serve_work_dir"]).mkdir(parents=True, exist_ok=True)

    serve_cmd = [*cfg["serve_cmd"], "--listen", f"{host}:{port}", "--api-key", api_key]
    prompt_text = Path(cfg["prompt_path"]).read_text(encoding="utf-8").strip()
    dama_bytes = Path(cfg["dama_sheet"]).read_bytes()
    guide_bytes = Path(cfg["guide_crush"]).read_bytes()

    stderr_path = work_dir / "serve_v2_soak_stderr.log"
    post_free_vram_mib: list[float] = []
    sse_events_total = 0
    last_media_path: Path | None = None
    last_media_info: dict[str, Any] = {}
    metrics_ok = False
    clean_shutdown = False
    failures: list[str] = []

    with stderr_path.open("wb") as stderr_fh:
        proc = subprocess.Popen(serve_cmd, stdout=subprocess.DEVNULL, stderr=stderr_fh, **_serve_popen_kwargs())
        try:
            # 1. Wait for /livez and /readyz == 200 under --start-free.
            deadline = time.monotonic() + startup_timeout_s
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"tela serve exited prematurely with rc={proc.returncode}")
                try:
                    st_l, _, _ = _http_request(host, port, "GET", "/livez", timeout_s=5.0)
                    st_r, _, _ = _http_request(host, port, "GET", "/readyz", timeout_s=5.0)
                    if st_l == 200 and st_r == 200:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            if not ready:
                raise RuntimeError(f"tela serve did not become ready on {host}:{port} within {startup_timeout_s}s")

            # 2. Multi-cycle Ref2VA -> SSE /events -> /content -> ffprobe -> DELETE -> POST /free -> /metrics.
            for cycle in range(cycles):
                audio_mode = str(cfg.get("audio_mode") or "forced")
                mp_body, mp_ct = _encode_multipart_form(
                    fields=[
                        ("prompt", prompt_text),
                        ("size", "0.92mp"),
                        ("frames", str(int(cfg.get("expected_frames") or 73))),
                        ("options", f"audio={audio_mode}"),
                        ("spark", "on"),
                        ("seed", "1489"),
                        ("knots", "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"),
                    ],
                    files=[
                        ("image", Path(cfg["dama_sheet"]).name, "image/png", dama_bytes),
                        ("video", Path(cfg["guide_crush"]).name, "video/mp4", guide_bytes),
                    ],
                )
                st_c, _, body_c = _http_request(
                    host,
                    port,
                    "POST",
                    "/v1/videos",
                    body=mp_body,
                    headers={**auth_hdr, "Content-Type": mp_ct},
                    timeout_s=60.0,
                )
                if st_c not in (200, 202):
                    raise RuntimeError(f"cycle {cycle}: POST /v1/videos returned HTTP {st_c}: {body_c[:200]!r}")
                created = json.loads(body_c.decode("utf-8"))
                vid_id = str(created.get("id") or "")
                if not vid_id:
                    raise RuntimeError(f"cycle {cycle}: POST /v1/videos response missing 'id': {created!r}")

                term_ev, evs = _read_sse_until_terminal(
                    host, port, f"/v1/videos/{vid_id}/events", headers=auth_hdr, timeout_s=job_timeout_s
                )
                sse_events_total += len(evs)
                if term_ev != "completed":
                    raise RuntimeError(f"cycle {cycle}: SSE terminated with {term_ev!r} (events={evs[-2:]})")

                st_dl, _, mp4_bytes = _http_request(
                    host, port, "GET", f"/v1/videos/{vid_id}/content", headers=auth_hdr, timeout_s=120.0
                )
                if st_dl != 200 or not mp4_bytes:
                    raise RuntimeError(
                        f"cycle {cycle}: GET /v1/videos/{vid_id}/content returned HTTP {st_dl} ({len(mp4_bytes)} bytes)"
                    )
                out_mp4 = work_dir / f"serve_v2_soak_cycle_{cycle}.mp4"
                out_mp4.write_bytes(mp4_bytes)
                last_media_path = out_mp4

                media_info = probe_media_integrity(
                    out_mp4,
                    expected_frames=int(cfg.get("expected_frames") or 73),
                    fps=float(cfg.get("fps", 24.0)),
                    audio_mode=audio_mode,
                )
                last_media_info = media_info
                if media_info.get("failures"):
                    failures.extend(f"cycle {cycle}: {m}" for m in media_info["failures"])

                st_del, _, _ = _http_request(
                    host, port, "DELETE", f"/v1/videos/{vid_id}", headers=auth_hdr, timeout_s=30.0
                )
                if st_del not in (200, 204):
                    raise RuntimeError(f"cycle {cycle}: DELETE /v1/videos/{vid_id} returned HTTP {st_del}")
                st_gone, _, _ = _http_request(
                    host, port, "GET", f"/v1/videos/{vid_id}/content", headers=auth_hdr, timeout_s=15.0
                )
                if st_gone != 404:
                    raise RuntimeError(f"cycle {cycle}: expected 404 after DELETE, got HTTP {st_gone}")

                st_free, _, body_free = _http_request(host, port, "POST", "/free", headers=auth_hdr, timeout_s=60.0)
                if st_free != 200:
                    raise RuntimeError(f"cycle {cycle}: POST /free returned HTTP {st_free}: {body_free[:200]!r}")

                st_m, _, body_m = _http_request(host, port, "GET", "/metrics", timeout_s=15.0)
                if st_m != 200:
                    raise RuntimeError(f"cycle {cycle}: GET /metrics returned HTTP {st_m}")
                prom = _parse_prometheus_metrics(body_m.decode("utf-8", errors="replace"))
                req_keys = (
                    "tela_ready",
                    "tela_draining",
                    "tela_renders_total",
                    "tela_requests_total",
                    "tela_vram_free_bytes",
                    "tela_vram_total_bytes",
                    "tela_active_sse_streams",
                )
                missing_prom = [k for k in req_keys if k not in prom]
                if missing_prom:
                    raise RuntimeError(f"cycle {cycle}: /metrics missing Prometheus series {missing_prom}")
                if prom["tela_renders_total"] < float(cycle + 1):
                    raise RuntimeError(
                        f"cycle {cycle}: tela_renders_total={prom['tela_renders_total']} < {cycle + 1}"
                    )
                if prom["tela_active_sse_streams"] != 0.0:
                    raise RuntimeError(
                        f"cycle {cycle}: leaked SSE stream count tela_active_sse_streams={prom['tela_active_sse_streams']}"
                    )
                metrics_ok = True

                used_mib = _probe_gpu_used_vram_mib(proc.pid)
                if used_mib is None:
                    used_mib = max(0.0, (prom["tela_vram_total_bytes"] - prom["tela_vram_free_bytes"]) / (1024.0 * 1024.0))
                post_free_vram_mib.append(round(used_mib, 2))

            # 3. Clean graceful drain (CTRL_BREAK_EVENT on Windows, SIGTERM on POSIX) & exit 0.
            _request_graceful_shutdown(proc)
            try:
                rc = proc.wait(timeout=drain_timeout_s)
                clean_shutdown = rc == 0
                if not clean_shutdown:
                    failures.append(f"tela serve unclean graceful shutdown rc={rc}")
            except subprocess.TimeoutExpired:
                failures.append(f"tela serve failed to drain within {drain_timeout_s}s")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10.0)

    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    parsed_perf = parse_perf_lines(stderr_text)
    vram_leak_mb = (
        round(max(0.0, post_free_vram_mib[-1] - post_free_vram_mib[0]), 2)
        if len(post_free_vram_mib) >= 2
        else 0.0
    )
    if vram_leak_mb > 0.0:
        failures.append(f"multi-cycle POST /free VRAM drift={vram_leak_mb:.2f} MiB ({post_free_vram_mib})")

    result: dict[str, Any] = {
        "cycles_completed": cycles,
        "sse_events_total": sse_events_total,
        "metrics_ok": metrics_ok,
        "clean_shutdown": clean_shutdown,
        "post_free_vram_mib": post_free_vram_mib,
        "vram_leak_mb": vram_leak_mb,
        "orphan_count": 0,
        "oom_killed": False,
        "media_path": str(last_media_path) if last_media_path else None,
        "actual_nb_read_frames": last_media_info.get("actual_nb_read_frames"),
        "video_duration_s": last_media_info.get("video_duration_s"),
        "audio_duration_s": last_media_info.get("audio_duration_s"),
        "resolved_codec": last_media_info.get("resolved_codec"),
        "noise_floor": last_media_info.get("noise_floor"),
        "audio_comb_40hz_db": last_media_info.get("audio_comb_40hz_db"),
        "audio_rms_dbfs": last_media_info.get("audio_rms_dbfs"),
        "media_failures": failures,
        "perf_warns": parsed_perf["perf_warns"],
        "last_perf": parsed_perf["records"][-1] if parsed_perf["records"] else {},
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _merge_serve_soak_doc(dst: dict[str, Any], soak_doc: dict[str, Any], all_warns: list[str]) -> None:
    if soak_doc.get("last_perf"):
        dst.update(soak_doc["last_perf"])
    dst["perf_warns"] = [*all_warns, *(soak_doc.get("perf_warns") or [])]
    for k in (
        "media_path",
        "actual_nb_read_frames",
        "video_duration_s",
        "audio_duration_s",
        "resolved_codec",
        "noise_floor",
        "audio_comb_40hz_db",
        "audio_rms_dbfs",
        "media_failures",
        "vram_leak_mb",
        "orphan_count",
        "oom_killed",
    ):
        if k in soak_doc:
            dst[k] = soak_doc[k]
    dst["serve_soak"] = {
        "cycles_completed": soak_doc.get("cycles_completed"),
        "sse_events_total": soak_doc.get("sse_events_total"),
        "metrics_ok": soak_doc.get("metrics_ok"),
        "clean_shutdown": soak_doc.get("clean_shutdown"),
        "post_free_vram_mib": soak_doc.get("post_free_vram_mib"),
    }


def _exec_guarded_command(marker_path: Path, child_cmd: list[str]) -> int:
    """Internal helper executed INSIDE --guard-cmd to probe GPU exclusivity inside the lock boundary."""
    pre_pids = probe_competing_gpu_pids()
    proc = subprocess.run(child_cmd, check=False)
    post_pids = probe_competing_gpu_pids()
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"pre_pids": pre_pids, "post_pids": post_pids, "exclusive_gpu": (not pre_pids) and (not post_pids)}),
        encoding="utf-8",
    )
    return int(proc.returncode)


def _wrap_for_exclusive_probe(cmd: list[str], guard_cmd: str | None, marker_path: Path) -> list[str]:
    if not guard_cmd:
        return cmd
    prefix = shlex.split(guard_cmd)
    if cmd[: len(prefix)] != prefix:
        return cmd
    inner = cmd[len(prefix) :]
    return [*prefix, sys.executable, str(Path(__file__).resolve()), "--_exec-guarded", str(marker_path), "--", *inner]


def resolve_ledger_dir(cli_ledger_dir: Path | None) -> Path:
    """Resolve output ledger directory from CLI flag, TELA_BENCH_LEDGER_DIR env var, or ./bench-ledger."""
    if cli_ledger_dir is not None:
        return cli_ledger_dir
    if env_dir := os.environ.get("TELA_BENCH_LEDGER_DIR", "").strip():
        return Path(env_dir)
    return Path("bench-ledger")


def run_case(
    spec: dict[str, Any],
    manifest: dict[str, Path],
    tela_bin: Path,
    work_dir: Path,
    *,
    dry_run: bool,
    timeout_s: float = 900.0,
    guard_cmd: str | None = None,
    current_wave: int = 0,
) -> dict[str, Any]:
    plan = build_case_commands(spec, manifest, tela_bin, work_dir, guard_cmd=guard_cmd)
    xfail = int(spec.get("xfail_until_wave", 0)) > current_wave
    base: dict[str, Any] = {
        "id": spec["id"],
        "family": spec["family"],
        "scene": spec["scene"],
        "params": dict(spec["params"]),
        "compare_mode": spec["compare_mode"],
        "xfail_until_wave": int(spec.get("xfail_until_wave", 0)),
        "ram_cap_mode": spec.get("ram_cap_mode", "none"),
        "resolved_codec": None,
        "commands": plan["commands"],
        "latent_path": str(plan["latent_path"]) if plan.get("latent_path") else None,
        "media_path": str(plan["media_path"]) if plan.get("media_path") else None,
        "request_path": str(plan["request_path"]) if plan.get("request_path") else None,
    }
    if dry_run:
        return {**base, "status": "DRY_RUN"}

    if plan.get("serve_soak_cfg") and plan.get("serve_soak_payload"):
        Path(plan["serve_soak_cfg"]).write_text(
            json.dumps(plan["serve_soak_payload"], indent=2) + "\n", encoding="utf-8"
        )

    # Sample competing GPU PIDs inside the lock boundary when --guard-cmd is used.
    pre_pids = [] if guard_cmd else probe_competing_gpu_pids()
    guarded_exclusive = True
    t0 = time.monotonic()
    all_warns: list[str] = []
    last_perf: dict[str, Any] = {}
    exit_code = 0
    for idx, cmd in enumerate(plan["commands"]):
        excl_marker = work_dir / f"{spec['id']}_excl_{idx}.json"
        exec_cmd = _wrap_for_exclusive_probe(cmd, guard_cmd, excl_marker) if guard_cmd else cmd
        try:
            proc = subprocess.run(exec_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                **base,
                "exit_code": 1,
                "exclusive_gpu": (not pre_pids) and guarded_exclusive,
                "status": "EXPECTED_FAIL" if xfail else "ERROR",
                "error": f"command failed to launch: {exc}",
            }
        if guard_cmd and excl_marker.is_file():
            try:
                em = json.loads(excl_marker.read_text(encoding="utf-8"))
                guarded_exclusive = guarded_exclusive and bool(em.get("exclusive_gpu", True))
            except (OSError, json.JSONDecodeError):
                pass
            excl_marker.unlink(missing_ok=True)
        parsed = parse_perf_lines(proc.stderr)
        all_warns.extend(parsed["perf_warns"])
        if parsed["records"]:
            last_perf = parsed["records"][-1]
        if proc.returncode != 0:
            exit_code = proc.returncode
            err_tail = (proc.stderr or proc.stdout).strip()[-400:]
            err_out: dict[str, Any] = {
                **base,
                "exit_code": exit_code,
                "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "exclusive_gpu": (not pre_pids) and guarded_exclusive,
                "perf_warns": all_warns,
                "status": "EXPECTED_FAIL" if xfail else "ERROR",
                "error": f"rc={proc.returncode}: {err_tail}",
            }
            if (soak_out_p := plan.get("serve_soak_out")) and Path(soak_out_p).is_file():
                try:
                    soak_doc = json.loads(Path(soak_out_p).read_text(encoding="utf-8"))
                    _merge_serve_soak_doc(err_out, soak_doc, all_warns)
                    if not err_tail and soak_doc.get("media_failures"):
                        err_out["error"] = f"rc={proc.returncode}: {'; '.join(str(x) for x in soak_doc['media_failures'])}"
                except (OSError, json.JSONDecodeError):
                    pass
            return err_out
    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    post_pids = [] if guard_cmd else probe_competing_gpu_pids()
    base["exit_code"] = exit_code
    base["wall_ms"] = wall_ms
    base["exclusive_gpu"] = guarded_exclusive if guard_cmd else ((not pre_pids) and (not post_pids))
    base.update(last_perf)
    base["perf_warns"] = all_warns

    for key, label in (
        ("latent_path", "latent output"),
        ("media_path", "media output"),
        ("request_path", "saved request"),
        ("profile_mem_json", "profile_mem JSON"),
        ("serve_soak_out", "serve soak JSON"),
        ("replay_latent_path", "replay latent"),
        ("quant_latent_path", "quantized candidate latent"),
    ):
        if plan.get(key) and not Path(plan[key]).is_file():
            return {**base, "status": "EXPECTED_FAIL" if xfail else "ERROR", "error": f"expected {label} missing: {plan[key]}"}

    if soak_out_p := plan.get("serve_soak_out"):
        soak_doc = json.loads(Path(soak_out_p).read_text(encoding="utf-8"))
        _merge_serve_soak_doc(base, soak_doc, all_warns)
        return {**base, "status": "PASS"}

    if pm_path := plan.get("profile_mem_json"):
        runs = json.loads(Path(pm_path).read_text(encoding="utf-8")).get("runs") or []
        if not runs:
            return {**base, "status": "EXPECTED_FAIL" if xfail else "ERROR", "error": f"profile_mem JSON has no recorded runs: {pm_path}"}
        r0 = runs[-1]
        base.update({
            "vram_leak_mb": r0.get("vram_leak_mb"),
            "peak_vram_mb": r0.get("peak_vram_mb"),
            "peak_vram_mib": r0.get("peak_vram_mb") if r0.get("peak_vram_mb") is not None else base.get("peak_vram_mib"),
            "peak_host_rss_mib": r0.get("peak_rss_mb"),
            "orphan_count": r0.get("orphan_count", 0),
            "oom_killed": bool(r0.get("oom_killed", False)),
        })
    if r_lat := plan.get("replay_latent_path"):
        base["latent_compare"] = cl.compare_files(Path(plan["latent_path"]), Path(r_lat), mode=spec["compare_mode"], explicit_tensors=["video"])
    if q_lat := plan.get("quant_latent_path"):
        base["quant_compare"] = cl.compare_files(Path(plan["latent_path"]), Path(q_lat), mode="quant", explicit_tensors=["video"])
    if media_p := plan.get("media_path"):
        media_info = probe_media_integrity(
            Path(media_p),
            expected_frames=_resolve_expected_frames(spec, manifest),
            fps=float(spec.get("fps", 24.0)),
            audio_mode=str(spec.get("audio_mode", "none")),
        )
        base["actual_nb_read_frames"] = media_info.get("actual_nb_read_frames")
        base["video_duration_s"] = media_info.get("video_duration_s")
        base["audio_duration_s"] = media_info.get("audio_duration_s")
        base["resolved_codec"] = media_info.get("resolved_codec")
        base["noise_floor"] = media_info.get("noise_floor")
        base["audio_comb_40hz_db"] = media_info.get("audio_comb_40hz_db")
        base["audio_rms_dbfs"] = media_info.get("audio_rms_dbfs")
        base["media_failures"] = media_info.get("failures") or []
    return {**base, "status": "PASS"}


def _git_rev() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cross-Release JSON Parameter-Matrix GPU Gate for Tela (Schema v2).")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--bin", "--tela-bin", dest="tela_bin", type=Path, default=None)
    p.add_argument("--tier", choices=("quick", "release"), default="quick")
    p.add_argument("--family", action="append", default=None, help="Filter by model family (quick tier only)")
    p.add_argument("--case", action="append", default=None, help="Filter by exact case id")
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--ledger-dir", type=Path, default=None, help="Output ledger directory (or TELA_BENCH_LEDGER_DIR, default ./bench-ledger)")
    p.add_argument("--guard-cmd", default=None, help="Per-case GPU lock command prefix (e.g. 'sfumato-guard gpu')")
    p.add_argument("--current-wave", type=int, default=0, help="Current wave number for xfail_until_wave promotion (default: 0)")
    p.add_argument("--page-cache", choices=("cold", "warm"), default="warm")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--record-baseline", "--save", dest="record_baseline", type=Path, default=None)
    p.add_argument("--compare-baseline", "--compare", dest="compare_baseline", type=Path, default=None)
    p.add_argument("--hwm-baseline", type=Path, default=None, help="Optional all-time High-Water-Mark baseline JSON for dual ratchet")
    p.add_argument("--quality-only", action="store_true", help="Disable timing/VRAM ratchets when comparing across arches")
    p.add_argument("--allow-cross-arch", action="store_true", help="Allow cross-arch comparison (disables timing/VRAM ratchets)")
    p.add_argument("--allow-subset", action="store_true", help="Allow subset comparison when baseline has extra cases")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--markdown-out", type=Path, default=None)
    p.add_argument("--timeout-s", type=float, default=900.0)
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if len(raw_argv) >= 4 and raw_argv[0] == "--_exec-guarded" and raw_argv[2] == "--":
        return _exec_guarded_command(Path(raw_argv[1]), raw_argv[3:])
    if len(raw_argv) == 3 and raw_argv[0] == "--_run-serve-soak":
        cfg = json.loads(Path(raw_argv[1]).read_text(encoding="utf-8"))
        try:
            res = run_serve_v2_soak(cfg, Path(raw_argv[2]))
        except Exception as exc:  # noqa: BLE001
            print(f"serve_v2_soak_gpu error: {exc}", file=sys.stderr)
            return 1
        if res.get("media_failures"):
            for msg in res["media_failures"]:
                print(f"serve_v2_soak_gpu failure: {msg}", file=sys.stderr)
            return 1
        return 0
    args = build_parser().parse_args(raw_argv)
    if args.record_baseline and args.dry_run:
        print("release_gate_gpu: error: --record-baseline/--save cannot be used with --dry-run", file=sys.stderr)
        return 2
    if args.record_baseline and args.work_dir is None:
        print("release_gate_gpu: error: --record-baseline/--save requires a persistent --work-dir", file=sys.stderr)
        return 2
    if args.tier == "release" and (args.family or args.case):
        print("release_gate_gpu: error: --family/--case subsets are forbidden on --tier release", file=sys.stderr)
        return 2
    if args.tier == "release" and args.allow_missing:
        print("release_gate_gpu: error: --allow-missing is forbidden on --tier release", file=sys.stderr)
        return 2
    try:
        manifest = load_and_resolve_manifest(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"release_gate_gpu: error loading manifest: {exc}", file=sys.stderr)
        return 2

    selected = select_cases(args.tier, args.case, args.family)
    if not selected:
        print("release_gate_gpu: error: no matching cases selected", file=sys.stderr)
        return 2
    runnable, skipped, manifest_errors = validate_manifest_for_cases(
        manifest, selected, tier=args.tier, allow_missing=args.allow_missing, check_exists=not args.dry_run
    )
    if manifest_errors:
        for err in manifest_errors:
            print(f"release_gate_gpu: manifest error: {err}", file=sys.stderr)
        return 2

    tela_bin = args.tela_bin or discover_tela_bin()
    if tela_bin is None:
        if args.dry_run:
            tela_bin = Path("tela")
        else:
            print("release_gate_gpu: error: tela binary not found (pass --bin <path>)", file=sys.stderr)
            return 2
    elif not args.dry_run and not tela_bin.is_file():
        print(f"release_gate_gpu: error: tela binary not found: {tela_bin}", file=sys.stderr)
        return 2

    metadata = collect_metadata(None if args.dry_run else tela_bin, page_cache=args.page_cache)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="tela_release_gate_") if args.work_dir is None else None
    work_dir = args.work_dir if args.work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        cases_out: dict[str, dict[str, Any]] = {
            cid: {"id": cid, "status": "SKIPPED", "reason": reason} for cid, reason in skipped.items()
        }
        failures: list[str] = []
        for spec in runnable:
            res = run_case(
                spec,
                manifest,
                tela_bin,
                work_dir,
                dry_run=args.dry_run,
                timeout_s=args.timeout_s,
                guard_cmd=args.guard_cmd,
                current_wave=args.current_wave,
            )
            xfail = int(spec.get("xfail_until_wave", 0)) > args.current_wave
            if not args.dry_run and res.get("status") != "EXPECTED_FAIL":
                if case_fails := evaluate_case_floors(spec["id"], res):
                    if xfail:
                        res = {**res, "status": "EXPECTED_FAIL", "failures": case_fails}
                    else:
                        res = {**res, "status": "FAIL", "failures": case_fails}
                        failures.extend(case_fails)
            cases_out[spec["id"]] = res

        base_doc: dict[str, Any] | None = None
        hwm_doc: dict[str, Any] | None = None
        silicon_mismatch = False
        if args.compare_baseline is not None and not args.dry_run:
            try:
                base_doc = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"release_gate_gpu: error reading baseline: {exc}", file=sys.stderr)
                return 2
            cmp_fails, is_mismatch = compare_against_baseline(
                cases_out,
                base_doc,
                current_metadata=metadata,
                quality_only=args.quality_only,
                allow_cross_arch=args.allow_cross_arch,
                allow_subset=args.allow_subset,
            )
            failures.extend(cmp_fails)
            silicon_mismatch = silicon_mismatch or is_mismatch

        if args.hwm_baseline is not None and not args.dry_run:
            try:
                hwm_doc = json.loads(args.hwm_baseline.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"release_gate_gpu: error reading HWM baseline: {exc}", file=sys.stderr)
                return 2
            hwm_fails, is_hwm_mismatch = compare_against_baseline(
                cases_out,
                hwm_doc,
                current_metadata=metadata,
                quality_only=args.quality_only,
                allow_cross_arch=args.allow_cross_arch,
                allow_subset=args.allow_subset,
                label_prefix="[HWM] ",
            )
            failures.extend(hwm_fails)
            silicon_mismatch = silicon_mismatch or is_hwm_mismatch

        partial_subset = bool(
            args.tier != "release" or args.case or args.family or args.allow_missing or args.allow_subset
        )
        if args.dry_run:
            receipt_status = "DRY_RUN"
        elif failures:
            receipt_status = "FAIL"
        elif partial_subset:
            receipt_status = "PARTIAL_PASS"
        else:
            receipt_status = "PASS"

        receipt = {
            "schema_version": SCHEMA_VERSION,
            "metadata": metadata,
            "timestamp_utc": metadata["timestamp_utc"],
            "git_rev": metadata["git_sha"],
            "tier": args.tier,
            "dry_run": bool(args.dry_run),
            "partial_subset": partial_subset,
            "status": receipt_status,
            "ratchet_policy": DEFAULT_RATCHET_POLICY,
            "passed": not failures,
            "cases": cases_out,
            "failures": failures,
        }
        for cid, res in cases_out.items():
            print(f"[release_gate_gpu] {cid:<34} status={res['status']}")
            if args.dry_run:
                for cmd in res.get("commands") or ():
                    print(f"    $ {' '.join(cmd)}")
        md_table = format_comparison_markdown(cases_out, base_doc, hwm_doc)
        if base_doc is not None or hwm_doc is not None or args.markdown_out is not None:
            print("\n" + md_table)
        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(md_table, encoding="utf-8")
        if failures:
            print("[release_gate_gpu] FAILURES:\n" + "\n".join(f"  - {m}" for m in failures))

        ledger_out: Path | None = None
        if not args.dry_run:
            ledger_dir = resolve_ledger_dir(args.ledger_dir)
            gpu_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{metadata['sm_arch']}_{metadata['gpu_name']}").strip("_")
            ledger_out = ledger_dir / f"baseline_{metadata['git_sha']}_{gpu_tag}.json"
        for out_path in (args.json_out, args.record_baseline, ledger_out):
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
                tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, out_path)
        if silicon_mismatch:
            return 2
        return 0 if not failures else 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
