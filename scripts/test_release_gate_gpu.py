#!/usr/bin/env python3
"""Unit tests for scripts/release_gate_gpu.py Schema v2 (offline, zero GPU required)."""

from __future__ import annotations

import http.server
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import release_gate_gpu as rg  # noqa: E402
from test_compare_latents import write_test_safetensors  # noqa: E402


class ReleaseGateGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_release_gate_gpu_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_manifest(self, create_files: bool = True) -> Path:
        slots = {
            "h3_ckpt": self.tmp / "h3_int8.safetensors",
            "h3_ckpt_bf16": self.tmp / "h3_bf16.safetensors",
            "h3_ckpt_quant": self.tmp / "h3_int4.safetensors",
            "h3_ckpt_mixed_scale": self.tmp / "h3_mixed_scale.safetensors",
            "h3_latent_upscaler": self.tmp / "h3_latent_upscaler.safetensors",
            "h3_image_ckpt": self.tmp / "h3_image_int4.safetensors",
            "h3_image_ckpt_int8": self.tmp / "h3_image_int8.safetensors",
            "ideogram4_ckpt": self.tmp / "ideogram4_int8.safetensors",
            "controlnet_ckpt": self.tmp / "controlnet.safetensors",
            "codecopsd_lora": self.tmp / "codecopsd_ref_lora.safetensors",
            "dama_sheet": self.tmp / "dama_sheet_final.png",
            "cara_face": self.tmp / "cara-face.png",
            "guide_crush": self.tmp / "guide-crush-3s.mp4",
            "guide_nightcar": self.tmp / "drive-car-night-3s.mp4",
            "relayvsr_clip_short_audio": self.tmp / "relay_short.mp4",
            "relayvsr_clip_long_audio": self.tmp / "relay_long.mp4",
            "prompt_01_crush": self.tmp / "01_crush.txt",
            "prompt_02_nightcar": self.tmp / "02_nightcar.txt",
            "prompt_03_milan": self.tmp / "03_milan.txt",
            "prompt_04_cara": self.tmp / "04_cara.txt",
            "prompt_05_diner": self.tmp / "05_diner.txt",
            "prompt_09_hallway_t2i": self.tmp / "09_hallway.txt",
            "pika_lora": self.tmp / "pika_ref2va.safetensors",
            "realism_lora": self.tmp / "realism_slider.safetensors",
            "turbo8_lora": self.tmp / "fl2v_turbo_8step.safetensors",
        }
        if create_files:
            for p in slots.values():
                p.write_text("stub", encoding="utf-8")
        mp = self.tmp / "manifest.json"
        mp.write_text(json.dumps({"assets": {k: str(v) for k, v in slots.items()}}, indent=2), encoding="utf-8")
        return mp

    def test_parse_perf_lines_and_real_warn_tokens(self) -> None:
        stderr = "\n".join(
            [
                "render · crush · 3.0 s at 0.92 MP · 12.4 s",
                "[tela:perf] qkv_chunk=ON quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON "
                "cuda_graph=ON(nodes=120,replays=6) text_evictions=0 heap_parks=0 streamed_blocks=0/50 "
                "enc=1.42s dit=8.50s vae=0.00s total=10.10s peak_vram=18.50GiB",
                "[tela:perf:warn] qkv_chunk=OFF(branch_lora); heap_parks=1 (vram)",
            ]
        )
        parsed = rg.parse_perf_lines(stderr)
        self.assertEqual(len(parsed["records"]), 1)
        rec = parsed["records"][0]
        self.assertEqual(rec["streamed_blocks"], 0)
        self.assertEqual(rec["total_blocks"], 50)
        self.assertAlmostEqual(rec["dit_s"], 8.50)
        self.assertAlmostEqual(rec["total_s"], 10.10)
        self.assertAlmostEqual(rec["peak_vram_mib"], 18.50 * 1024.0, places=0)

        fails = rg.evaluate_case_floors("A1_h3_ref2va_crush_int8", {**rec, "perf_warns": parsed["perf_warns"]})
        self.assertTrue(any("[tela:perf:warn]" in f for f in fails))

        allowed = rg.CASE_ALLOWED_WARN_PREFIXES["C1_h3_tight_12g_streaming"]
        real_c1_warn = (
            "cuda_graph=OFF(streamed_blocks); "
            "heap_parks=1 (vram); "
            "text_evictions=1 (text_encoder evicted after encode_prompt)"
        )
        self.assertEqual(rg.filter_unexpected_perf_warns([real_c1_warn], allowed), [])
        self.assertEqual(
            rg.filter_unexpected_perf_warns([real_c1_warn + "; swiglu_quant=OFF(bug)"], allowed),
            ["swiglu_quant=OFF(bug)"],
        )

    def test_welch_psd_40hz_comb_detection(self) -> None:
        sr = 32000
        n = 16000  # 0.5 s = 3 overlapping 8000-sample windows
        # Clean non-40Hz tone (e.g. 223 Hz + broadband floor) should have low comb metric (~0 dB)
        clean = [0.15 * math.sin(2.0 * math.pi * 223.0 * i / sr) + 0.01 * math.sin(2.0 * math.pi * (50 + (i % 97)) * i / sr) for i in range(n)]
        clean_res = rg.compute_audio_comb_40hz_db(clean, sample_rate=sr, nfft=8000)
        self.assertIsNotNone(clean_res["audio_comb_40hz_db"])
        self.assertGreater(clean_res["active_windows"], 0)

        # Synthetic 40 Hz harmonic comb (k=1..10) + low floor produces strong positive comb peak (> 15 dB)
        comb = [
            sum(0.05 * math.sin(2.0 * math.pi * (40.0 * k) * i / sr) for k in range(1, 11))
            + 0.002 * math.sin(2.0 * math.pi * 137.0 * i / sr)
            for i in range(n)
        ]
        comb_res = rg.compute_audio_comb_40hz_db(comb, sample_rate=sr, nfft=8000)
        self.assertIsNotNone(comb_res["audio_comb_40hz_db"])
        self.assertGreater(comb_res["audio_comb_40hz_db"], 15.0)
        self.assertGreater(comb_res["audio_comb_40hz_db"] - clean_res["audio_comb_40hz_db"], 10.0)

        # Silent audio (< -60 dBFS) skips all windows and reports None comb + < -60 dBFS RMS
        silent = [1e-5] * n
        sil_res = rg.compute_audio_comb_40hz_db(silent, sample_rate=sr, nfft=8000)
        self.assertIsNone(sil_res["audio_comb_40hz_db"])
        self.assertLess(sil_res["audio_rms_dbfs"], -60.0)

    def test_rgb24_noise_floor_laplacian_and_psnr(self) -> None:
        w, h = 16, 16
        # Smooth gradient image (natural luma & chroma variance, low Laplacian energy)
        smooth = bytearray()
        for r in range(h):
            for c in range(w):
                smooth.extend((min(255, r * 15), min(255, c * 15), min(255, (r + c) * 7)))
        m_smooth = rg.compute_frame_metrics_rgb24(bytes(smooth), w, h, ref_rgb_bytes=bytes(smooth))
        self.assertGreater(m_smooth["luma_std"], 1.0)
        self.assertGreater(m_smooth["chroma_std"], 1.0)
        self.assertAlmostEqual(m_smooth["frame_psnr_vs_baseline"], 99.0)
        self.assertAlmostEqual(m_smooth["laplacian_ratio_vs_baseline"], 1.0)
        self.assertEqual(m_smooth["nan_inf_count"], 0)

        # Checkerboard pixel noise spikes Laplacian ratio >> 1.35x and drops PSNR << 34 dB
        noisy = bytearray(smooth)
        for r in range(h):
            for c in range(w):
                off = (r * w + c) * 3
                delta = 40 if (r + c) % 2 == 0 else -40
                for ch in range(3):
                    noisy[off + ch] = max(0, min(255, noisy[off + ch] + delta))
        m_noisy = rg.compute_frame_metrics_rgb24(bytes(noisy), w, h, ref_rgb_bytes=bytes(smooth))
        self.assertGreater(m_noisy["laplacian_ratio_vs_baseline"], 1.35)
        self.assertLess(m_noisy["frame_psnr_vs_baseline"], 26.0)

    def test_same_silicon_fail_closed_and_hwm_dual_ratchet(self) -> None:
        meta_4090 = {
            "schema_version": 2, "sm_arch": "sm_89", "gpu_name": "RTX 4090",
            "cuda_version": "12.8", "os": "linux",
        }
        meta_3090 = {**meta_4090, "sm_arch": "sm_86", "gpu_name": "RTX 3090"}

        lat_base = self.tmp / "base_lat.safetensors"
        lat_ok = self.tmp / "cur_lat_ok.safetensors"
        vals = [0.25 * (i % 7 - 3) for i in range(24 * 1 * 2 * 2)]
        write_test_safetensors(lat_base, {"video": ("F32", [24, 1, 2, 2], vals)})
        write_test_safetensors(lat_ok, {"video": ("F32", [24, 1, 2, 2], [v + 1e-4 for v in vals])})

        base_doc = {
            "schema_version": 2,
            "metadata": meta_4090,
            "dry_run": False,
            "ratchet_policy": rg.DEFAULT_RATCHET_POLICY,
            "cases": {
                "h3_ref2va_int8_spark_on": {
                    "dit_s": 10.0, "total_s": 12.0, "wall_ms": 12000.0,
                    "peak_vram_mib": 18000.0, "peak_host_rss_mib": 14000.0,
                    "streamed_blocks": 0, "resolved_codec": "h264", "ram_cap_mode": "none",
                    "audio_comb_40hz_db": 1.2,
                    "compare_mode": "tight", "latent_path": str(lat_base),
                }
            },
        }
        # All-time HWM was faster (9.0 s) than prev tag (10.0 s)
        hwm_doc = {
            **base_doc,
            "cases": {
                "h3_ref2va_int8_spark_on": {
                    **base_doc["cases"]["h3_ref2va_int8_spark_on"],
                    "dit_s": 9.0,
                }
            },
        }

        cur_9_8 = {
            "h3_ref2va_int8_spark_on": {
                "status": "PASS", "dit_s": 9.8, "total_s": 12.2, "wall_ms": 12200.0,
                "peak_vram_mib": 18200.0, "peak_host_rss_mib": 14200.0,
                "streamed_blocks": 0, "resolved_codec": "h264", "ram_cap_mode": "none",
                "audio_comb_40hz_db": 1.8, "compare_mode": "tight", "latent_path": str(lat_ok),
                "params": {"model_family": "h3", "quant": "dit=int8", "lora_mode": "fold", "spark": "on", "vram_budget": "auto", "ram_budget": "auto"},
            }
        }
        # Same silicon: passes vs prev tag (9.8 <= 1.05 * 10.0), but FAILS vs HWM (9.8 > 1.05 * 9.0 = 9.45)!
        fails_prev, mismatch_prev = rg.compare_against_baseline(cur_9_8, base_doc, current_metadata=meta_4090)
        self.assertEqual(fails_prev, [])
        self.assertFalse(mismatch_prev)

        fails_hwm, mismatch_hwm = rg.compare_against_baseline(cur_9_8, hwm_doc, current_metadata=meta_4090, label_prefix="[HWM] ")
        self.assertFalse(mismatch_hwm)
        self.assertTrue(any("[HWM]" in f and "dit_s" in f for f in fails_hwm), fails_hwm)

        # Cross-arch fails closed with mismatch=True unless --allow-cross-arch / --quality-only is passed
        fails_x, mismatch_x = rg.compare_against_baseline(cur_9_8, base_doc, current_metadata=meta_3090)
        self.assertTrue(mismatch_x)
        self.assertTrue(any("SAME-SILICON" in f for f in fails_x))

        fails_x_ok, mismatch_x_ok = rg.compare_against_baseline(
            cur_9_8, base_doc, current_metadata=meta_3090, allow_cross_arch=True
        )
        self.assertFalse(mismatch_x_ok)
        self.assertEqual(fails_x_ok, [])

        # Missing case fails closed unless --allow-subset
        fails_sub, _ = rg.compare_against_baseline({}, base_doc, current_metadata=meta_4090)
        self.assertTrue(any("missing from current run" in f for f in fails_sub))
        fails_sub_ok, _ = rg.compare_against_baseline({}, base_doc, current_metadata=meta_4090, allow_subset=True)
        self.assertEqual(fails_sub_ok, [])

        # 40 Hz audio comb regression > +1.5 dB fails
        cur_comb_bad = {
            "h3_ref2va_int8_spark_on": {**cur_9_8["h3_ref2va_int8_spark_on"], "audio_comb_40hz_db": 4.0}
        }
        fails_comb, _ = rg.compare_against_baseline(cur_comb_bad, base_doc, current_metadata=meta_4090)
        self.assertTrue(any("audio_comb_40hz_db" in f for f in fails_comb), fails_comb)

        # Markdown parameter-matrix summary table includes LoRA, quant, spark, HWM delta
        md = rg.format_comparison_markdown(cur_9_8, base_doc, hwm_doc)
        self.assertIn("| `h3_ref2va_int8_spark_on` |", md)
        self.assertIn("`fold`", md)
        self.assertIn("[hwm ", md)

    def test_dual_mode_tight_ram_and_xfail_and_guard_cmd(self) -> None:
        cg32, fl32 = rg.compute_tight_ram_targets(32 * 1024)
        self.assertEqual((cg32, fl32), ("25G", "24gb"))
        cg64, fl64 = rg.compute_tight_ram_targets(64 * 1024)
        self.assertEqual((cg64, fl64), ("28G", "24gb"))

        # Check xfail_until_wave tags exist on known Wave 2/4/5 cases
        by_id = {s["id"]: s for s in rg.CASE_SPECS}
        self.assertIn("{h3_latent_upscaler}:4+2:spark-warmup=0", by_id["h3_stage2_split_upscale"]["args"])
        self.assertNotIn("--spark-warmup", by_id["h3_stage2_split_upscale"]["args"])
        self.assertEqual(by_id["h3_fl2va_w4a8_turbo8"]["xfail_until_wave"], 2)
        self.assertEqual(by_id["h3_ref2va_tight_ram_cgroup"]["xfail_until_wave"], 4)
        self.assertEqual(by_id["h3_controlnet_8gb_65f"]["xfail_until_wave"], 5)
        self.assertEqual(by_id["h3_ref2va_tight_ram_cgroup"]["supported_os"], ("linux",))

        # Check LoRA modes (none / fold / branch) all covered in CASE_SPECS
        lora_modes = {s["params"]["lora_mode"] for s in rg.CASE_SPECS}
        self.assertTrue({"none", "fold", "branch"} <= lora_modes, lora_modes)

        # Per-case --guard-cmd wraps every command individually
        manifest = rg.load_and_resolve_manifest(self._make_manifest(create_files=True))
        plan = rg.build_case_commands(
            by_id["h3_extend_latent_chain_decode"], manifest, Path("/fake/tela"), self.tmp,
            guard_cmd="sfumato-guard gpu", host_ram_mib=32 * 1024,
        )
        self.assertEqual(len(plan["commands"]), 3)
        for cmd in plan["commands"]:
            self.assertEqual(cmd[:2], ["sfumato-guard", "gpu"])

        # Windows skips Linux-only cgroup case cleanly
        _, skipped_win, errs_win = rg.validate_manifest_for_cases(
            manifest, [by_id["h3_ref2va_tight_ram_cgroup"], by_id["h3_ref2va_ram_budget_24gb"]],
            tier="release", allow_missing=False, check_exists=False, host_os="windows",
        )
        self.assertEqual(errs_win, [])
        self.assertIn("h3_ref2va_tight_ram_cgroup", skipped_win)
        self.assertNotIn("h3_ref2va_ram_budget_24gb", skipped_win)

    def test_vram_leak_exclusive_gpu_and_orphan_fail_closed(self) -> None:
        clean = {"perf_warns": [], "heap_parks": 0, "vram_leak_mb": 0.0, "orphan_count": 0, "oom_killed": False, "exclusive_gpu": True}
        self.assertEqual(rg.evaluate_case_floors("E1_mem_leak_and_request_replay", clean), [])
        leaked = {**clean, "vram_leak_mb": 12.5, "orphan_count": 1, "oom_killed": True, "exclusive_gpu": False}
        fails = rg.evaluate_case_floors("E1_mem_leak_and_request_replay", leaked)
        self.assertTrue(any("vram_leak_mb" in f for f in fails))
        self.assertTrue(any("orphan_count" in f for f in fails))
        self.assertTrue(any("OOM" in f for f in fails))
        self.assertTrue(any("exclusive" in f for f in fails))

    def test_dry_run_command_contracts_and_fail_closed_cli_flags(self) -> None:
        mp_full = self._make_manifest(create_files=True)
        out_json = self.tmp / "dry_receipt.json"
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/release_gate_gpu.py"),
                "--manifest", str(mp_full),
                "--tier", "release",
                "--dry-run",
                "--guard-cmd", "sfumato-guard gpu",
                "--json-out", str(out_json),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 2)
        self.assertEqual(doc["metadata"]["schema_version"], 2)
        self.assertTrue(doc["metadata"]["zero_tuning_flags"])
        self.assertTrue(doc["dry_run"] and doc["passed"])
        self.assertEqual(len(doc["cases"]), len(rg.CASE_SPECS))

        a3_cmds = doc["cases"]["A3_h3_ugc_cara_quant_parity"]["commands"]
        self.assertEqual(len(a3_cmds), 2)
        self.assertIn("dit=w4a8", a3_cmds[1])
        self.assertIn("--request", a3_cmds[1])
        self.assertEqual(a3_cmds[0][:2], ["sfumato-guard", "gpu"])

        # --tier release forbids --allow-missing and --family/--case subsets
        _, _, errs = rg.validate_manifest_for_cases(
            {}, rg.select_cases("release"), tier="release", allow_missing=True, check_exists=False
        )
        self.assertTrue(any("forbidden" in e for e in errs))

        r_sub = subprocess.run(
            [sys.executable, str(ROOT / "scripts/release_gate_gpu.py"), "--manifest", str(mp_full), "--tier", "release", "--family", "h3", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_sub.returncode, 2)

        r_bad_save = subprocess.run(
            [sys.executable, str(ROOT / "scripts/release_gate_gpu.py"), "--manifest", str(mp_full), "--dry-run", "--save", str(self.tmp / "base.json")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bad_save.returncode, 2)

    def test_case_specs_cli_contracts(self) -> None:
        valid_quant_values = {
            "dit": {"auto", "bf16", "int8", "int4", "w4a8", "w4a16", "nvfp4", "nvfp4a8"},
            "text": {"auto", "bf16", "int8", "int4", "w4a8", "w4a16", "nvfp4", "nvfp4a8"},
            "vae-video-dec": {"int8", "int8:bf16", "int4", "fp16"},
            "vae-video-enc": {"int8", "int8:bf16", "int4", "fp16"},
            "attn": {"auto", "bf16", "fp8", "int8"},
        }
        manifest = rg.load_and_resolve_manifest(self._make_manifest(create_files=True))
        for spec in rg.CASE_SPECS:
            cid = spec["id"]
            plan = rg.build_case_commands(spec, manifest, Path("/fake/tela"), self.tmp)
            all_toks = [tok for cmd in plan["commands"] for tok in cmd]
            # Validate --quant values against Tela's real CLI enum set.
            for idx, tok in enumerate(all_toks):
                if tok == "--quant" and idx + 1 < len(all_toks):
                    part, sep, val = all_toks[idx + 1].partition("=")
                    self.assertEqual(sep, "=", f"{cid}: malformed --quant {all_toks[idx + 1]}")
                    self.assertIn(part, valid_quant_values, f"{cid}: unknown --quant part {part}")
                    self.assertIn(val, valid_quant_values[part], f"{cid}: invalid --quant {part}={val}")
            # W4A8 must never pair with folded LoRA.
            has_w4a8 = "dit=w4a8" in all_toks
            lora_vals = [all_toks[i + 1] for i, t in enumerate(all_toks) if t == "--lora" and i + 1 < len(all_toks)]
            active_loras = [lv for lv in lora_vals if lv != "none"]
            if has_w4a8 and active_loras:
                for lv in active_loras:
                    self.assertTrue(lv.endswith(":branch"), f"{cid}: w4a8 requires :branch LoRA, got {lv}")
                self.assertEqual(spec["params"]["lora_mode"], "branch")
            # --controlnet must always pair with --control.
            if "--controlnet" in all_toks:
                self.assertIn("--control", all_toks, f"{cid}: --controlnet missing --control")
            # --ref-tokens codec must always pair with :ref LoRA.
            for idx, tok in enumerate(all_toks):
                if tok == "--ref-tokens" and idx + 1 < len(all_toks) and all_toks[idx + 1].startswith("codec"):
                    self.assertTrue(any(lv.endswith(":ref") for lv in lora_vals), f"{cid}: --ref-tokens codec requires :ref LoRA")
            # --latent-upscaler must include a real checkpoint path and only valid options.cpp modifiers.
            valid_lu_keys = {"split", "denoise", "steps", "size", "sampler", "spark-warmup"}
            for idx, tok in enumerate(all_toks):
                if tok == "--latent-upscaler" and idx + 1 < len(all_toks):
                    parts = all_toks[idx + 1].split(":")
                    head = parts[0]
                    self.assertNotIn(head, ("", "split"), f"{cid}: --latent-upscaler missing checkpoint path")
                    for mod in parts[1:]:
                        if "=" in mod:
                            k, _ = mod.split("=", 1)
                            self.assertIn(k, valid_lu_keys, f"{cid}: invalid --latent-upscaler modifier '{k}'")
                        else:
                            self.assertRegex(mod, r"^(\d+\+\d+|x\d+(?:\.\d+)?)$", f"{cid}: invalid --latent-upscaler token '{mod}'")
            # --extend chain must specify overlap and match expected_frames = 22 + 22 - overlap.
            if spec.get("extend_chain"):
                self.assertEqual(spec["expected_frames"], 39)
                self.assertTrue(any(":5" in tok for tok in all_toks), f"{cid}: --extend missing explicit :5 overlap")

    def test_windows_self_comparison_and_e1_bypass(self) -> None:
        meta_win = {
            "schema_version": 2, "sm_arch": "sm_89", "gpu_name": "RTX 4090",
            "cuda_version": "12.8", "os": "windows",
        }
        cases = {
            "h3_ref2va_tight_ram_cgroup": {"id": "h3_ref2va_tight_ram_cgroup", "status": "SKIPPED", "reason": "os windows not in ('linux',)"},
            "h3_ref2va_ram_budget_24gb": {"id": "h3_ref2va_ram_budget_24gb", "status": "PASS", "dit_s": 10.0, "wall_ms": 15000.0, "peak_vram_mib": 14000.0},
        }
        base_doc = {"schema_version": 2, "metadata": meta_win, "cases": cases}
        fails, mismatch = rg.compare_against_baseline(cases, base_doc, current_metadata=meta_win)
        self.assertFalse(mismatch)
        self.assertEqual(fails, [])

        # On Windows (non-Linux), E1 bypasses Linux-only profile_mem.py and runs direct --request replay.
        by_id = {s["id"]: s for s in rg.CASE_SPECS}
        manifest = rg.load_and_resolve_manifest(self._make_manifest(create_files=True))
        with mock.patch.object(rg.sys, "platform", "win32"):
            plan_win = rg.build_case_commands(by_id["E1_mem_leak_and_request_replay"], manifest, Path("/fake/tela.exe"), self.tmp)
        self.assertNotIn("profile_mem_json", plan_win)
        self.assertIn("replay_latent_path", plan_win)
        self.assertTrue(all("profile_mem.py" not in " ".join(c) for c in plan_win["commands"]))

    def test_end_to_end_frame_psnr_guarded_exclusive_and_ledger_dir(self) -> None:
        # 1. End-to-end frame_psnr_vs_baseline populated & enforced via _decode_first_frame_rgb24
        w, h = 16, 16
        smooth = bytearray()
        for r in range(h):
            for c in range(w):
                smooth.extend((min(255, r * 15), min(255, c * 15), min(255, (r + c) * 7)))
        noisy = bytearray(smooth)
        for i in range(0, len(noisy), 3):
            noisy[i] = min(255, noisy[i] + 50)
        b_media = self.tmp / "base.mp4"
        c_media = self.tmp / "cur.mp4"
        b_media.write_bytes(b"stub")
        c_media.write_bytes(b"stub")
        meta = {"schema_version": 2, "sm_arch": "sm_89", "gpu_name": "RTX 4090", "cuda_version": "12.8", "os": "linux"}
        base_doc = {"schema_version": 2, "metadata": meta, "cases": {"c1": {"status": "PASS", "media_path": str(b_media), "dit_s": 10.0}}}
        cur_cases = {"c1": {"status": "PASS", "media_path": str(c_media), "dit_s": 10.0}}

        def fake_decode(p: Path, width: int = 0, height: int = 0) -> tuple[bytes, int, int]:
            return (bytes(smooth) if p == b_media else bytes(noisy), w, h)

        with mock.patch.object(rg, "_decode_first_frame_rgb24", side_effect=fake_decode):
            fails, mismatch = rg.compare_against_baseline(cur_cases, base_doc, current_metadata=meta)
        self.assertFalse(mismatch)
        self.assertIn("frame_psnr_vs_baseline", cur_cases["c1"]["noise_floor"])
        self.assertTrue(any("frame_psnr_vs_baseline" in f for f in fails), fails)

        # 2. resolve_ledger_dir honors CLI > TELA_BENCH_LEDGER_DIR > ./bench-ledger
        with mock.patch.dict(os.environ, {"TELA_BENCH_LEDGER_DIR": "/env/ledger"}, clear=False):
            self.assertEqual(rg.resolve_ledger_dir(Path("/cli/ledger")), Path("/cli/ledger"))
            self.assertEqual(rg.resolve_ledger_dir(None), Path("/env/ledger"))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TELA_BENCH_LEDGER_DIR", None)
            self.assertEqual(rg.resolve_ledger_dir(None), Path("bench-ledger"))

        # 3. _exec_guarded_command records GPU exclusivity strictly inside the lock boundary
        marker = self.tmp / "excl.json"
        with mock.patch.object(rg, "probe_competing_gpu_pids", side_effect=[[], []]):
            rc = rg._exec_guarded_command(marker, [sys.executable, "-c", "pass"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(marker.read_text(encoding="utf-8"))["exclusive_gpu"])
        with mock.patch.object(rg, "probe_competing_gpu_pids", side_effect=[[9999], []]):
            rc2 = rg._exec_guarded_command(marker, [sys.executable, "-c", "pass"])
        self.assertEqual(rc2, 0)
        self.assertFalse(json.loads(marker.read_text(encoding="utf-8"))["exclusive_gpu"])

    def test_spark_and_a3_strict_fastpath_and_perf_warn_policy(self) -> None:
        manifest = rg.load_and_resolve_manifest(self._make_manifest(create_files=True))
        by_id = {s["id"]: s for s in rg.CASE_SPECS}

        # Dense resident case keeps --strict-fastpath on and rejects spark_reblock/streamed_blocks warnings.
        dense_plan = rg.build_case_commands(by_id["h3_ref2va_int8_spark_off"], manifest, Path("/fake/tela"), self.tmp)
        self.assertIn("--strict-fastpath", dense_plan["commands"][0])
        self.assertTrue(rg.evaluate_case_floors("h3_ref2va_int8_spark_off", {"perf_warns": ["cuda_graph=OFF(spark_reblock)"]}))
        self.assertTrue(rg.evaluate_case_floors("h3_ref2va_int8_spark_off", {"perf_warns": ["cuda_graph=OFF(streamed_blocks)"]}))

        # Spark-on cases omit --strict-fastpath on, allow spark_reblock, and fail on real fallbacks.
        for cid in ("A1_h3_ref2va_crush_int8", "B1_h3_image_diner_16mp", "E1_mem_leak_and_request_replay", "h3_ref2va_int8_spark_on"):
            plan = rg.build_case_commands(by_id[cid], manifest, Path("/fake/tela"), self.tmp)
            for cmd in plan["commands"]:
                self.assertNotIn("--strict-fastpath", cmd, f"{cid}: unexpected --strict-fastpath on spark-on case")
            self.assertEqual(rg.evaluate_case_floors(cid, {"perf_warns": ["cuda_graph=OFF(spark_reblock)"]}), [])
            for bad in (
                "cuda_graph=OFF(capture_failed)",
                "cuda_graph=OFF(low_vram)",
                "cuda_graph=OFF(fallback)",
                "cuda_graph=OFF(default_stream)",
                "cuda_graph=OFF(no_staging)",
                "cuda_graph=OFF(streamed_blocks)",
            ):
                self.assertTrue(rg.evaluate_case_floors(cid, {"perf_warns": [bad]}), f"{cid}: must reject {bad}")

        # A3 omits --strict-fastpath on both passes, allows spark_reblock & streamed_blocks, rejects real fallbacks.
        a3_plan = rg.build_case_commands(by_id["A3_h3_ugc_cara_quant_parity"], manifest, Path("/fake/tela"), self.tmp)
        for cmd in a3_plan["commands"]:
            self.assertNotIn("--strict-fastpath", cmd)
        self.assertEqual(
            rg.evaluate_case_floors(
                "A3_h3_ugc_cara_quant_parity",
                {"perf_warns": ["cuda_graph=OFF(spark_reblock); cuda_graph=OFF(streamed_blocks)"]},
            ),
            [],
        )
        for bad in ("cuda_graph=OFF(capture_failed)", "cuda_graph=OFF(low_vram)", "heap_parks=1 (vram)"):
            self.assertTrue(rg.evaluate_case_floors("A3_h3_ugc_cara_quant_parity", {"perf_warns": [bad]}))

        # RelayVSR cases dynamically resolve expected_frames from their -i input clip (never hardcoded 48).
        seen_paths: list[Path] = []
        orig_probe = rg._probe_video_frame_count
        try:
            rg._probe_video_frame_count = lambda p: (seen_paths.append(p), 73)[1]  # type: ignore[assignment]
            for cid, slot in (
                ("relayvsr_x2_short_audio", "relayvsr_clip_short_audio"),
                ("relayvsr_x2_long_audio", "relayvsr_clip_long_audio"),
                ("relayvsr_x2_tight_vram", "relayvsr_clip_short_audio"),
            ):
                self.assertIsNone(by_id[cid]["expected_frames"])
                self.assertEqual(rg._resolve_expected_frames(by_id[cid], manifest), 73)
                self.assertEqual(seen_paths[-1], manifest[slot])
        finally:
            rg._probe_video_frame_count = orig_probe


        # Guard against non-canonical Ref2VA blurred-guide runs without Pika LoRA + knots.
        for cid in ("h3_ref2va_int8_spark_off", "h3_ref2va_int8_spark_on", "h3_ref2va_int8_vae_int8", "h3_ref2va_bf16_canonical", "h3_int8_mixed_scale_dtype"):
            spec = by_id[cid]
            self.assertNotIn("none", spec["args"], f"{cid}: Ref2VA guide_crush must never run with --lora none")
            self.assertIn("--knots", spec["args"], f"{cid}: Ref2VA guide_crush must include canonical Pika --knots")
            self.assertEqual(spec["expected_frames"], 73, f"{cid}: canonical Scene 1 must be 73 frames")
            self.assertIn("pika_lora", spec.get("optional_slots", ()), f"{cid}: must wire pika_lora")

    def test_fail_closed_media_decode_none_metadata_missing_and_zero_laplacian(self) -> None:
        # 1. probe_media_integrity fails closed on None RGB24 frame decode, None audio PCM decode, and laplacian_energy <= 0.
        fake_mp4 = self.tmp / "clip.mp4"
        fake_mp4.write_bytes(b"stub")
        v_json = json.dumps({
            "streams": [{"nb_read_frames": "73", "duration": "3.0417", "codec_name": "h264", "width": 16, "height": 16}]
        })
        a_json = json.dumps({"streams": [{"duration": "3.0", "codec_name": "aac"}]})

        def fake_ffprobe(cmd, **kwargs):
            if "a:0" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=a_json, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=v_json, stderr="")

        with mock.patch.object(rg.shutil, "which", return_value="/usr/bin/ffprobe"), mock.patch.object(
            rg.subprocess, "run", side_effect=fake_ffprobe
        ), mock.patch.object(rg, "_decode_first_frame_rgb24", return_value=None), mock.patch.object(
            rg, "extract_audio_pcm_32k", return_value=None
        ):
            info = rg.probe_media_integrity(fake_mp4, expected_frames=73, fps=24.0, audio_mode="forced")
        self.assertTrue(any("failed to decode first RGB24 frame" in f for f in info["failures"]), info["failures"])
        self.assertTrue(any("failed to decode audio PCM" in f for f in info["failures"]), info["failures"])

        # Flat constant image -> laplacian_energy == 0.0 MUST fail closed in probe_media_integrity, evaluate_case_floors, and compare_against_baseline!
        flat_rgb = bytes([128, 128, 128] * (16 * 16))
        with mock.patch.object(rg.shutil, "which", return_value="/usr/bin/ffprobe"), mock.patch.object(
            rg.subprocess, "run", side_effect=fake_ffprobe
        ), mock.patch.object(rg, "_decode_first_frame_rgb24", return_value=(flat_rgb, 16, 16)), mock.patch.object(
            rg, "extract_audio_pcm_32k", return_value=[0.1] * 16000
        ):
            flat_info = rg.probe_media_integrity(fake_mp4, expected_frames=73, fps=24.0, audio_mode="forced")
        self.assertTrue(any("laplacian_energy" in f and "<= 0.0" in f for f in flat_info["failures"]), flat_info["failures"])

        floor_fails = rg.evaluate_case_floors("c1", {"noise_floor": {"laplacian_energy": 0.0}})
        self.assertTrue(any("laplacian_energy" in f for f in floor_fails), floor_fails)

        meta = {"sm_arch": "sm_89", "gpu_name": "RTX 4090", "cuda_version": "12.8", "os": "linux"}
        base_doc = {
            "schema_version": 2,
            "metadata": meta,
            "cases": {"c1": {"status": "PASS", "noise_floor": {"laplacian_energy": 12.0}}},
        }
        cur_zero_lap = {"c1": {"status": "PASS", "noise_floor": {"laplacian_energy": 0.0}}}
        cmp_fails, _ = rg.compare_against_baseline(cur_zero_lap, base_doc, current_metadata=meta)
        self.assertTrue(any("laplacian_energy" in f and "<= 0.0" in f for f in cmp_fails), cmp_fails)

        # 2. Missing / empty / "unknown" silicon metadata MUST fail closed (never silently pass).
        self.assertTrue(rg.check_same_silicon_metadata(None, meta))
        self.assertTrue(rg.check_same_silicon_metadata(meta, None))
        for key in ("sm_arch", "gpu_name", "cuda_version", "os"):
            bad_missing = {k: v for k, v in meta.items() if k != key}
            bad_unknown = {**meta, key: "unknown"}
            self.assertTrue(rg.check_same_silicon_metadata(bad_missing, meta), f"missing {key} must fail")
            self.assertTrue(rg.check_same_silicon_metadata(meta, bad_unknown), f"unknown {key} must fail")

        # 3. Partial subset receipt cannot masquerade as full release baseline or PASS receipt.
        partial_base = {**base_doc, "partial_subset": True}
        p_fails, _ = rg.compare_against_baseline({"c1": {"status": "PASS"}}, partial_base, current_metadata=meta)
        self.assertTrue(any("partial_subset" in f for f in p_fails), p_fails)

        mp_full = self._make_manifest(create_files=True)
        r_am = subprocess.run(
            [sys.executable, str(ROOT / "scripts/release_gate_gpu.py"), "--manifest", str(mp_full), "--tier", "release", "--allow-missing", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_am.returncode, 2)

        # Verify partial quick/--case run marks partial_subset=True and status != PASS in receipt.
        q_json = self.tmp / "partial_receipt.json"
        fake_bin = self.tmp / "fake_tela"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        with mock.patch.object(rg, "run_case", return_value={"id": "A1_h3_ref2va_crush_int8", "status": "PASS"}), mock.patch.object(
            rg, "collect_metadata", return_value={**meta, "schema_version": 2, "git_sha": "abc", "timestamp_utc": "2026-01-01T00:00:00Z"}
        ):
            rc_q = rg.main([
                "--manifest", str(mp_full),
                "--bin", str(fake_bin),
                "--tier", "quick",
                "--case", "A1_h3_ref2va_crush_int8",
                "--ledger-dir", str(self.tmp / "ledger"),
                "--json-out", str(q_json),
            ])
        self.assertEqual(rc_q, 0)
        q_doc = json.loads(q_json.read_text(encoding="utf-8"))
        self.assertTrue(q_doc["partial_subset"])
        self.assertEqual(q_doc["status"], "PARTIAL_PASS")
        self.assertNotEqual(q_doc["status"], "PASS")

    def test_serve_v2_soak_gpu_spec_and_multi_cycle_harness(self) -> None:
        by_id = {s["id"]: s for s in rg.CASE_SPECS}
        self.assertIn("serve_v2_soak_gpu", by_id)
        spec = by_id["serve_v2_soak_gpu"]
        self.assertEqual(spec["tiers"], ("release",))
        self.assertTrue(spec["serve_soak"])

        manifest = rg.load_and_resolve_manifest(self._make_manifest(create_files=True))
        plan = rg.build_case_commands(
            spec, manifest, Path("/fake/tela"), self.tmp, guard_cmd="sfumato-guard gpu"
        )
        self.assertEqual(len(plan["commands"]), 1)
        self.assertEqual(plan["commands"][0][:2], ["sfumato-guard", "gpu"])
        self.assertIn("--_run-serve-soak", plan["commands"][0])
        self.assertIn("--start-free", plan["serve_soak_payload"]["serve_cmd"])

        # Live localhost HTTP/SSE server mock exercising:
        # - strict multipart validation (rejects top-level name="audio", requires name="options" with audio=forced)
        # - HTTP/1.1 Transfer-Encoding: chunked SSE with a split-chunk event across 2 chunks
        # - /content, DELETE + 404, POST /free, Prometheus /metrics, SIGTERM drain
        mock_server_script = self.tmp / "mock_tela_serve.py"
        mock_server_script.write_text(
            "import http.server, json, re, signal, sys, threading\n"
            "args = sys.argv[1:]\n"
            "listen = args[args.index('--listen') + 1]\n"
            "api_key = args[args.index('--api-key') + 1]\n"
            "host, port_s = listen.rsplit(':', 1)\n"
            "state = {'renders': 0, 'jobs': {}, 'freed': 0}\n"
            "def _write_chunk(w, b):\n"
            "    w.write(f'{len(b):x}\\r\\n'.encode() + b + b'\\r\\n')\n"
            "    w.flush()\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    protocol_version = 'HTTP/1.1'\n"
            "    def log_message(self, *a): pass\n"
            "    def _send(self, code, body, ctype='application/json'):\n"
            "        self.send_response(code)\n"
            "        self.send_header('Content-Type', ctype)\n"
            "        self.send_header('Content-Length', str(len(body)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(body)\n"
            "    def _auth_ok(self):\n"
            "        if self.headers.get('Authorization') != f'Bearer {api_key}':\n"
            "            self._send(401, b'{}'); return False\n"
            "        return True\n"
            "    def do_GET(self):\n"
            "        if self.path == '/livez': self._send(200, b'{\"alive\":true}'); return\n"
            "        if self.path == '/readyz': self._send(200, b'{\"ready\":true}'); return\n"
            "        if self.path == '/metrics':\n"
            "            txt = (\n"
            "                'tela_ready 1\\n'\n"
            "                'tela_draining 0\\n'\n"
            "                f'tela_renders_total {state[\"renders\"]}\\n'\n"
            "                'tela_requests_total 10\\n'\n"
            "                'tela_vram_free_bytes 24000000000\\n'\n"
            "                'tela_vram_total_bytes 25769803776\\n'\n"
            "                'tela_active_sse_streams 0\\n'\n"
            "            ).encode()\n"
            "            self._send(200, txt, 'text/plain'); return\n"
            "        if not self._auth_ok(): return\n"
            "        if self.path.startswith('/v1/videos/') and self.path.endswith('/events'):\n"
            "            self.send_response(200)\n"
            "            self.send_header('Content-Type', 'text/event-stream')\n"
            "            self.send_header('Transfer-Encoding', 'chunked')\n"
            "            self.end_headers()\n"
            "            _write_chunk(self.wfile, b'event: progress\\ndata: {\"step\":1}\\n\\n')\n"
            "            _write_chunk(self.wfile, b'event: completed\\n')\n"
            "            _write_chunk(self.wfile, b'data: {\"status\":\"completed\"}\\n\\n')\n"
            "            self.wfile.write(b'0\\r\\n\\r\\n')\n"
            "            self.wfile.flush()\n"
            "            return\n"
            "        if self.path.startswith('/v1/videos/') and self.path.endswith('/content'):\n"
            "            vid = self.path.split('/')[3]\n"
            "            if vid not in state['jobs']:\n"
            "                self._send(404, b'{}'); return\n"
            "            self._send(200, b'FAKE_MP4_BYTES', 'video/mp4'); return\n"
            "        self._send(404, b'{}')\n"
            "    def do_POST(self):\n"
            "        ln = int(self.headers.get('Content-Length') or 0)\n"
            "        raw_body = self.rfile.read(ln) if ln else b''\n"
            "        if not self._auth_ok(): return\n"
            "        if self.path == '/v1/videos':\n"
            "            body_text = raw_body.decode('latin1')\n"
            "            if 'name=\"audio\"' in body_text:\n"
            "                self._send(400, b'{\"error\":\"local file paths are not allowed over HTTP for audio\"}'); return\n"
            "            if not re.search(r'name=\"options\"\\r\\n\\r\\naudio=forced\\r\\n', body_text):\n"
            "                self._send(400, b'{\"error\":\"missing options audio=forced\"}'); return\n"
            "            state['renders'] += 1\n"
            "            vid = f'vid_{state[\"renders\"]}'\n"
            "            state['jobs'][vid] = True\n"
            "            self._send(202, json.dumps({'id': vid, 'status': 'queued'}).encode()); return\n"
            "        if self.path == '/free':\n"
            "            state['freed'] += 1\n"
            "            self._send(200, b'{\"status\":\"freed\"}'); return\n"
            "        self._send(404, b'{}')\n"
            "    def do_DELETE(self):\n"
            "        if not self._auth_ok(): return\n"
            "        vid = self.path.split('/')[3]\n"
            "        state['jobs'].pop(vid, None)\n"
            "        self._send(200, b'{\"deleted\":true}')\n"
            "srv = http.server.ThreadingHTTPServer((host, int(port_s)), H)\n"
            "def _stop(*a): threading.Thread(target=srv.shutdown, daemon=True).start()\n"
            "signal.signal(signal.SIGTERM, _stop)\n"
            "srv.serve_forever()\n"
            "srv.server_close()\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )

        soak_cfg = {
            "serve_cmd": [sys.executable, str(mock_server_script)],
            "work_dir": str(self.tmp / "soak_run"),
            "serve_work_dir": str(self.tmp / "soak_srv"),
            "dama_sheet": str(manifest["dama_sheet"]),
            "guide_crush": str(manifest["guide_crush"]),
            "prompt_path": str(manifest["prompt_01_crush"]),
            "expected_frames": 73,
            "fps": 24.0,
            "audio_mode": "forced",
            "cycles": 2,
        }
        good_media = {
            "probed": True,
            "actual_nb_read_frames": 73,
            "video_duration_s": 3.04,
            "audio_duration_s": 3.04,
            "resolved_codec": "h264",
            "noise_floor": {"luma_std": 40.0, "chroma_std": 12.0, "laplacian_energy": 18.0, "nan_inf_count": 0},
            "audio_comb_40hz_db": 0.5,
            "audio_rms_dbfs": -18.0,
            "failures": [],
        }
        soak_out = self.tmp / "soak_out.json"
        with mock.patch.object(rg, "probe_media_integrity", return_value=good_media), mock.patch.object(
            rg, "_probe_gpu_used_vram_mib", side_effect=[320.0, 320.0]
        ):
            res = rg.run_serve_v2_soak(soak_cfg, soak_out)
        self.assertEqual(res["cycles_completed"], 2)
        self.assertEqual(res["sse_events_total"], 4)
        self.assertTrue(res["metrics_ok"])
        self.assertTrue(res["clean_shutdown"])
        self.assertEqual(res["vram_leak_mb"], 0.0)
        self.assertEqual(res["media_failures"], [])
        self.assertTrue(soak_out.is_file())

        # Positive VRAM drift across cycles MUST fail closed!
        with mock.patch.object(rg, "probe_media_integrity", return_value=good_media), mock.patch.object(
            rg, "_probe_gpu_used_vram_mib", side_effect=[320.0, 448.0]
        ):
            res_leak = rg.run_serve_v2_soak(soak_cfg)
        self.assertAlmostEqual(res_leak["vram_leak_mb"], 128.0)
        self.assertTrue(any("VRAM drift" in f for f in res_leak["media_failures"]), res_leak["media_failures"])
        self.assertTrue(rg.evaluate_case_floors("serve_v2_soak_gpu", res_leak))

        # Per-PID VRAM probe isolates server PID from desktop compositor jitter.
        fake_smi = subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="111, 812\n222, 320\n", stderr=""
        )
        with mock.patch.object(rg.shutil, "which", return_value="/usr/bin/nvidia-smi"), mock.patch.object(
            rg.subprocess, "run", return_value=fake_smi
        ):
            self.assertAlmostEqual(rg._probe_gpu_used_vram_mib(222), 320.0)
            self.assertAlmostEqual(rg._probe_gpu_used_vram_mib(999), 0.0)

        # Windows vs POSIX graceful shutdown dispatch (CREATE_NEW_PROCESS_GROUP + CTRL_BREAK_EVENT vs SIGTERM).
        sent_sigs: list[int] = []

        class _FakeProc:
            def send_signal(self, sig: int) -> None:
                sent_sigs.append(sig)

        with mock.patch.object(rg.os, "name", "nt"):
            kw_win = rg._serve_popen_kwargs()
            self.assertIn("creationflags", kw_win)
            rg._request_graceful_shutdown(_FakeProc())  # type: ignore[arg-type]
            self.assertEqual(sent_sigs[-1], getattr(rg.signal, "CTRL_BREAK_EVENT", 1))
        with mock.patch.object(rg.os, "name", "posix"):
            self.assertEqual(rg._serve_popen_kwargs(), {})
            rg._request_graceful_shutdown(_FakeProc())  # type: ignore[arg-type]
            self.assertEqual(sent_sigs[-1], rg.signal.SIGTERM)

        # Non-zero --_run-serve-soak preserves soak_out.json diagnostics in run_case().
        fail_work = self.tmp / "soak_fail_case"
        fail_work.mkdir()
        expected_out = fail_work / "serve_v2_soak_gpu_soak_out.json"
        expected_out.write_text(
            json.dumps({
                "cycles_completed": 2,
                "sse_events_total": 4,
                "metrics_ok": True,
                "clean_shutdown": True,
                "post_free_vram_mib": [320.0, 448.0],
                "vram_leak_mb": 128.0,
                "media_failures": ["multi-cycle POST /free VRAM drift=128.00 MiB"],
                "perf_warns": [],
            }),
            encoding="utf-8",
        )
        with mock.patch.object(
            rg.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cmd"], 1, stdout="", stderr=""),
        ), mock.patch.object(rg, "probe_competing_gpu_pids", return_value=[]):
            rc_res = rg.run_case(spec, manifest, Path("/fake/tela"), fail_work, dry_run=False)
        self.assertEqual(rc_res["status"], "ERROR")
        self.assertEqual(rc_res["vram_leak_mb"], 128.0)
        self.assertIn("VRAM drift", rc_res["error"])
        self.assertEqual(rc_res["serve_soak"]["post_free_vram_mib"], [320.0, 448.0])


if __name__ == "__main__":
    unittest.main()
