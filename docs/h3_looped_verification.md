# Looped-H3 v2.1 Verification Notes (`feat/h3-looped`)

`hibalos/tela` の `feat/h3-looped` ブランチ（base: `sfumato-ai/tela` v0.6.1 `f606750`）で行った実装検証・低 VRAM 実測・画質アブレーションの要点まとめです（動画バイナリは未収録）。

## 1. テスト・ゲート通過状況

- **Lint / Style**: `scripts/premerge_gate.py --mode lint` PASS（`style_scan --strict --check-dead-wiring` 0 件、`perf_lint --strict` 0 違反、ComfyUI ノードテスト 12/12 PASS）
- **CPU テスト**: 112/112 PASS、MT 36×5 PASS、`test_h3_looped`（単体＋実アダプタ読み込み）PASS
- **CUDA ビルド**: CUDA 12.8 / 13.4 とも新規カーネル 65 件・レジスタスピルゼロ
- **GPU L0 / CTest**: RTX 5070 Ti 16GB（WSL2 Ubuntu 24.04 / CUDA 13.4）で CTest 5/5 PASS、`test_h3_looped_kernels --fast` PASS（0 skip、常駐 50 / 1 / 0 ブロックでビット完全一致）
- **VRAM 不足時の安全終了**: 単独 `--audio-tail v2a_fresh`・`--vram-budget 2gb` で Phase 1 推論開始前に `audio tail phase 1 needs at least ... bytes` で安全終了（CUDA OOM なし）

## 2. 速度・低 VRAM 実測（RTX 5070 Ti 16GB / WSL2 / `1344×768`・124f・Seed 42）

### T2VA（参照なし・`Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot`）

| 条件 | VRAM 予算 | 実行時間 (RAW) | Peak VRAM (SMI) | Audio Tail KV | 14GB との映像一致 |
|---|---|---:|---:|---|---|
| Looped R=2 + 384p Proxy Tail | `14gb` | **106.68 s** (Phase1 60.8s + Tail 45.9s) | 13,204 MiB | `proxy_gpu_int8` (672×384) | 基準 |
| Looped R=2（12GB 模擬） | `11gb` | OOM なし完走 | 10,140 MiB | `proxy_gpu_int8` (320×192) | **124/124f バイト完全一致** |
| Looped R=2（10GB 模擬） | `10gb` | OOM なし完走 | **9,030 MiB** | `proxy_gpu_int8` (320×192) | **124/124f バイト完全一致** |

- 同一 GPU・同一解像度の ComfyUI 移植版（169.44 s）比で、14GB 条件は約 37% 短縮。

### Ref2VA（参照画像 2 枚・各 `0.4mp`）

| 条件 | VRAM 予算 | 実行時間 (Tela) | Peak VRAM (SMI) | Audio Tail KV | 14GB との映像一致 |
|---|---|---:|---:|---|---|
| Looped R=2 + Audio Tail | `14gb` | 172.93 s | 13,254 MiB | `proxy_gpu_int8` (672×384) | 基準 |
| Looped R=2 + Audio Tail | `10gb` | 291.22 s | **9,052 MiB** | `recompute`（※） | **124/124f バイト完全一致** |

※ 参照画像トークンは品質保護のため BF16 KV のまま保持されるため、10GB 予算（実効 8,960 MiB）＋参照 2 枚では `auto` の DiT 常駐 3 GiB ガードにより安全に `recompute` へフォールバック。参照 2 枚付き 10GB で速度優先する場合は `--audio-tail-kv proxy_gpu_int8 --audio-tail-proxy-edge 192` を明示指定。通常は `--audio-tail-proxy-edge 0`（既定の `384→256→192` 自動縮小）推奨。

## 3. Ref2VA 高速動作（反復横跳び）アブレーション知見

全身引き構図＋高速な横移動（`1344×768`・124f・Seed 42・14GB）で、3 ベースモデル×各設定（全 11 条件）を比較した結果：

| 条件 | ベースモデル | DiT / VAE | 全体鮮鋭度 | 顔鮮鋭度 (動作時) | 動き量 L1 | 背景 2 階差分 (静止窓) |
|---|---|---:|---:|---:|---:|---:|
| **Looped R2 (INT8 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 102.7s / 13.2s | **195.9** | 283.8 | 7.17 | 1.15 |
| **Looped R2 (FP16 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 66.6s / 23.9s | 195.2 | 283.8 | 7.16 | 1.17 |
| **Looped R3 (FP16 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 76.6s / 25.4s | 189.3 | — | 7.15 | 0.96 |
| **25-step CFG 1.0** | `SingularityV3 × 10ErosMaxRaw` | 240.3s / 8.9s | 103.5 | 190.5 | 6.37 | 1.29 |
| **Looped R2** | **純正 `Singularity_ref2va_v3`** | 228.7s* / 11.5s | 180.8 | 209.5 | **8.30** | 3.62 |
| **Looped R3** | **純正 `Singularity_ref2va_v3`** | 238.4s* / 11.3s | 176.5 | 230.7 | 7.62 | 2.25 |
| **25-step CFG 1.0** | **純正 `Singularity_ref2va_v3`** | 239.7s / 8.9s | 110.4 | 173.2 | 5.43 | **0.39** |
| **25-step CFG 1.0** | **MiniMax 公式 `minimax_h3_ref2va`** | 239.9s / 9.0s | 97.0 | **340.8** | 5.33 | 2.30 (カメラ揺れ) |

*\*純正 Singularity V3 の Looped R2/R3 は `--audio-tail-proxy-edge 384` 明示により `recompute` になった時間を含む。*

### 得られた技術的ポイント

1. **INT8 Video VAE は画質劣化・チラつきの原因ではない**: FP16 Video VAE と PSNR **41.03 dB**（MAE `1.57/255`）で目視差・背景フリッカー差ともにほぼゼロ。デコードは INT8 の方が約 **2.1 倍高速**（11.4s vs 23.9s）。
2. **XSA・R=2・マージモデル単独では動作時の顔ボケは説明できない**: `--looped-xsa off`、R=3、純正 Singularity V3 単体版のいずれも高速移動ピークでの顔ボケは再現した。一方で Singularity V3 上では 25-step より Looped（4-step）の方が全体・顔ともにシャープ。
3. **25-step は必ず `--cfg 1.0`**: MiniMax-H3 / Singularity 系は CFG 蒸留済みのため、`--cfg 4.5` を当てると緑かぶり・過飽和・二重輪郭の CFG 焼けが発生する。`--cfg 1.0 --shift 6/3 --spark on` が適正。
4. **背景チラつき（フリッカー）の原因と対策**: 静止背景の往復チラつきは **4-step 蒸留（後半 `pih3_step23_aligned` 2 ステップ仕上げ）由来**（純正 V3 の 25-step は `0.39` に対し 4-step R2 は `3.62`）。**R=2 → R=3 にすると背景フリッカーが約 38%・輝度チラつきが半減以上低下**する。
5. **使い分けの目安**:
   - **T2VA・会話／環境音重視・中速の動き**: Looped-H3（`--looped-loops 3` 推奨、速度優先時は `2`、INT8 Video VAE・`--audio-tail-proxy-edge 0`）
   - **激しい動き・静止背景の完全安定・Ref2VA の顔安定性最優先**: MiniMax 公式 `minimax_h3_ref2va` 25-step（`--cfg 1.0 --shift 6/3 --spark on`）または Ref2VA 専用蒸留（Pika 6-step / AnyFlow2）

## 4. 未検証事項・統合メモ

- **未検証**: Compute Sanitizer 3 検査（Windows WDDM デバッガ設定未変更のため未実施）、物理 12GB GPU 実機（10/11GB は 16GB GPU 上の予算制限模擬）、Windows MSVC ビルド、`tela serve` 長時間連続運転、追加 `:branch` LoRA 併用時のヘッド分割丸め差。
- **`origin/feat/h3-sol-crisp-vae` との統合**: マージ時に `native/src/models/h3/options.cpp` の `resolve_vae_paths` のみ 1 箇所競合するため、両ブランチの encoder 判定を残して統合すること。
