# Looped-H3 v2.1 Verification Notes (`feat/h3-looped`)

`hibalos/tela` の `feat/h3-looped` ブランチ（base: `sfumato-ai/tela` v0.6.1 `f606750`）で行った実装検証・低 VRAM 実測・Ref2VA 比較アブレーションの要点まとめです（動画バイナリは未収録）。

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

### Ref2VA（参照画像 2 枚・各 `636×636` 実効 `640×640`）

| 条件 | VRAM 予算 | 実行時間 (Tela) | Peak VRAM (SMI) | Audio Tail KV | 14GB との映像一致 |
|---|---|---:|---:|---|---|
| Looped R=2 + Audio Tail（反復横跳び） | `14gb` | 172.93 s | 13,254 MiB | `proxy_gpu_int8` (672×384) | 基準 |
| Looped R=2 + Audio Tail（反復横跳び） | `10gb` | 291.22 s | **9,052 MiB** | `recompute`（※） | **124/124f バイト完全一致** |
| Looped R=2/R=3 + Audio Tail auto（縄跳び） | `14gb` | DiT 88.3s / 97.2s | 13,216 MiB | `proxy_gpu_int8` (**448×256**) | — |

※ 参照画像トークンは BF16 KV 保護されるため、10GB 予算（実効 8,960 MiB）＋参照 2 枚では `auto` の DiT 常駐 3 GiB ガードにより安全に `recompute` へフォールバック。14GB 予算＋参照 2 枚では `--audio-tail-proxy-edge 0`（既定の `384→256→192` 自動縮小）により `448×256` へ自動縮小して完走。

## 3. Ref2VA 画質アブレーション知見

### A. 全身引き・高速横移動（反復横跳び、主要 8 条件 / 全 11 条件計測、`1344×768`・124f・Seed 42・14GB）

| 条件 | ベースモデル | DiT / VAE | 全体鮮鋭度 | 顔鮮鋭度 (動作時) | 動き量 L1 | 背景 2 階差分 (静止窓) |
|---|---|---:|---:|---:|---:|---:|
| **Looped R2 (INT8 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 102.7s / 13.2s† | **195.9** | 283.8 | 7.17 | 1.15 |
| **Looped R2 (FP16 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 66.6s / 23.9s | 195.2 | 281.9 | 7.16 | 1.17 |
| **Looped R3 (FP16 VAE)** | `SingularityV3 × 10ErosMaxRaw` | 76.6s / 25.4s | 189.3 | 335.6 | 7.15 | 0.96 |
| **25-step CFG 1.0** | `SingularityV3 × 10ErosMaxRaw` | 240.3s / 8.9s | 103.5 | 190.5 | 6.37 | 1.29 |
| **Looped R2** | 純正 `Singularity_ref2va_v3` | 228.7s* / 11.5s | 180.8 | 209.5 | **8.30** | 3.62 |
| **Looped R3** | 純正 `Singularity_ref2va_v3` | 238.4s* / 11.3s | 176.5 | 230.7 | 7.62 | 2.25 |
| **25-step CFG 1.0** | 純正 `Singularity_ref2va_v3` | 239.7s / 8.9s | 110.4 | 173.2 | 5.43 | **0.39** |
| **25-step CFG 1.0** | MiniMax 公式 `minimax_h3_ref2va` | 239.9s / 9.0s | 97.0 | **340.8** | 5.33 | 2.30 (カメラ揺れ) |

*†`d57745d` 音声 Tail なし対照での INT8 VAE デコードは 11.4s（表の 13.2s は `a89e98f`・Tail あり実測）。\*純正 V3 の Looped R2/R3 は `--audio-tail-proxy-edge 384` 明示により `recompute` になった時間を含む。*

### B. 上半身アップ・縄跳び（Looped vs Pika 6-step vs AnyFlow 2.0 vs マージ / TurboFusion8s、Seed 42・14GB）

| 条件 | ベースモデル | DiT 秒 | 顔類似度 (ArcFace)↑ | 顔鮮鋭度↑ | ハム鮮鋭度↑ | 背景変動↓ |
|---|---|---:|---:|---:|---:|---:|
| **T1｜Pika 6-step** (`br+tl`) | **MiniMax 公式 `minimax_h3_ref2va`** | 60.5s | **0.500** | **78.2** | 99.0 | **0.333** |
| **03｜Pika 6-step** (`tl+br`) | **MiniMax 公式 `minimax_h3_ref2va`** | 60.5s | 0.459 | 89.5 | 119.7 | 0.362 |
| **05｜AnyFlow 2.0 4-step** | **MiniMax 公式 `minimax_h3_ref2va`** | **38.8s** | — | 62.5 | 139.2 | 0.447 |
| **06｜25-step CFG 1.0** | **MiniMax 公式 `minimax_h3_ref2va`** | 231.4s | — | 58.7 | 67.8 | 0.475 |
| **04｜Pika 6-step** | 純正 `Singularity_ref2va_v3` | 60.3s | 0.318 | 60.1 | 79.3 | 1.660 |
| **01｜Looped R3** (既定) | 純正 `Singularity_ref2va_v3` | 97.2s | 0.329 | 45.8 | **147.8** | 3.378 |
| **02｜Looped R2** | 純正 `Singularity_ref2va_v3` | 88.3s | — | 35.5 | 177.7 | 1.657 |
| **M1｜Raw マージ + Pika 6** | `SingularityV3 × 10ErosMaxRaw` | 60.7s | 0.373 | 41.2 | 49.8 | 0.715 |
| **M2｜TurboFusion8s** (12/3) | 同 TurboFusion8s 焼き込み版 | 76.8s | 0.322 | 20.4 | 111.4 | 0.448 |
| **M3｜TurboFusion8s** (6/3) | 同 TurboFusion8s 焼き込み版 | 76.7s | 0.280 | 22.2 | 105.2 | 0.446 |

*※ 参照画像 `ref_br.png` / `ref_tl.png` は元が `636×636`（約 0.39 MP）であり、Tela（`geometry.cpp`）は参照を拡大しないため `--ref ...:0.4mp` と `:0.92mp` はどちらも実効 `640×640`。`TurboFusion8s` は `LightX2V 1.0 + Pika Ref2VA Flex 0.4 + Larry Turbo v4 EMA 0.4` 焼き込み済みのため外付け Pika 等の重ね掛け禁止。*

### 得られた技術的ポイント

1. **INT8 Video VAE は画質劣化・チラつきの原因ではない**: FP16 Video VAE と PSNR **41.03 dB**（MAE `1.57/255`）で目視差・背景フリッカー差ともほぼゼロ、デコードは約 **2.1 倍高速**（11.4s vs 23.9s）。
2. **CFG 設定の注意**: 今回検証した MiniMax-H3 / Singularity 系チェックポイントは CFG 蒸留済みのため **25-step 検証でも `--cfg 1.0 --shift 6/3 --spark on`** を採用（`SingularityV3 × 10ErosMaxRaw` に `--cfg 4.5` を当てると緑かぶり・過飽和の CFG 焼けが発生）。
3. **背景チラつきは「4-step 全般」ではなく構成・シーン依存**: 同じ 4-step の AnyFlow 2.0（`0.447`）や 6-step の Pika 公式 H3（`0.333〜0.362`）は 25-step（`0.475`）と同等以下に静かだった一方、純正 Singularity V3 + Looped / `pi-H3` では背景変動が大きめに出た。また R2 vs R3 の背景安定性は反復横跳びでは R3 有利（`3.62 → 2.25`）、縄跳びでは R2 有利（`1.66` vs `3.38`）とシーン依存で逆転した。
4. **Looped ノブ弱め調整（`alpha-mult 0.65 / lora-scale 0.75`）は非推奨**: 縄跳び 1 シードで背景変動は下がった（`3.38 → 1.37`）が顔鮮鋭度低下（`45.8 → 37.0`）と胸部付近の変形アーティファクトが出た。
5. **実用上の使い分け（今回の検証範囲）**:
   - **Ref2VA（人物の顔維持・背景安定・速度重視）**: **MiniMax 公式 `minimax_h3_ref2va` ＋ Pika H3 Flex 6-step**（DiT ~60s、3 シードとも安定）または **AnyFlow 2.0 4-step**（DiT ~39s、下見に最適）が第一候補。
   - **T2VA・会話／環境音重視**: Looped-H3（純正 `Singularity_ref2va_v3`、INT8 Video VAE、`--audio-tail-proxy-edge 0`）または任意の H3 動画に対する単独 Clean Audio Tail（`--audio-tail v2a_fresh`）。

## 4. 未検証事項・統合メモ

- **未検証**: Compute Sanitizer 3 検査（Windows WDDM デバッガ設定未変更のため未実施）、物理 12GB GPU 実機（10/11GB は 16GB GPU 上の予算制限模擬）、Windows MSVC ビルド、`tela serve` 長時間連続運転、追加 `:branch` LoRA 併用時のヘッド分割丸め差、高解像度原画（982×982 以上）での実効 `0.92mp` 比較。
- **`origin/feat/h3-sol-crisp-vae` との統合**: マージ時に `native/src/models/h3/options.cpp` の `resolve_vae_paths` のみ 1 箇所競合するため、両ブランチの encoder 判定を残して統合すること。
