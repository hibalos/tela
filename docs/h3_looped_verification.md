# Looped-H3 v2.1 Verification Notes (`feat/h3-looped`)

`hibalos/tela` の `feat/h3-looped` ブランチ（base: `sfumato-ai/tela` v0.6.1 `f606750`）で行った実装検証・低 VRAM 実測・Ref2VA 比較アブレーションの要点まとめです（動画バイナリは未収録）。

## 1. テスト・ゲート通過状況

- **上流追従と計測時点**: 現在の `feat/h3-looped` は v0.6.3（`2fad9cd`）へ追従済み。ただし Section 2〜4 の既存の実機ベンチ・画質比較は **v0.6.1 時点の計測結果** であり、v0.6.3 追従後の再計測値ではない。
- **`fp4_dense_120a.cu` の CUDA バージョンガード**: CUDA 12.8 では `issue` の事前計算ポインタ版（`kg`/`vg`/`ksg`/`vsg`/`ks2_h`）を用い、CUDA 13+ では `head_tile` 遅延計算版を用いるガード（`__CUDACC_VER_MAJOR__ < 13`）により、CUDA 12.8 `sm_120a` のスピル回帰を解消してスピル 0（STL/LDL 0）を確認済み（CUDA 13.4 の既知スピルは別途ベースライン管理）。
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
   - **Ref2VA（人物の顔維持・背景安定・速度重視）**: **MiniMax 公式 `minimax_h3_ref2va` ＋ Pika H3 Flex 6-step**（DiT ~60s、ArcFace `0.46〜0.54`、4 本中 3 本で背景変動 `0.33〜0.36`・Seed 101 のみ `1.96`）または動きの下見用に **AnyFlow 2.0 4-step**（DiT ~39s、ArcFace `0.382`、既定 `--spark-warmup 0.2` 推奨）。参照画像が小さい（636px 等）場合は事前に短辺 768px 程度へ拡大入力すると、DiT +2s・VRAM +0.05 GiB で顔・小物の鮮鋭度が両シードとも向上した（Seed 42: 顔 `78.2→86.1` / ハム `99.0→134.8`・ただし縄の重なり等で ArcFace `0.500→0.445` に低下、Seed 2026: 顔 `104.0→130.9` / ArcFace `0.474→0.489`・背景変動 `0.361→0.448`）。
   - **T2VA・会話／環境音重視**: Looped-H3（純正 `Singularity_ref2va_v3`、INT8 Video VAE / Sol-H3-VAE INT8、`--audio-tail-proxy-edge 0`、詳細は Section 5）。なお単独 `--audio-tail` は Phase 1 で `:fold` 済み LoRA を外さない点と、`v2a_fresh` は元の台詞・笑い声を保持せず公式ベース `u=1.0` 固定 KV 条件でヒス破綻が起きた点（下記 Section 4）に注意。

## 4. 音声リファイン・低解像度 `--dub`・参照解像度・Spark 追加検証（RTX 5070 Ti / `1344×768`・124f）

- **部分再ノイズ（`audio_sdedit` 実験、公式ベース／非 Turbo マージベース・12-step Euler・`448×256` Proxy KV）**:
  - `T1`（公式＋Pika 6-step）では `u = 0.10〜0.20`（$\sigma_a = 0.25〜0.43$）のみ元の笑い声・リズムを保ちつつ静寂フロアが `-1.4〜-2.6 dB` 改善（Pika LoRA のままの対照 `u = 0.20` でも `-6.4 dB` 改善）。
  - `u = 0.50`（$\sigma_a = 0.75$）では笑い声が消滅、`u = 1.00`（`v2a_fresh`・固定 KV）では 3–9 kHz が 96% を占めるヒスノイズへ破綻した。`M2`（`TurboFusion8s`）の硬い金属クリックも浅い `u` では解消しなかった。
  - 一方、`u = 0.20` における **`448×256` Proxy KV（DiT 21.2s）vs フル `1344×768` `recompute`（DiT 161.5s）** は包絡線相関 **0.9982**・波形相関 **0.9810** で聴感ほぼ同一（7.6 倍高速）。
- **既存 `--dub` の低解像度条件付け（`--dub T1.mp4 --size 448x256`）**:
  - 12-step で **DiT 16.70s**（フル解像度 `1344×768` `--dub` の DiT `101.78s` 比 **6.1 倍高速**、読込込みの CLI 全体は `207.7s` vs `254.2s`）、20-step でも DiT `28.01s`（CLI 全体 `124.9s`）。元映像（`1344×768`）は `-c:v copy` で SHA-256 完全一致、3–9 kHz 比も `5.5〜6.3%` とヒス破綻なし。ただし実聴では 3 条件（D1〜D3）すべてに持続的なパチパチ音（rolling crackles）が残り、最終音質は Pika 同時生成の原音が上のため、無音動画への高速な仮アフレコ用途向き。
- **AnyFlow 2.0 4-step の `--spark-warmup`**: `0.5`（2 dense / 2 sparse）は既定 `0.2`（1 dense / 3 sparse）より背景変動は微減（`0.447→0.421`）したものの、顔・ハムスター鮮鋭度が低下し DiT も `+13.3%`（`38.8→44.0s`）増加したため既定 `0.2` 推奨。

## 5. Sol-H3-VAE / MiniMax-H3 CrispVAE 統合・T2VA 3 シーン検証（`feat/h3-looped-sol-crisp-vae` @ `c887b3c`）

### A. Sol-H3-VAE / CrispVAE デコーダ実測（RTX 5070 Ti / CUDA 13.4 / `1344×768`・124f）

- 7 ターゲットビルド PASS、CPU 4/4 PASS、GPU L0 2/2（`test_h3_looped_kernels --fast`, `test_video_vae_fast_kernels`）PASS（skip 0）。
- エンドツーエンド `Looped R2 + Proxy Audio Tail (672×384) + Sol-H3-VAE INT8 + Stock FP16 encoder` 完走（`FastDecoder` × 2、`ProxySink::write_frame` × 124、Peak `13.91 GiB`、OOM・Proxy fallback・色異常なし）。

| INT8 Video VAE（公開モデル＋Tela ネイティブデコーダ） | デコード時間（音声込み） | Peak VRAM | Y-PSNR (vs Stock) | Y-SSIM | 鮮鋭度 (Lap.) |
|---|---:|---:|---:|---:|---:|
| Stock INT8 | 10.317 s | 4,050 MiB | 基準 | 基準 | 27.69 |
| **Sol-H3-VAE INT8**（`Efficient-Large-Model/Sol-H3-VAE`） | **5.249 s（1.97×）** | **3,620 MiB** | **39.96 dB** | **0.9868** | 30.76 |
| **MiniMax-H3 CrispVAE INT8**（`indhic-ai/MiniMax-H3-CrispVAE`） | **6.236 s（1.65×）** | **3,668 MiB** | **39.63 dB** | **0.9861** | **34.14** |

*※ 1:1 目視では色ズレなし・高 PSNR を維持しつつ、髪・歯・指先の極細部は Stock よりわずかに滑らかに見える箇所あり。*

### B. T2VA 本領比較（3 シーン × 3 方式、Sol-H3-VAE INT8・`1344×768`・124f・Seed 42・14GB・N=1）

- **A（ハイブリッド・Tail なし）**: 純正 `Singularity_ref2va_v3`（前半 `loops=0`）＋後半 `pi-H3`、Tail なし・Grain `0`
- **B（Looped R=3 + Tail）**: 純正 `Singularity_ref2va_v3` ＋ `Looped R=3` ＋ `Clean Audio Tail (auto)`（音声条件付けプロキシ `448×256`）＋ `Grain 0.85`
- **C（公式 + Pika 6-step）**: MiniMax 公式 `minimax_h3_ref2va`（参照なしで使用）＋ `Pika H3 Flex 6-step`

| シーン | A（Tail なし） | B（Looped R=3 + Tail） | C（公式 + Pika 6-step） |
|---|---|---|---|
| **S1：静かな図書館**<br>（無音・紙音） | `p10 −40.4 dB` / RMS `−36.3` / 低域 **76.3%** / 鮮鋭度 **319.8** / 背景 **0.69** | `p10 −59.4 dB` / RMS `−52.8`（`−50.3 LUFS`）/ 試聴で紙音のみ・幻聴なし / 鮮鋭度 `220.2` / 背景 `0.78` | `p10 −70.3 dB` / **`no speech` 指定なのに 2.5s 付近で女性発話混入**（`−18.1 LUFS`）/ 鮮鋭度 `106.6` / 背景 `2.56` |
| **S2：雨のカフェ会話**<br>（英語台詞） | `p10 −42.8 dB` / RMS `−31.6` / 鮮鋭度 `16.6` / 背景 `0.71` | `p10 −58.7 dB` / RMS `−27.0`（相対フロア改善約 `20.4 dB`）/ 鮮鋭度 **22.0** / 背景 **0.46** | `p10 −68.3 dB` / 音圧過大（`−8.7 LUFS`, Peak `−0.04 dB`）/ 鮮鋭度 `15.3` / 背景 `0.58` |
| **S3：シェフの手元**<br>（5 本指・包丁） | `p10 −32.7 dB` / 低域 **44.1%** / 鮮鋭度 `19.7` / 背景 `19.4` | `p10 −53.0 dB` / 低域 **3.5%** / 鮮鋭度 **37.7** / 背景 `21.0` / 試聴で自然な木製打音 | `p10 −53.0 dB` / 低域 `0.4%` / **Peak `+0.31 dB` クリップ** / 鮮鋭度 `25.7` / 背景 **4.03** / 刃側面への整列堆積顕著 |
| **DiT ＋ 最終 VAE 工程** | `51.0–51.3s + 4.1–4.7s`（CLI 全体 `168.3–263.8s`） | **`87.2–87.4s`（Tail・Proxy 込み）`+ 8.8–9.7s`**（CLI 全体 `232.7–388.6s`） | `54.7–55.2s + 4.4–4.6s`（CLI 全体 `191.3–272.0s`） |

*※ `A→B` は Looped R=3・Audio Tail・Grain 0.85 の複合効果。別検証（Tail あり同士比較）では `OFF −59.05` / `R=2 −59.80` / `R=3 −59.59 dBFS` と静けさはほぼ同等であり、ノイズフロア低下は主に Audio Tail の寄与。S1 の `B` は全体 RMS も `−16.5 dB` 下がっており、RMS 基準の相対改善は約 `2.5 dB`（S2 約 `20.4 dB`、S3 約 `14.5 dB`）。S3 の `B` でも包丁側面に多数のネギが付着する場面はあるが、まな板への堆積とブレ解消は `C` より自然。CLI 全体の増加は WSL2 マウント越しのモデル読込 I/O を含む。*

## 6. 未検証事項・統合メモ

- **未検証**: Compute Sanitizer 3 検査（Windows WDDM デバッガ設定未変更のため未実施）、物理 12GB GPU 実機（10/11GB は 16GB GPU 上の予算制限模擬）、Windows MSVC ビルド、`tela serve` 長時間連続運転、追加 `:branch` LoRA 併用時のヘッド分割丸め差、高解像度原画（982×982 以上）での実効 `0.92mp` 比較、全段 `pi-H3` 単体や `Singularity V3 + Pika 6-step` による T2VA 比較。
- **`origin/feat/h3-sol-crisp-vae` との統合**: 本ブランチ `feat/h3-looped-sol-crisp-vae` で管理（`native/src/models/h3/options.cpp` の `resolve_vae_paths` と `pipeline/audio_tail.cpp` の checkpoint 別 `host_bytes` を統合）。
