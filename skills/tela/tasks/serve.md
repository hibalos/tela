# Task: Persistent HTTP Server (`tela serve`) & ComfyUI Thin Nodes

**When to use:** Run multiple renders back-to-back with warm weights and prefix caches (0 MiB VRAM drift), integrate `tela` into an app or service over OpenAI-compatible HTTP endpoints, or drive `tela` from ComfyUI with zero Python CUDA overhead. For model-specific checkpoint names and prompt syntax, read your model guide in `../models/`.

## Endpoint map

| Method & Path | Mode | Purpose |
|---|---|---|
| `GET /health` | sync | Server status (`ok`, `ready`, GPU name, free/total VRAM, residency, queue counts) |
| `POST /free` | sync | Park/unload VRAM without stopping the server (~0.5 s restore) |
| `GET /livez` | sync | Liveness probe (`200` `{"status":"ok","alive":true}`) |
| `GET /readyz` | sync | Readiness probe (`200` when loaded and not draining, else `503` + `Retry-After: 2`) |
| `GET /metrics` | sync | Prometheus text metrics (`tela_ready`, `tela_jobs_queued`, `tela_jobs_active`, `tela_requests_total`, `tela_renders_total`, `tela_vram_free_bytes`) |
| `GET /v1/models` | sync | List probed `.safetensors` checkpoints across all active roots (`diffusion_models/` and `upscale_models/`) with `capabilities` and `upscaler` |
| `GET /v1/models/{id}` | sync | Inspect a single installed checkpoint card |
| `GET /v1/refmods` | sync | List `refmods/*.safetensors` bundles (`data[].id`); requires Bearer auth when `--api-key` is set, `405 Allow: GET` on other methods |
| `POST /v1/images/generations` | sync | Image generation (`response_format`: `b64_json` or `url` → `GET /v1/images/{id}/content`) |
| `GET /v1/images/{id}/content` | sync | Stream generated `image/png`, `image/jpeg`, or `image/webp` artifact for `response_format: "url"` |
| `POST /v1/images/edits` | sync | Reference-conditioned edit or masked inpaint (multipart or JSON) |
| `GET /v1/videos` | sync | Paginated list of video jobs (`limit` `1..100`, `after`, `order` `asc`/`desc`) |
| `POST /v1/videos` | async (`202`) | Enqueue video job (JSON or multipart); returns `{"id":"vid_...","status":"queued",...}` |
| `POST /v1/videos/{id}/remix` | async (`202`) | Remix a completed video job (`prompt` plus optional overrides); attaches source MP4 and sets `remixed_from_video_id` |
| `GET /v1/videos/{id}` | sync | Poll async video job (`queued` \| `in_progress` \| `completed` \| `failed`, `progress` `0..100`, `preview_available`) |
| `GET /v1/videos/{id}/preview` | sync | Fetch latest live preview `image/png` while `in_progress` (`404` before first frame or after finish) |
| `GET /v1/videos/{id}/events` | SSE | Live Server-Sent Events progress stream (`event: progress`, `completed`, `failed`) |
| `GET /v1/videos/{id}/content` | sync | Download completed `video/mp4` |
| `DELETE /v1/videos/{id}` | sync | Delete job entry and temporary `.mp4` |
| `POST /render` *(deprecated)* | sync | Legacy shim disabled by default (`404`); requires `--allow-legacy-render` to enable |

## Exact CLI & HTTP recipes

### 1. Start `tela serve`

Default bind is `127.0.0.1:8765` (override with `--listen host:port` or `--port N`). Startup flags become per-request defaults (`--preload-codecs on` is enabled by default on `tela serve`; `--crf`, `--pix-fmt`, `--video-codec`, and `--video-preset` set server-wide MP4 defaults). Server-only flags: `--start-free`, `--idle-unload-seconds <0..31536000>`, `--allow-local-paths`, `--allow-legacy-render`, `--cors-origin`, `--work-dir`, `--job-ttl-s`, `--max-work-mb`, `--max-body-mb` (default `256`), `--max-queue` (default `64`), `--log-format text|json`, `--api-key`, `--api-key-file`. **Mixed-model tip:** Omit `--sampler`/`--knots` at startup if you plan to switch `"model"` across different schedules per request so auto-detected checkpoint schedules apply cleanly.

```bash
tela serve \
  --checkpoint <model-int4.safetensors> --spark on \
  --lora <distilled-lora.safetensors>:1.0:branch \
  --listen 127.0.0.1:8765 --allow-local-paths

curl -fsS http://127.0.0.1:8765/health
curl -fsS http://127.0.0.1:8765/v1/models
```

#### API Key Authentication (`--api-key` / `--api-key-file` / `TELA_API_KEY`)

Unauthenticated by default on loopback; binding a non-loopback `--listen` host without a key logs a warning. Pass `--api-key <key>`, `--api-key-file <path>` (preferred so secrets stay out of `ps`/history), or set `TELA_API_KEY` to protect every `/v1/*` route plus `/free` and `/render` (`/health`, `/livez`, `/readyz`, and `/metrics` stay open):

```bash
# Start with a key (mutually exclusive: --api-key vs --api-key-file; empty/CRLF fails closed)
TELA_API_KEY=s3cret tela serve --listen 0.0.0.0:8765
# or: tela serve --listen 0.0.0.0:8765 --api-key-file /etc/tela/api.key

# Send either Authorization: Bearer <key> (case-insensitive scheme) or x-api-key: <key>
curl -fsS http://127.0.0.1:8765/v1/models -H "Authorization: Bearer $TELA_API_KEY"
curl -fsS http://127.0.0.1:8765/v1/models -H "x-api-key: $TELA_API_KEY"
```

Missing or invalid keys return HTTP `401` with `WWW-Authenticate: Bearer` and `{"error":{"type":"authentication_error","code":"invalid_api_key",...}}`.

### 2. Sync image generation (`/v1/images/generations`)

Accepts `"size"` (`"WxH"` or `"<float>mp"`), `"response_format"` (`"b64_json"` default, or `"url"` → `GET /v1/images/{id}/content`), `"output_format"` (`"png"` | `"jpeg"` | `"webp"`), `"seed"`, `"model"`, `"refs"` / `"image"` / `"images"`, and `"options"` (array of `"key=value"` strings).

```bash
curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Overcast 35mm editorial street portrait, deep focus",
    "size": "1216x1664",
    "seed": 42,
    "response_format": "url"
  }'
```

**Stream step previews.** Pass `"stream": true` and `"partial_images": N` on either image route to get Server-Sent Events: up to `N` `image_generation.partial_image` events, then one `image_generation.completed` event with the final image. A render that fails after the stream has opened ends with an `error` event instead. Upscalers send no previews. Edits use the `image_edit.` prefix. Streaming needs `n` = 1 and `response_format` = `b64_json`. Closing the stream stops the render at the next step.

```bash
curl -fsSN -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A red kettle on a white table", "seed": 5, "stream": true, "partial_images": 4}'
```

### 3. Sync image edit & inpainting (`/v1/images/edits`)

Accepts `multipart/form-data` (`image`, `image[]`, `ref`, `ref[]`, `mask`) or JSON (`image`/`ref`/`images`/`refs` as file paths, base64, or `data:` URIs).
- **Without `mask`:** reference-conditioned edit.
- **With plain `mask`:** auto-promotes `image` to `canvas=` and sets `mask=` for localized inpainting.
- **With mask modifiers (`:invert`, `:grow=N`, `:feather=N`), `denoise`, or `refmod`:** In JSON requests, pass `"mask"` (or `"inpaint_mask"`) together with `"mask_invert": true`, `"mask_grow": N`, and `"mask_feather": N` (0–256), or pass `"canvas=..."`, `"mask=...:feather=12"`, `"denoise=0.8"`, or `"refmod=..."` inside `"options"` (works on `/v1/images/edits`, `/v1/images/generations`, and `/v1/videos`). Also supports `GET /v1/refmods` and structured ref objects `{"data": "...", "size": "736x1312", "window": "0..1", "prompt_only": true}` in `"refs"` / `"images"` / `"videos"` / `"audios"`.

```bash
curl -fsS -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@/abs/face.png" \
  -F "prompt=Candid daylight cafe portrait matching the reference subject" \
  -F "size=1216x1664" \
  -F "seed=42"
```

### 4. Async video lifecycle (`/v1/videos`)

JSON fields:
- Media arrays (`"refs"`, `"images"`, `"videos"`, `"audios"`): arrays of local paths (requires `--allow-local-paths`; supporting `:size`, `:w<spec>`, `:prompt`), raw base64, or `data:` URIs. Multi-video (`>= 2`) auto-defaults `"audio"` to `"generate"`.
- Rendering controls: `"frames"` (int), `"seconds"` (float), `"size"` (`"WxH"` or `"0.92mp"`), `"seed"` (int, `-1`/`0` random), `"audio"` (`"forced"|"forced:<start>-<end>"|"generate"|"none"` with `s`/`ms` units), `"sampler"`, `"steps"`, `"cfg"`, `"shots"` (array of shot objects), `"preview"` (`true|false|"auto"|"on"|"off"|"linear"|"vae"` with optional `:fps=<N>`), `"crf"` (`0..51`), `"pix_fmt"` (`"yuv420p"|"yuv444p"`), `"video_codec"`, `"video_preset"`, `"window_frames"`, `"window_overlap"`, `"window_blend"`, `"window_rope"`, `"first_frame"`, `"last_frame"`, `"remake"`, `"pins"`, `"keyframe_until"`, `"options"` (`["key=value", ...]`). (`"quant"` is denied over HTTP — configure `--quant` on `tela serve` startup.)
- Multipart accepts repeatable `-F "image=@..."`, `-F "video=@..."`, `-F "audio=@..."`, `-F "ref=@..."`, `-F "options=key=value"`.

*(Note: The JSON local-path examples below require `--allow-local-paths` on `tela serve`; otherwise pass `data:` URIs or `multipart/form-data` uploads.)*

```bash
BODY=$(jq -n --rawfile p /abs/prompt.txt '{
  prompt: $p,
  refs: ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  frames: 73,
  seed: 1489
}')
VID=$(curl -fsS -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" -d "$BODY" | jq -r .id)

curl -fsS "http://127.0.0.1:8765/v1/videos/$VID"
curl -fsS "http://127.0.0.1:8765/v1/videos/$VID/content" -o /abs/out.mp4
curl -fsS -X DELETE "http://127.0.0.1:8765/v1/videos/$VID"
```

### 5. Reclaim VRAM (`/free`) & ComfyUI thin nodes (`comfyui/`)

```bash
# Unload VRAM without stopping tela serve (~0.5 s restore on next call)
curl -fsS -X POST http://127.0.0.1:8765/free

# ComfyUI thin nodes (stdlib urllib only, zero pip dependencies)
ln -s /path/to/tela/comfyui /path/to/ComfyUI/custom_nodes/tela-comfyui
```

Provides `TelaImageRender` (`/v1/images/*`) and `TelaVideoRender` (`/v1/videos/*`), pointing at your running `tela serve` URL.

## Concrete examples

- **Switch `"model"` and clear startup LoRA for a single `/v1/images/generations` call:**
  ```bash
  curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
    -H "Content-Type: application/json" \
    -d '{
      "model": "<still-model-int4.safetensors>",
      "prompt": "Overcast architectural photo of a quiet canal at dawn, 35mm film",
      "size": "3552x4736",
      "seed": 10,
      "options": ["lora=none"],
      "response_format": "url"
    }'
  ```
- **Localized canvas inpainting with `:feather=12` and `denoise=0.8` over HTTP (requires `--allow-local-paths` for local paths; omitting `"size"` inherits canvas dimensions):**
  ```bash
  curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
    -H "Content-Type: application/json" \
    -d '{
      "prompt": "Tailored dark wool coat matching soft daylight",
      "seed": 42,
      "options": [
        "canvas=/abs/portrait.png",
        "mask=/abs/coat_mask.png:grow=8:feather=12",
        "denoise=0.8"
      ],
      "response_format": "url"
    }'
  ```

## Gotchas & hard limits

- **Literal `"prompt"` strings only — never `@/path/to/file`.** HTTP endpoints do not expand `@file`; read file contents client-side (e.g. `jq -n --rawfile p ...`).
- **`Content-Length` is required on every `POST` except `/free`.** Chunked transfer encoding is rejected (default max body `256 MiB`, configurable via `--max-body-mb`). Never pipe `jq ... | curl --data-binary @-`; capture `BODY=$(jq ...)` and pass `-d "$BODY"` (or `--data-binary @/tmp/req.json`).
- **Per-request state resets to startup defaults.** Each call starts fresh from startup flags plus that call's overrides. Startup `--sampler`/`--knots` carry over across same-family `"model"` switches unless overridden (or omitted at startup).
- **Switching LoRAs per request:** Startup `--lora` persists on same-family calls unless `"lora=none"` appears before `"lora=new_lora.safetensors:1.0:branch"` in `"options"`.
- **Top-level `mask` semantics:** On `/v1/images/edits`, `image` + `mask` auto-promotes `image` to `canvas=` and sets inpaint `mask=`. On `/v1/videos`, top-level `mask` (and `inpaint_mask`) routes through `OptionRole::edit_mask` to inpaint `mask=` on every endpoint, not `ref_mask=`; passing both `mask` and `inpaint_mask` is rejected.
- **Blocked per-request `"options"` keys (`HttpMode::deny`):** Host paths and server/hardware controls are rejected per request and must be set at `tela serve` startup: `quant`, `reset`, `preset`, `models`, `text-encoder`, `tokenizer`, `act-scales`, `hessians`, `capture-hessians`, `format`, `hadamard`, `device`, `encode-cache`, `preload-codecs`, `strict-fastpath`, `one-shot`, `decode`, `vram-budget`, `ram-budget`, `spill-dir`, `gpu-limit`, `preview` (use top-level `"preview"` on `/v1/videos` instead), `residency`, `cuda-graph`, `vae`, `video-vae`, `video-vae-decode`, `image-vae`, `audio-vae`, `dwd-adapter`, `plato-key`, `prompt-refs`, `stop-after-step`, `stop-preview`, `save-request`, `av-lambda`, `keep-int8-blocks`, `refiner-residency`, `qkv-chunk`.
- **Artifact retention:** Keeps up to `64` video jobs (`DELETE /v1/videos/{id}` frees temp `.mp4` files) and `32` URL-format image artifacts (oldest auto-evict FIFO; all temp files delete on exit).
