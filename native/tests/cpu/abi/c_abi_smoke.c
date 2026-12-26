#include "tela/engine.h"
#include "tela/w4a4_c.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if INTPTR_MAX == INT64_MAX
/* Lock C ABI v5 64-bit struct sizes and member offsets across Linux LP64 and Windows LLP64. */
_Static_assert(sizeof(tela_picture) == 32, "tela_picture ABI v5 size changed");
_Static_assert(offsetof(tela_picture, rgb) == 0, "tela_picture.rgb offset changed");
_Static_assert(offsetof(tela_picture, width) == 8, "tela_picture.width offset changed");
_Static_assert(offsetof(tela_picture, height) == 12, "tela_picture.height offset changed");
_Static_assert(offsetof(tela_picture, megapixels) == 16, "tela_picture.megapixels offset changed");
_Static_assert(offsetof(tela_picture, window_mask) == 24, "tela_picture.window_mask offset changed");

_Static_assert(sizeof(tela_video) == 64, "tela_video ABI v5 size changed");
_Static_assert(offsetof(tela_video, rgb) == 0, "tela_video.rgb offset changed");
_Static_assert(offsetof(tela_video, frames) == 8, "tela_video.frames offset changed");
_Static_assert(offsetof(tela_video, width) == 12, "tela_video.width offset changed");
_Static_assert(offsetof(tela_video, height) == 16, "tela_video.height offset changed");
_Static_assert(offsetof(tela_video, fps) == 20, "tela_video.fps offset changed");
_Static_assert(offsetof(tela_video, megapixels) == 24, "tela_video.megapixels offset changed");
_Static_assert(offsetof(tela_video, audio) == 32, "tela_video.audio offset changed");
_Static_assert(offsetof(tela_video, audio_samples) == 40, "tela_video.audio_samples offset changed");
_Static_assert(offsetof(tela_video, audio_rate) == 44, "tela_video.audio_rate offset changed");
_Static_assert(offsetof(tela_video, audio_channels) == 48, "tela_video.audio_channels offset changed");
_Static_assert(offsetof(tela_video, window_mask) == 56, "tela_video.window_mask offset changed");

_Static_assert(sizeof(tela_audio_ref) == 24, "tela_audio_ref ABI v5 size changed");
_Static_assert(offsetof(tela_audio_ref, pcm) == 0, "tela_audio_ref.pcm offset changed");
_Static_assert(offsetof(tela_audio_ref, samples) == 8, "tela_audio_ref.samples offset changed");
_Static_assert(offsetof(tela_audio_ref, rate) == 12, "tela_audio_ref.rate offset changed");
_Static_assert(offsetof(tela_audio_ref, channels) == 16, "tela_audio_ref.channels offset changed");

_Static_assert(sizeof(tela_inputs) == 160, "tela_inputs ABI v5 size changed");
_Static_assert(offsetof(tela_inputs, guide) == 0, "tela_inputs.guide offset changed");
_Static_assert(offsetof(tela_inputs, guide_frames) == 8, "tela_inputs.guide_frames offset changed");
_Static_assert(offsetof(tela_inputs, guide_width) == 12, "tela_inputs.guide_width offset changed");
_Static_assert(offsetof(tela_inputs, guide_height) == 16, "tela_inputs.guide_height offset changed");
_Static_assert(offsetof(tela_inputs, guide_fps) == 20, "tela_inputs.guide_fps offset changed");
_Static_assert(offsetof(tela_inputs, sheet) == 24, "tela_inputs.sheet offset changed");
_Static_assert(offsetof(tela_inputs, sheet_width) == 32, "tela_inputs.sheet_width offset changed");
_Static_assert(offsetof(tela_inputs, sheet_height) == 36, "tela_inputs.sheet_height offset changed");
_Static_assert(offsetof(tela_inputs, prompt) == 40, "tela_inputs.prompt offset changed");
_Static_assert(offsetof(tela_inputs, audio) == 48, "tela_inputs.audio offset changed");
_Static_assert(offsetof(tela_inputs, audio_samples) == 56, "tela_inputs.audio_samples offset changed");
_Static_assert(offsetof(tela_inputs, audio_rate) == 60, "tela_inputs.audio_rate offset changed");
_Static_assert(offsetof(tela_inputs, audio_channels) == 64, "tela_inputs.audio_channels offset changed");
_Static_assert(offsetof(tela_inputs, width) == 68, "tela_inputs.width offset changed");
_Static_assert(offsetof(tela_inputs, height) == 72, "tela_inputs.height offset changed");
_Static_assert(offsetof(tela_inputs, frames) == 76, "tela_inputs.frames offset changed");
_Static_assert(offsetof(tela_inputs, seed) == 80, "tela_inputs.seed offset changed");
_Static_assert(offsetof(tela_inputs, request) == 88, "tela_inputs.request offset changed");
_Static_assert(offsetof(tela_inputs, sheets) == 96, "tela_inputs.sheets offset changed");
_Static_assert(offsetof(tela_inputs, sheet_count) == 104, "tela_inputs.sheet_count offset changed");
_Static_assert(offsetof(tela_inputs, prompt_neg) == 112, "tela_inputs.prompt_neg offset changed");
_Static_assert(offsetof(tela_inputs, cfg_scale) == 120, "tela_inputs.cfg_scale offset changed");
_Static_assert(offsetof(tela_inputs, guides) == 128, "tela_inputs.guides offset changed");
_Static_assert(offsetof(tela_inputs, guide_count) == 136, "tela_inputs.guide_count offset changed");
_Static_assert(offsetof(tela_inputs, audio_refs) == 144, "tela_inputs.audio_refs offset changed");
_Static_assert(offsetof(tela_inputs, audio_ref_count) == 152, "tela_inputs.audio_ref_count offset changed");

_Static_assert(sizeof(tela_outputs) == 128, "tela_outputs ABI v5 size changed");
_Static_assert(offsetof(tela_outputs, frames) == 0, "tela_outputs.frames offset changed");
_Static_assert(offsetof(tela_outputs, frame_count) == 8, "tela_outputs.frame_count offset changed");
_Static_assert(offsetof(tela_outputs, width) == 12, "tela_outputs.width offset changed");
_Static_assert(offsetof(tela_outputs, height) == 16, "tela_outputs.height offset changed");
_Static_assert(offsetof(tela_outputs, audio) == 24, "tela_outputs.audio offset changed");
_Static_assert(offsetof(tela_outputs, audio_samples) == 32, "tela_outputs.audio_samples offset changed");
_Static_assert(offsetof(tela_outputs, audio_rate) == 36, "tela_outputs.audio_rate offset changed");
_Static_assert(offsetof(tela_outputs, latent) == 40, "tela_outputs.latent offset changed");
_Static_assert(offsetof(tela_outputs, latent_floats) == 48, "tela_outputs.latent_floats offset changed");
_Static_assert(offsetof(tela_outputs, is_cache_hit) == 56, "tela_outputs.is_cache_hit offset changed");
_Static_assert(offsetof(tela_outputs, encode_ms) == 64, "tela_outputs.encode_ms offset changed");
_Static_assert(offsetof(tela_outputs, pack_ms) == 72, "tela_outputs.pack_ms offset changed");
_Static_assert(offsetof(tela_outputs, sample_ms) == 80, "tela_outputs.sample_ms offset changed");
_Static_assert(offsetof(tela_outputs, decode_ms) == 88, "tela_outputs.decode_ms offset changed");
_Static_assert(offsetof(tela_outputs, restore_ms) == 96, "tela_outputs.restore_ms offset changed");
_Static_assert(offsetof(tela_outputs, step_ms) == 104, "tela_outputs.step_ms offset changed");
_Static_assert(offsetof(tela_outputs, steps) == 112, "tela_outputs.steps offset changed");
_Static_assert(offsetof(tela_outputs, peak_bytes) == 120, "tela_outputs.peak_bytes offset changed");

_Static_assert(sizeof(tela_output_spec) == 32, "tela_output_spec ABI v5 size changed");
_Static_assert(offsetof(tela_output_spec, fps) == 0, "tela_output_spec.fps offset changed");
_Static_assert(offsetof(tela_output_spec, latent_c) == 4, "tela_output_spec.latent_c offset changed");
_Static_assert(offsetof(tela_output_spec, latent_t) == 8, "tela_output_spec.latent_t offset changed");
_Static_assert(offsetof(tela_output_spec, latent_h) == 12, "tela_output_spec.latent_h offset changed");
_Static_assert(offsetof(tela_output_spec, latent_w) == 16, "tela_output_spec.latent_w offset changed");
_Static_assert(offsetof(tela_output_spec, family) == 24, "tela_output_spec.family offset changed");

_Static_assert(sizeof(tela_progress_event) == 200, "tela_progress_event ABI v5 size changed");
_Static_assert(offsetof(tela_progress_event, stage) == 0, "tela_progress_event.stage offset changed");
_Static_assert(offsetof(tela_progress_event, step) == 4, "tela_progress_event.step offset changed");
_Static_assert(offsetof(tela_progress_event, steps) == 8, "tela_progress_event.steps offset changed");
_Static_assert(offsetof(tela_progress_event, block) == 12, "tela_progress_event.block offset changed");
_Static_assert(offsetof(tela_progress_event, blocks) == 16, "tela_progress_event.blocks offset changed");
_Static_assert(offsetof(tela_progress_event, frames) == 20, "tela_progress_event.frames offset changed");
_Static_assert(offsetof(tela_progress_event, width) == 24, "tela_progress_event.width offset changed");
_Static_assert(offsetof(tela_progress_event, height) == 28, "tela_progress_event.height offset changed");
_Static_assert(offsetof(tela_progress_event, video_t) == 32, "tela_progress_event.video_t offset changed");
_Static_assert(offsetof(tela_progress_event, video_h) == 36, "tela_progress_event.video_h offset changed");
_Static_assert(offsetof(tela_progress_event, video_w) == 40, "tela_progress_event.video_w offset changed");
_Static_assert(offsetof(tela_progress_event, packed_rows) == 44, "tela_progress_event.packed_rows offset changed");
_Static_assert(offsetof(tela_progress_event, resident_blocks) == 48, "tela_progress_event.resident_blocks offset changed");
_Static_assert(offsetof(tela_progress_event, total_blocks) == 52, "tela_progress_event.total_blocks offset changed");
_Static_assert(offsetof(tela_progress_event, is_spark) == 56, "tela_progress_event.is_spark offset changed");
_Static_assert(offsetof(tela_progress_event, spark_topk) == 60, "tela_progress_event.spark_topk offset changed");
_Static_assert(offsetof(tela_progress_event, cc) == 64, "tela_progress_event.cc offset changed");
_Static_assert(offsetof(tela_progress_event, gpu_name) == 72, "tela_progress_event.gpu_name offset changed");
_Static_assert(offsetof(tela_progress_event, quant) == 80, "tela_progress_event.quant offset changed");
_Static_assert(offsetof(tela_progress_event, vram_budget) == 88, "tela_progress_event.vram_budget offset changed");
_Static_assert(offsetof(tela_progress_event, stream_bytes) == 96, "tela_progress_event.stream_bytes offset changed");
_Static_assert(offsetof(tela_progress_event, stage_ms) == 104, "tela_progress_event.stage_ms offset changed");
_Static_assert(offsetof(tela_progress_event, encode_ms) == 112, "tela_progress_event.encode_ms offset changed");
_Static_assert(offsetof(tela_progress_event, dit_ms) == 120, "tela_progress_event.dit_ms offset changed");
_Static_assert(offsetof(tela_progress_event, decode_ms) == 128, "tela_progress_event.decode_ms offset changed");
_Static_assert(offsetof(tela_progress_event, denoised) == 136, "tela_progress_event.denoised offset changed");
_Static_assert(offsetof(tela_progress_event, is_device) == 144, "tela_progress_event.is_device offset changed");
_Static_assert(offsetof(tela_progress_event, cuda_stream) == 152, "tela_progress_event.cuda_stream offset changed");
_Static_assert(offsetof(tela_progress_event, label) == 160, "tela_progress_event.label offset changed");
_Static_assert(offsetof(tela_progress_event, decoded_rgb) == 168, "tela_progress_event.decoded_rgb offset changed");
_Static_assert(offsetof(tela_progress_event, decoded_w) == 176, "tela_progress_event.decoded_w offset changed");
_Static_assert(offsetof(tela_progress_event, decoded_h) == 180, "tela_progress_event.decoded_h offset changed");
_Static_assert(offsetof(tela_progress_event, latent_channels) == 184, "tela_progress_event.latent_channels offset changed");
_Static_assert(offsetof(tela_progress_event, step_tflops) == 192, "tela_progress_event.step_tflops offset changed");
#endif

static void check_cond(int cond, const char* msg) {
  if (!cond) {
    fprintf(stderr, "FAIL c_abi_smoke: %s\n", msg);
    exit(1);
  }
}

static void noop_progress(void* ctx, const tela_progress_event* ev) {
  (void)ctx;
  (void)ev;
}

int main(void) {
  const char* bad_opts[1] = {"__c_abi_smoke_invalid_key__=1"};
  tela_inputs in = {0};
  tela_outputs out = {0};
  tela_output_spec spec = {0};
  const float* audio_data = NULL;
  size_t audio_floats = 0;
  int audio_shape[4] = {0};
  int audio_ndim = 0;

  check_cond(tela_abi_version() == TELA_ABI_VERSION && TELA_ABI_VERSION == 5u, "tela_abi_version == 5");
  check_cond(tela_inputs_bytes() == sizeof(tela_inputs), "tela_inputs_bytes");
  check_cond(tela_outputs_bytes() == sizeof(tela_outputs), "tela_outputs_bytes");
  check_cond(tela_picture_bytes() == sizeof(tela_picture), "tela_picture_bytes");
  check_cond(tela_video_bytes() == sizeof(tela_video), "tela_video_bytes");
  check_cond(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "tela_audio_ref_bytes");
  check_cond(tela_output_spec_bytes() == sizeof(tela_output_spec), "tela_output_spec_bytes");
  check_cond(tela_progress_event_bytes() == sizeof(tela_progress_event), "tela_progress_event_bytes");

  check_cond(tela_open(bad_opts, 1) == NULL, "tela_open rejects unknown option");
  check_cond(strlen(tela_error(NULL)) > 0, "tela_error(NULL) populated after tela_open");
  check_cond(tela_open_ex(bad_opts, 1, noop_progress, NULL) == NULL, "tela_open_ex rejects unknown option");
  check_cond(strlen(tela_error(NULL)) > 0, "tela_error(NULL) populated after tela_open_ex");
  check_cond(tela_set(NULL, bad_opts, 1) != 0, "tela_set(NULL) returns error");
  check_cond(tela_render(NULL, &in, &out) != 0, "tela_render(NULL) returns error");
  tela_close(NULL);
  tela_set_progress(NULL, noop_progress, NULL);
  check_cond(tela_preview_mode(NULL) == TELA_PREVIEW_AUTO, "tela_preview_mode(NULL) == AUTO");
  check_cond(tela_free_vram(NULL) != 0, "tela_free_vram(NULL) returns error");
  check_cond(tela_quantize_checkpoint(bad_opts, 1, NULL, noop_progress, NULL) != 0,
             "tela_quantize_checkpoint rejects NULL out_path");
  check_cond(tela_get_output_spec(NULL, &spec) != 0, "tela_get_output_spec(NULL) returns error");
  tela_cancel(NULL);
  check_cond(tela_get_audio_latent(NULL, &audio_data, &audio_floats, audio_shape, &audio_ndim) != 0,
             "tela_get_audio_latent(NULL) returns error");
  {
    int p_idx = -1, p_cnt = -1;
    double b_lo = -1.0, b_hi = -1.0;
    check_cond(tela_get_progress_pass(NULL, &p_idx, &p_cnt, &b_lo, &b_hi) != 0,
               "tela_get_progress_pass(NULL) returns error");
    check_cond(strlen(tela_error(NULL)) > 0, "tela_error(NULL) populated after tela_get_progress_pass(NULL)");
  }

  check_cond(tela_w4a4_abi_version() == TELA_W4A4_ABI_VERSION && TELA_W4A4_ABI_VERSION == 1u,
             "tela_w4a4_abi_version == 1");
  check_cond(tela_w4a4_scratch_bytes(64, 256, 32, 256) > 0, "tela_w4a4_scratch_bytes > 0");
  check_cond(tela_w4a8_scratch_bytes(64, 256, 32, 256) > 0, "tela_w4a8_scratch_bytes > 0");
  check_cond(strlen(tela_w4a4_last_error()) == 0, "tela_w4a4_last_error empty after valid scratch query");
  check_cond(tela_w4a4_quantize_down(NULL, NULL, NULL, NULL, NULL, NULL, 16, 256, 32, 256, NULL) != 0,
             "tela_w4a4_quantize_down rejects NULL buffers");
  check_cond(strlen(tela_w4a4_last_error()) > 0, "tela_w4a4_last_error populated");
  check_cond(tela_w4a4_gemm(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 16, 64, 256, 32, 256, NULL) != 0,
             "tela_w4a4_gemm rejects NULL buffers");
  check_cond(tela_w4a4_linear(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 64, 256, 32, 256, NULL) == 0,
             "tela_w4a4_linear m=0 succeeds driverlessly");
  check_cond(tela_w4a8_linear(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 64, 256, 32, 256, NULL) == 0,
             "tela_w4a8_linear m=0 succeeds driverlessly");

  puts("PASS c_abi_smoke (30 symbols, 7 ABI v5 structs)");
  return 0;
}
