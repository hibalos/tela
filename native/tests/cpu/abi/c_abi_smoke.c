#include "tela/engine.h"
#include "tela/w4a4_c.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
