#include "common/test_support.h"
#include "models/h3/audio_vae.h"

#include <cmath>
#include <cstdio>

namespace {

using namespace tela;

}  // namespace

int main() {
  return check::run("audio_vae_resample", [] {
    constexpr int k_synth_count = 146000;
    constexpr int k_synth_rate = 48000;
    std::vector<float> synth_mono(k_synth_count);
    std::vector<float> synth_stereo(std::size_t(k_synth_count) * 2);
    for (int i = 0; i < k_synth_count; ++i) {
      const float s = std::sin(2.0f * 3.14159265f * 440.0f * float(i) / float(k_synth_rate));
      synth_mono[i] = s;
      synth_stereo[std::size_t(i) * 2 + 0] = s;
      synth_stereo[std::size_t(i) * 2 + 1] = -0.5f * s;
    }

    const audio_vae::Wave synth_doubled = audio_vae::resample(synth_mono.data(), k_synth_count, 1, k_synth_rate);
    check::require(synth_doubled.count == 97334, "synthetic 48k->32k sample count mismatch");
    check::require(synth_doubled.samples.size() == std::size_t(synth_doubled.count) * 2, "mono doubling buffer size");
    double mono_energy = 0.0;
    for (int i = 0; i < synth_doubled.count; ++i) {
      const float l = synth_doubled.samples[i];
      const float r = synth_doubled.samples[std::size_t(synth_doubled.count) + i];
      check::require(std::isfinite(l) && l == r, "synthetic mono: channels differ or non-finite");
      mono_energy += double(l) * l;
    }
    check::require(mono_energy > 100.0, "synthetic mono resample energy collapsed");

    const audio_vae::Wave synth_st = audio_vae::resample(synth_stereo.data(), k_synth_count, 2, k_synth_rate);
    check::require(synth_st.count == synth_doubled.count, "stereo resample count mismatch");
    double lr_diff = 0.0;
    for (int i = 0; i < synth_st.count; ++i) {
      const float l = synth_st.samples[i];
      const float r = synth_st.samples[std::size_t(synth_st.count) + i];
      check::require(std::isfinite(l) && std::isfinite(r), "synthetic stereo non-finite");
      lr_diff += std::abs(double(l) + 2.0 * double(r));
    }
    check::require(lr_diff / double(synth_st.count) < 1e-4, "synthetic stereo L/R scaling mismatch");

    const audio_vae::Crop synth_crop = audio_vae::reference_crop(synth_doubled.count);
    check::require(synth_crop.first_sample == 267 && synth_crop.steps == 121,
                   "reference_crop(97334) is not 267 / 121");
    const audio_vae::Crop short_crop = audio_vae::reference_crop(1600);
    check::require(short_crop.first_sample == 0 && short_crop.steps == 2,
                   "reference_crop(1600) is not 0 / 2");
  });
}
