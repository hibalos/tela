#pragma once

#include "engine/media.h"

#include <array>
#include <cstdint>
#include <vector>

namespace tela::models::h3 {

class GrainSink final : public engine::FrameSink {
 public:
  GrainSink(engine::FrameSink& sink, float strength) : sink_(sink), strength_(strength) {}
  static std::size_t workspace_bytes(int width, int height);
  void open(int width, int height, int frames, double fps, const engine::VideoAudioSource& audio = {},
            int num = 0, int den = 0) override;
  void write_frame(const std::uint8_t* rgb) override;
  void finish() override;

 private:
  struct Frame {
    std::vector<std::uint8_t> rgb;
    std::vector<float> high, guide;
  };
  void blur(const float* src, float* dst, int radius);
  void emit(int index);
  engine::FrameSink& sink_;
  float strength_;
  int workers_ = 1;
  int width_ = 0, height_ = 0, seen_ = 0, sent_ = 0;
  std::array<Frame, 5> frames_;
  std::vector<float> tmp_, low_;
  std::vector<std::uint8_t> out_;
};

}
