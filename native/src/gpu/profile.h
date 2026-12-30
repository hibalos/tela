#pragma once

#include "gpu/memory_plan.h"
#include "gpu/profile_types.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"

#include <string>

namespace tela::gpu {

Facts read(int device);
std::string device_name(int device);
bool has_fp4_device(int device) noexcept;

}  // namespace tela::gpu
