#pragma once

#include "kernels/attn/spark/reblock.h"

#include <cstddef>
#include <cstdint>

namespace tela::attn {

void reblock_probed(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch,
                    std::int32_t* query_permutation, std::int32_t* key_permutation, float* margin,
                    const std::int32_t* teacher, cudaStream_t stream, int max_node_rows_override = 0);

int reblock_max_node_rows_for_smem(std::size_t smem_optin_bytes, bool has_teacher = false) noexcept;
int reblock_max_node_rows(int device = -1, bool has_teacher = false);
std::size_t reblock_bytes_for_cap(int video_tokens, int heads, int max_node_rows_override);

}
