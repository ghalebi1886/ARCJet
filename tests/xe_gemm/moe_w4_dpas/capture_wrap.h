#pragma once
// Diagnostic only (never linked into arcjet-run / arcjet-server): records the real routed-MoE inputs
// (hidden rows, routed expert ids, routing weights) of every `moe_swiglu_prefill` call.
#include <cstdint>
#include <string>

#include "arcjet/types.h"

namespace arcjet::moe_probe {

/// Arms the capture for `layers` calls of up to `rows` rows each (buffer allocated on first use).
void capture_begin(uint32_t layers, uint32_t rows);
/// Forgets the calls seen so far (buffers stay allocated).
void capture_rewind() noexcept;
/// Calls recorded since the last rewind; UINT32_MAX if one did not fit.
uint32_t capture_calls() noexcept;
/// Appends the captured rows as `[u32 layer][u32 rows][ids rows*8][weights rows*8][x rows*2048]` records.
Result<void> capture_append(const std::string& path);

}  // namespace arcjet::moe_probe
