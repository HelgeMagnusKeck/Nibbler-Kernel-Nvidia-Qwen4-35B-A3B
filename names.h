// names.h - the names of Nibbler's SDK as this kernel's code uses them.
#pragma once

namespace nibbler {
namespace gpu {}
namespace json {}
namespace sys {}
}  // namespace nibbler

namespace fp4 {
namespace json = nibbler::json;
namespace sys = nibbler::sys;
namespace gpu {   // a namespace of its own: gpu/ adds what only this kernel has
using namespace nibbler::gpu;
}  // namespace gpu
}  // namespace fp4

#ifndef __CUDACC__   // CUDA code is C++20 and has no std::expected
#include "sdk/api/result.h"

namespace fp4 {
using nibbler::Error;
using nibbler::fail;
using nibbler::fail_with;
using nibbler::Result;
}  // namespace fp4

#define FP4_TRY(expr) NIBBLER_TRY(expr)
#define FP4_CUDA(expr) NIBBLER_TRY(::nibbler::gpu::check((expr), #expr))
#endif
