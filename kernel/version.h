// version.h - this kernel's version: in the server's status, and in the names of saved conversations.
#pragma once

#include <string_view>

namespace qwen4 {

inline constexpr std::string_view kVersion = "1.0.0";
#ifdef QWEN4_COMMIT
inline constexpr std::string_view kCommit = QWEN4_COMMIT;   // CMakeLists.txt asks git
#else
inline constexpr std::string_view kCommit = "";
#endif

}  // namespace qwen4
