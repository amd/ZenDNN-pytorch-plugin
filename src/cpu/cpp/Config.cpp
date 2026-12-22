/******************************************************************************
 * Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "Config.hpp"
#include <sstream>
#include <torch/csrc/stable/library.h>
#include <zendnnl_version.hpp>

namespace zentorch {

#define TO_STRING2(x) #x
#define TO_STRING(x) TO_STRING2(x)

std::string get_zendnnl_version() {
  std::ostringstream ss;
  ss << TO_STRING(ZENDNNL_VERSION);
  return ss.str();
}

std::string show_config() {
  std::ostringstream ss;
  ss << "zentorch Version: " << TO_STRING(ZENTORCH_VERSION) << "\n";
  ss << "zentorch built with:\n";
  ss << "  - Commit-id: " << TO_STRING(ZENTORCH_VERSION_HASH) << "\n";
  ss << "  - PyTorch: " << TO_STRING(PT_VERSION) << "\n";
  ss << "  - Compiler: " << COMPILER_INFO << "\n";
#if defined(__cplusplus)
  ss << "  - C++ Version: " << __cplusplus << "\n";
#endif
  ss << "  - CXX Flags " << CMAKE_CXX_FLAGS << "\n";
  ss << "Third_party libraries:\n";
  ss << "  - "
     << "AMD ZENDNNL v" << get_zendnnl_version() << " ( Git Hash "
     << ZENDNNL_LIB_VERSION_HASH << " )"
     << "\n";

  return ss.str();
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_show_config() -> str");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CompositeExplicitAutograd, m) {
  m.impl("zentorch_show_config", TORCH_BOX(&zentorch::show_config));
}

} // namespace zentorch
