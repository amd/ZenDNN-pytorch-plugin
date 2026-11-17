/******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include "Utils.hpp"
#include <cstdlib>
#include <string>
#include <unordered_map>

namespace zentorch {
class EnvReader {
public:
  static EnvReader &getInstance() {
    static EnvReader instance;
    return instance;
  }

  static void initializeEnvVariables() {
    // std::call_once guarantees that the lambda is executed exactly once
    // across all threads, no matter how many times this is called.
    std::call_once(getInstance().initFlag,
                   [] { getInstance().initializeVariables(); });
  }

  static int getEnvVariableAsInt(const std::string_view &varName) {
    // We still need to ensure initialization has run before any "get" call.
    // This call is now extremely cheap after the first time.
    initializeEnvVariables();
    return getInstance().getStoredVariableAsInt(varName);
  }

private:
  static inline std::unordered_map<std::string_view, int> envVariables;
  mutable std::once_flag initFlag; // Replaces the bool flag

  EnvReader() {}

  void initializeVariables() {
    // TODO:
    // Add test cases to check this flow explicitly.
    storeEnvVariable("USE_ZENDNN_MATMUL_DIRECT",
                     1); // LOA is default for Matmul
    storeEnvVariable("USE_ZENDNN_EMBBAG_DIRECT",
                     1); // LOA is default for EmbeddingBag
    storeEnvVariable("ZENTORCH_USE_ZENDNN_SDPA",
                     1); // use zendnnl kernel for SDPA by default
    storeEnvVariable("ZENTORCH_USE_SCRATCHPAD",
                     1); // FusedMoE per-expert grouped-input scratchpad is
                         // ON by default; set to 0 to fall back to the
                         // at::empty-per-expert allocation path.
    storeEnvVariable("ZENTORCH_ENABLE_CHECKS",
                     0); // Validation checks disabled by default
    storeEnvVariable("ZENTORCH_TWO_PASS",
                     0); // Split W13+act and W2+reduce into two
                         // group_matmul_direct calls. Off by default;
                         // unique-token pre-quant uses the fused call.
    storeEnvVariable("ZENTORCH_MOE_PREQUANT",
                     1); // Unique-token s8 quant on the fused DA8W8
                         // MoE path. On by default. DA8W4 stays on
                         // bf16 grouping (fused_moe op1_internal only
                         // allows unique-token when wei=s8). Set to 0
                         // to group bf16 on DA8W8 too. TWO_PASS=1
                         // still forces unique-token off.
    storeEnvVariable(
        "ZENTORCH_SDPA_QK_QUANT",
        0); // SDPA QK quantization is disabled by default; set to 1 to enable.
    storeEnvVariable(
        "ZENTORCH_SDPA_PV_QUANT",
        0); // SDPA QK quantization is disabled by default; set to 1 to enable.
    storeEnvVariable("ZENTORCH_MOE_ROUTED",
                     1); // DA8W8 MoE uses ZenDNN's routed superset API by
                         // default. Set to 0 to retain the current
                         // per-expert regular group_matmul path.
  }

  // Function to convert and store environment variable value as integer
  void storeEnvVariable(const std::string_view &varName_view,
                        const int &default_value) {
    std::string varName = std::string(varName_view);
    const char *env_value = std::getenv(varName.c_str());
    if (env_value) {
      try {
        int env_value_int = std::stoi(env_value);
        if (env_value_int != 0 && env_value_int != 1) {
          LOG(WARNING) << "Environment value of: "
                       << "'" << varName_view << "'"
                       << " is not one of allowed values (0 or 1). Execution "
                       << "will use the default value of " << default_value
                       << "\n";
          envVariables[varName_view] = default_value;
        } else {
          envVariables[varName_view] = env_value_int;
        }
      } catch (const std::invalid_argument &e) {
        LOG(WARNING)
            << "Value of environment variable '" << varName_view << "'"
            << " could not be converted into a compatible format and"
            << " is invalid. \nExecution will use the default value of "
            << default_value << "\n";
        envVariables[varName_view] = default_value;
      } catch (const std::out_of_range &e) {
        LOG(WARNING)
            << "Value of environment variable '" << varName_view << "'"
            << " is out of range and cannot be converted to a compatible"
            << " format. \nExecution will use the default value of "
            << default_value << "\n";
        envVariables[varName_view] = default_value;
      }
    } else {
      envVariables[varName_view] = default_value;
    }
  }

  // Function to retrieve stored environment variable as integer
  int getStoredVariableAsInt(const std::string_view &varName) {
    auto it = envVariables.find(varName);
    ZENTORCH_CHECK(it != envVariables.end(), "Variable ", varName, " not found")
    return it->second;
  }

  // Prevent copying and assignment
  EnvReader(const EnvReader &) = delete;
  EnvReader &operator=(const EnvReader &) = delete;
};

// ZENTORCH_ENABLE_CHECKS=1 (default 0) turns on the input validation that
// callers on the compiled path already guarantee.
inline bool zentorch_checks_enabled() {
  return static_cast<bool>(
      EnvReader::getEnvVariableAsInt("ZENTORCH_ENABLE_CHECKS"));
}

} // namespace zentorch
