/******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include <cstdint>
#include <vector>

namespace zentorch {

/**
 * @brief Accepts a list of cores and binds the current process
 * to the gives cores
 *
 * @param cpu_core_list Lists of cores for the process to be binded
 */
void thread_bind(const std::vector<int64_t> &cpu_core_list);

} // namespace zentorch
