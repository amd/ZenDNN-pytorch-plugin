/******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include <atomic>
#include <omp.h>
#include <pthread.h>
#include <stdlib.h>
#include <torch/csrc/stable/library.h>
#include <unistd.h>

#include "Threading.hpp"
#include "Utils.hpp"

namespace zentorch {

void thread_bind(const std::vector<int64_t> &cpu_core_list) {
  ZENTORCH_CHECK(!cpu_core_list.empty(), "thread_bind: core_ids is empty");
  for (const int64_t core_id : cpu_core_list) {
    ZENTORCH_CHECK(core_id >= 0 && core_id < CPU_SETSIZE,
                   "thread_bind: core id ", core_id, " is out of range [0, ",
                   CPU_SETSIZE, ")");
  }

  omp_set_num_threads(cpu_core_list.size());

  std::atomic<bool> bind_failed{false};
#pragma omp parallel num_threads(cpu_core_list.size())
  {
    int thread_index = omp_get_thread_num();
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_core_list[thread_index], &cpuset);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) !=
        0) {
      bind_failed = true;
    }
  }
  ZENTORCH_CHECK(!bind_failed, "Fail to bind cores.");
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_thread_bind(int[] core_ids) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CompositeExplicitAutograd, m) {
  m.impl("zentorch_thread_bind", TORCH_BOX(&zentorch::thread_bind));
}

} // namespace zentorch
