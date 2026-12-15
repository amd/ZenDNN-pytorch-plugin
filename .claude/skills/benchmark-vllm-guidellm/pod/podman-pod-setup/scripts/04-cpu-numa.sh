#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# Step 4: print the pod's real CPU / NUMA layout, so containers are pinned to
# cores the pod owns (fixes OMP "Ignoring invalid OS proc ID / not using
# affinity"). READ-ONLY.
set -uo pipefail
# shellcheck source=SCRIPTDIR/common.sh
source "$(dirname "$0")/common.sh"

hdr "CPU / NUMA layout"
say "nproc              : $(nproc)"
say "allowed cpuset     : $(pod_cpuset cpus)"
say "allowed mems (NUMA): $(pod_cpuset mems)"
if command -v numactl >/dev/null 2>&1; then
  numactl -H 2>/dev/null | grep -E 'node [0-9]+ cpus' | sed 's/^/     /'
else
  lscpu 2>/dev/null | grep -iE 'NUMA|^CPU\(s\)|per socket|per core' | sed 's/^/     /'
fi
cat <<'TIP'

-> Pin containers to core IDs INSIDE 'allowed cpuset', ideally all on ONE
   NUMA node. Cores outside it make OpenMP print "Ignoring invalid OS proc ID"
   and run unbound. benchmark-vllm-guidellm derives its layout from these
   cores by itself on a pod (../README.md, next to this folder).
TIP
