#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# setup-all.sh -- one-shot per-pod setup for rootless podman.
# Runs, in order: tooling -> podman storage -> (with --subuid) subuid range,
# stopping at the first step that fails, then CPU/NUMA and the preflight
# check, whose status it exits with. Ephemeral pod: re-run after every restart.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=SCRIPTDIR/common.sh
source "$D/common.sh"

usage() {
  cat <<EOF
Usage: $0 [--subuid [--yes]]

Sets up rootless podman on this pod without asking anything; exits 0 once
preflight.sh passes.

  --subuid   also give $U a subuid/subgid range (03-subuid.sh). That step is
             optional and asks first: on the first range it resets podman's
             image store.
  --yes      with --subuid, do not ask
Env overrides: SUBUID_START, SUBUID_SIZE, K8S_NAMESPACE; FORCE=1 runs off a
Kubernetes pod and answers yes.
EOF
  exit 0
}

yes=(); subuid=()
for a in "$@"; do
  case "$a" in
    --yes) yes=(--yes) ;;
    --subuid) subuid=(--subuid) ;;
    -h|--help) usage ;;
    *) die "unknown option: $a (try --help)" ;;
  esac
done
need_user
on_kubernetes || [ "${FORCE:-0}" = 1 ] ||
  die "$POD is not a Kubernetes pod; this sets up the zendnn dev pods (FORCE=1 to run anyway)"

if bash "$D/01-tooling.sh" &&
   bash "$D/02-podman-storage.sh" &&
   { [ "${#subuid[@]}" -eq 0 ] || bash "$D/03-subuid.sh" "${yes[@]}"; }; then
  bash "$D/04-cpu-numa.sh"
else
  warn "setup stopped at the step above; the check below shows what is left"
fi

hdr "check"
bash "$D/preflight.sh" "${subuid[@]}"
