#!/bin/bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# ============================================================================
# Run benchmark-vllm-guidellm on the Kubernetes pod this script runs in
# ============================================================================
# 1. Checks the pod with podman-pod-setup (in this folder) and, when the check
#    fails, sets the pod up with it. A dry run only reports what is missing.
# 2. Applies the pod patches (setup-pod.sh), leaving applied ones alone.
# 3. Runs run_sweep.sh --pod <this pod> with the remaining arguments.

set -euo pipefail

POD_DIR="$(cd "$(dirname "$0")" && pwd)"
SKILL_DIR="$(cd "$POD_DIR/.." && pwd)"
PODMAN_SETUP="$POD_DIR/podman-pod-setup/scripts"

usage() {
    cat <<EOF
Usage: $0 <run_sweep.sh options>

Runs the skill's sweep on this Kubernetes pod, once the pod passes the
podman-pod-setup check; a pod that fails it is set up first, without asking
anything, so a run started with nohup sets it up too.

The options go to run_sweep.sh, with --pod <this pod> added when it is not
given. With --dry-run nothing on the pod is set up; a pod that is not ready is
only reported. Installing missing packages needs root, so that step stops and
prints the kubectl exec command to run from the login VM.

Example, inside the pod as your user:
  $0 --dry-run -m "unsloth/gpt-oss-20b-BF16 | gptoss-20b" -w chat
EOF
    exit 0
}

ORIG_ARGS=("$@")
args=() pod="" dry=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pod)
            [[ -n "${2:-}" ]] || { echo "ERROR: --pod needs a pod name" >&2; exit 1; }
            pod="$2"; args+=("$1" "$2"); shift ;;
        --dry-run|-n) dry=true; args+=("$1") ;;
        -h|--help) usage ;;
        *) args+=("$1") ;;
    esac
    shift
done

# shellcheck source=SCRIPTDIR/pod-core-layout.sh
source "$POD_DIR/pod-core-layout.sh"
here=$(hostname 2>/dev/null || uname -n)
if ! pod_on_kubernetes || [[ -n "$pod" && "$pod" != "$here" ]]; then
    if pod_on_kubernetes; then
        echo "ERROR: --pod $pod, but this script is running on pod $here." >&2
    else
        echo "ERROR: this host ($here) is not a Kubernetes pod." >&2
    fi
    printf -v quoted ' %q' "${ORIG_ARGS[@]}"
    echo "       Run it inside the pod, as your user:" >&2
    echo "         kubectl exec -it ${pod:-<pod>} -n ${K8S_NAMESPACE:-zendnn} -- runas $(id -un) \\" >&2
    echo "           bash -lc 'cd $SKILL_DIR && ./pod/run-on-pod.sh$quoted'" >&2
    exit 1
fi
[[ -n "$pod" ]] || args=(--pod "$here" "${args[@]}")

echo "=== Pod $here: podman (podman-pod-setup)"
if bash "$PODMAN_SETUP/preflight.sh"; then
    :
elif $dry; then
    echo "Dry run: nothing is set up. A real run sets the pod up first."
else
    echo ""
    echo "=== Setting up pod $here (podman-pod-setup)"
    if ! bash "$PODMAN_SETUP/setup-all.sh"; then
        echo "" >&2
        echo "Pod $here is not set up; see the [MISS] lines above. If a root" >&2
        echo "command is printed above, run it from the login VM, then run this again." >&2
        exit 1
    fi
fi

echo ""
echo "=== Pod patches (setup-pod.sh)"
RUN_ON_POD=1 "$POD_DIR/setup-pod.sh"

printf -v shown ' %q' "${args[@]}"
echo ""
echo "=== run_sweep.sh$shown"
cd "$SKILL_DIR/scripts"
exec ./run_sweep.sh "${args[@]}"
