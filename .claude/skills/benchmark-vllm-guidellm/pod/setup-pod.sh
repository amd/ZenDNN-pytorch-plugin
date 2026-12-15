#!/bin/bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# ============================================================================
# Prepare benchmark-vllm-guidellm for runs on a Kubernetes pod
# ============================================================================
# Applies the patches in pod/patches to this skill's scripts and to its
# vllm-cpu-perf-eval clone. Safe to rerun: a patch that is already applied is
# left alone. Podman on the pod itself is podman-pod-setup's part (in this
# folder); run-on-pod.sh runs its check, then this script, before each sweep.

set -euo pipefail

POD_DIR="$(cd "$(dirname "$0")" && pwd)"
SKILL_DIR="$(cd "$POD_DIR/.." && pwd)"
PE="$SKILL_DIR/scripts/vllm-cpu-perf-eval"
MODE=apply
# shellcheck source=SCRIPTDIR/pod-core-layout.sh
source "$POD_DIR/pod-core-layout.sh"

usage() {
    cat <<EOF
Usage: $0 [--check | --revert]

Prepares the benchmark-vllm-guidellm skill for runs on a Kubernetes pod.
Podman on the pod is set up by pod/podman-pod-setup; run-on-pod.sh runs
both before a sweep.

  (no option)  apply the patches
  --check      report what is applied; change nothing. Exits 1 unless the
               scripts and main clone patches are both applied
  --revert     take the patches out again, leaving the skill exactly as
               committed

Patches (in $POD_DIR/patches):
  scripts-pod.patch             the skill's run_sweep.sh, generate-config.sh
                                and start.sh
  vllm-cpu-perf-eval-pod.patch  the vllm-cpu-perf-eval clone, after the
                                original vllm-cpu-perf-eval.patch
  audio-model-pod.patch         the same clone, after audio-model.patch;
                                skipped until that patch is applied
EOF
    exit 0
}

case "${1:-}" in
    "") ;;
    --check) MODE=check ;;
    --revert) MODE=revert ;;
    -h|--help) usage ;;
    *) echo "Unknown option: $1 (try --help)" >&2; exit 1 ;;
esac

# git apply resolves a patch's paths from the top of the repository it runs in
# and silently skips paths outside the current directory, so a patch for a
# subdirectory is applied from the top with --directory.
git_apply() {
    local dir="$1" top prefix
    shift
    if top=$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null); then
        prefix=$(git -C "$dir" rev-parse --show-prefix)
        git -C "$top" apply ${prefix:+--directory="$prefix"} "$@"
    else
        git -C "$dir" apply "$@"
    fi
}

# Prints applied, unapplied or conflict for patch $2 against directory $1.
patch_state() {
    if git_apply "$1" -R --check "$2" >/dev/null 2>&1; then
        echo applied
    elif git_apply "$1" --check "$2" >/dev/null 2>&1; then
        echo unapplied
    else
        echo conflict
    fi
}

ok=true

# Handles one patch: $1 label, $2 target dir, $3 patch file, $4 "required" or
# "optional", $5 the hint shown when it neither applies nor is applied.
do_patch() {
    local label="$1" dir="$2" patch="$POD_DIR/patches/$3" need="$4" hint="$5" state
    state=$(patch_state "$dir" "$patch")
    case "$MODE:$state" in
        *:applied)
            if [[ "$MODE" == revert ]]; then
                git_apply "$dir" -R "$patch"
                echo "  [OK]   $label: reverted"
            else
                echo "  [OK]   $label: applied"
            fi ;;
        apply:unapplied)
            git_apply "$dir" "$patch"
            echo "  [OK]   $label: applied now" ;;
        check:unapplied)
            echo "  [MISS] $label: not applied"
            if [[ "$need" == required ]]; then ok=false; fi ;;
        revert:unapplied)
            echo "  [OK]   $label: not applied" ;;
        *:conflict)
            if [[ "$need" == required ]]; then
                echo "  [BAD]  $label: does not apply to $dir"
                echo "         $hint"
                ok=false
            else
                echo "  [SKIP] $label: $hint"
            fi ;;
    esac
}

echo "Skill: $SKILL_DIR"
echo ""

scripts_patch() {
    do_patch "scripts: scripts-pod.patch" "$SKILL_DIR" scripts-pod.patch required \
        "The scripts differ from the ones this patch was made for; regenerate it (see pod/README.md)."
}

# The clone goes first on revert, the reverse of the apply order.
clone_patches() {
    if [[ ! -d "$PE/.git" ]]; then
        echo "  [MISS] vllm-cpu-perf-eval clone: not at $PE"
        echo "         Clone it and apply the original patches first (Setup in"
        echo "         SKILL.md), then rerun this script."
        ok=false
        return 0
    fi
    do_patch "clone: vllm-cpu-perf-eval-pod.patch" "$PE" vllm-cpu-perf-eval-pod.patch required \
        "It goes on top of the original vllm-cpu-perf-eval.patch; apply that first."
    do_patch "clone: audio-model-pod.patch" "$PE" audio-model-pod.patch optional \
        "needs audio-model.patch on the clone first; only -w audio uses it"
}

# The pods ship no Hugging Face CLI, which start.sh needs to fill the model
# cache. A venv in the NFS home serves every pod; it has to be created on a pod,
# whose Python the login VM does not have.
hf_cli() {
    pod_on_kubernetes || return 0
    if command -v hf >/dev/null 2>&1 || command -v huggingface-cli >/dev/null 2>&1; then
        echo "  [OK]   hf CLI: $(command -v hf || command -v huggingface-cli)"
    else
        echo "  [WARN] hf CLI: not on PATH; start.sh needs it to fill the model cache. Once, in a pod:"
        echo "           python3 -m venv ~/.venvs/hf && ~/.venvs/hf/bin/pip install huggingface_hub"
        echo "         and before each run: export PATH=\"\$PATH:\$HOME/.venvs/hf/bin\""
    fi
}

if [[ "$MODE" == revert ]]; then
    clone_patches
    scripts_patch
else
    scripts_patch
    clone_patches
    hf_cli
fi

echo ""
if ! $ok; then
    echo "Not ready. Fix the [MISS] and [BAD] items above, then rerun." >&2
    exit 1
fi
case "$MODE" in
    revert) echo "Reverted. The skill is back to its committed state." ;;
    *)      echo "Patches ready."
            if [[ -z "${RUN_ON_POD:-}" ]]; then
                echo "Inside the pod, as your user (checks and sets up podman first):"
                echo "  cd $SKILL_DIR && ./pod/run-on-pod.sh --dry-run -m <model> -w chat"
            fi ;;
esac
