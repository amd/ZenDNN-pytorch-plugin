#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# Step 1: install what rootless podman needs on these pods. Needs root (uses
# sudo when not root, and prints the kubectl exec command when there is none).
# The pods' automatic prerequisites install podman without its recommended
# packages, so a fresh or recreated pod has neither fuse-overlayfs (storage on
# the overlay root, step 2) nor podman's network helper, without which no
# container starts on a bridge network. Installs only what is missing.
set -uo pipefail
# shellcheck source=SCRIPTDIR/common.sh
source "$(dirname "$0")/common.sh"

hdr "tooling (podman, fuse-overlayfs, network helper, uidmap)"
read -r helper helper_pkg <<< "$(net_helper)"
missing=()
command -v podman >/dev/null 2>&1         || missing+=(podman)
command -v fuse-overlayfs >/dev/null 2>&1 || missing+=(fuse-overlayfs)
command -v "$helper" >/dev/null 2>&1      || missing+=("$helper_pkg")
command -v newuidmap >/dev/null 2>&1      || missing+=(uidmap)

if [ "${#missing[@]}" -eq 0 ]; then
  say "OK  podman, fuse-overlayfs, $helper and newuidmap are installed"
  exit 0
fi
say "missing packages: ${missing[*]}"
if ! have_root; then
  warn "installing them needs root, and there is no passwordless sudo here."
  say  "   From the login VM, as root in the pod:"
  say  "     kubectl exec $POD -n $NS -- sh -c 'apt-get update -qq && apt-get install -y ${missing[*]}'"
  say  "   then run this again."
  exit 1
fi
# apt on these pods intermittently exits 100 (dpkg lock / mirror hiccup). Retry.
ok=0
for attempt in 1 2 3; do
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq || true
  if $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing[@]}"; then ok=1; break; fi
  warn "apt-get install failed (attempt $attempt); retrying"
  sleep 5
done
[ "$ok" = 1 ] || die "apt-get install failed after 3 attempts: ${missing[*]}"
say "OK  installed: ${missing[*]}"
