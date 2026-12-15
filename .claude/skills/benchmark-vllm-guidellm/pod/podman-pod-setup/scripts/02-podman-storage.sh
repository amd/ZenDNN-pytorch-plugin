#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# Step 2: point rootless podman's storage at the pod's local /tmp (not the NFS
# home) and force fuse-overlayfs. Native overlay cannot stack on these pods'
# overlay root:
#   'overlay' is not supported over overlayfs, a mount_program is required
# Also fixes: "lsetxattr ... operation not supported" / "Network file system
# detected". Idempotent: a conf that already has both is left alone.
#
# storage.conf is in the NFS home, so every pod reads it, and once it names
# fuse-overlayfs, podman works only on pods that have it (step 1). An existing
# file is copied to storage.conf.bak-<time> before it is rewritten.
set -uo pipefail
# shellcheck source=SCRIPTDIR/common.sh
source "$(dirname "$0")/common.sh"
need_user

hdr "podman storage -> local /tmp via fuse-overlayfs"
command -v fuse-overlayfs >/dev/null 2>&1 || die "fuse-overlayfs missing -- run 01-tooling.sh first"
command -v podman >/dev/null 2>&1 || die "podman missing -- run 01-tooling.sh first"
FUSE="$(command -v fuse-overlayfs)"
CONF="$STORAGE_CONF"

show_conf() { grep -E '^\s*(driver|runroot|graphroot|mount_program)' "$CONF" | sed 's/^/     /'; }

if [ -f "$CONF" ] && conf_on_local_disk && grep -q 'fuse-overlayfs' "$CONF"; then
  say "OK  already on local disk with fuse-overlayfs:"
  show_conf
else
  if [ -f "$CONF" ]; then
    bak="$CONF.bak-$(date +%Y%m%d-%H%M%S)"
    say "$CONF does not keep storage on local disk through fuse-overlayfs:"
    show_conf
    cp -p "$CONF" "$bak" || die "could not copy $CONF to $bak; left it unchanged"
    say "Rewriting it; the old file is kept as $bak."
    say "Every pod that mounts this home reads it, so podman then works only on"
    say "pods that have fuse-overlayfs (01-tooling.sh)."
  fi
  mkdir -p "$(dirname "$CONF")" "/tmp/${U}-podman-run" "/tmp/${U}-podman/storage"
  cat > "$CONF" <<EOF
# Written by podman-pod-setup (02-podman-storage.sh).
[storage]
# graphroot MUST be local disk (not the NFS \$HOME) or image unpack fails with
# "lsetxattr ... operation not supported". /tmp is local on these pods, and
# images there last until the pod is recreated.
# The pod root is itself overlayfs, so native overlay is rejected unless
# mount_program is fuse-overlayfs.
driver = "overlay"
runroot = "/tmp/${U}-podman-run"
graphroot = "/tmp/${U}-podman/storage"

[storage.options.overlay]
mount_program = "${FUSE}"
# Without a subuid range podman maps a single UID and cannot chown image
# layers to other owners; this lets it pull them anyway.
ignore_chown_errors = "true"
EOF
  say "FIXED wrote $CONF"
fi

if ! out="$(podman info --format 'verify: graphroot={{.Store.GraphRoot}} driver={{.Store.GraphDriverName}} status={{.Store.GraphStatus}}' 2>&1)"; then
  printf '%s\n' "$out" | sed 's/^/     /' >&2
  die "podman info failed. Storage is not usable yet."
fi
printf '%s\n' "$out" | grep '^verify:' | sed 's/^/     /'
