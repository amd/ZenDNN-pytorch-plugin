#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# preflight.sh -- check that this pod is set up for rootless podman.
# One [OK] / [MISS] / [WARN] / [INFO] line per item. Fixes nothing, though
# 'podman info' creates podman's empty store the first time it runs.
# Exits 0 when the pod is set up, 1 when a [MISS] item needs setup-all.sh.
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=SCRIPTDIR/common.sh
source "$D/common.sh"

usage() {
  cat <<EOF
Usage: $0 [--subuid]

Checks that this pod is set up for rootless podman: tooling, storage on the
pod's local disk through fuse-overlayfs, and podman's runtime directory.
Exits 0 when it is, 1 when setup-all.sh has something to do.

  --subuid   also require a subuid/subgid range for $U
EOF
  exit 0
}

want_subuid=0
case "${1:-}" in
  "") ;;
  --subuid) want_subuid=1 ;;
  -h|--help) usage ;;
  *) die "unknown option: $1 (try --help)" ;;
esac
need_user

ok=1
good() { printf '  [OK]   %s\n' "$1"; }
info() { printf '  [INFO] %s\n' "$1"; }
more() { local l; for l in "$@"; do printf '         %s\n' "$l"; done; }
miss() { printf '  [MISS] %s\n' "$1"; shift; more "$@"; ok=0; }
attn() { printf '  [WARN] %s\n' "$1"; shift; more "$@"; }

say "podman-pod-setup check: $U on $POD"
on_kubernetes || info "not a Kubernetes pod; these checks are meant for the zendnn dev pods"

# 1. Tooling. Without the network helper no container starts on a bridge network.
read -r helper _ <<< "$(net_helper)"
tools=(podman fuse-overlayfs "$helper")
[ "$want_subuid" = 1 ] && tools+=(newuidmap newgidmap)
missing=()
for t in "${tools[@]}"; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
if [ "${#missing[@]}" -eq 0 ]; then
  good "tooling: ${tools[*]}"
else
  miss "tooling: no ${missing[*]}" "-> 01-tooling.sh (installing needs root)"
fi

# 2. Storage on the pod's local disk, through fuse-overlayfs. podman runs only
# once the conf is right: with storage on NFS it would start a store there.
pinfo=""
if [ ! -f "$STORAGE_CONF" ]; then
  miss "storage: no $STORAGE_CONF" "-> 02-podman-storage.sh"
elif ! conf_on_local_disk; then
  miss "storage: graphroot '$(conf_graphroot)' is not on the pod's local disk" "-> 02-podman-storage.sh"
elif ! grep -q 'fuse-overlayfs' "$STORAGE_CONF"; then
  miss "storage: $STORAGE_CONF sets no fuse-overlayfs mount_program" "-> 02-podman-storage.sh"
elif [ "${#missing[@]}" -gt 0 ]; then
  info "storage: $(conf_graphroot) through fuse-overlayfs; podman is tried once the tooling is in"
elif ! pinfo="$(podman --log-level=debug info 2>&1)"; then
  miss "storage: 'podman info' fails:" \
       "$(grep -m1 '^Error' <<< "$pinfo" || echo 'run it to see why')" \
       "-> reference.md (next to scripts/) has the fix for the usual errors"
  pinfo=""
else
  good "storage: $(conf_graphroot) through fuse-overlayfs"
fi

# 3. subuid range, required only with --subuid.
if grep -q "^${U}:" /etc/subuid 2>/dev/null && grep -q "^${U}:" /etc/subgid 2>/dev/null; then
  if [ "$want_subuid" = 1 ]; then good "subuid: range for $U"; else info "subuid: $U has a range"; fi
elif [ "$want_subuid" = 1 ]; then
  if grep -q "^$(id -u):" /etc/subuid 2>/dev/null; then
    miss "subuid: only a numeric-uid line, which podman does not read" \
         "-> 03-subuid.sh copies it onto $U (needs root)"
  else
    miss "subuid: no range for $U" "-> 03-subuid.sh (needs root; resets the image store)"
  fi
else
  info "subuid: none for $U, so podman maps only your uid (--subuid adds a range)"
fi

# 4. podman's runtime directory. Its database keeps the one of the call that
# created it (as the tmp dir $XDG_RUNTIME_DIR/libpod/tmp), and other pod
# tooling, such as the multi-instance fleet scripts, uses
# /var/tmp/podman-<user>/run. A call with another XDG_RUNTIME_DIR takes that
# tmp dir but starts a second user namespace, with its own pause process, over
# the same storage. Warning only.
if [ -n "$pinfo" ]; then
  db="$(sed -n '/Overriding tmp dir/{s/.* with \\\{0,1\}"\([^"\\]*\)\/libpod\/tmp\\\{0,1\}" from database.*/\1/p;q}' <<< "$pinfo")"
  if [ -z "$db" ]; then
    good "runtime directory: matches podman's database"
  else
    attn "runtime directory: podman's database was made with XDG_RUNTIME_DIR=$db" \
         "(this shell: ${XDG_RUNTIME_DIR:-none set}), so podman keeps a second user" \
         "namespace over the same storage. Before running podman:" \
         "  export XDG_RUNTIME_DIR=$db"
  fi
fi

# 5. The pod's cores, for pinning.
info "cores: $(pod_cpuset cpus), memory node $(pod_cpuset mems) (04-cpu-numa.sh)"

if [ "$ok" = 1 ]; then
  say "Pod is set up."
  exit 0
fi
flag=""; [ "$want_subuid" = 1 ] && flag=" --subuid"
say "Pod is not set up. Run $D/setup-all.sh$flag, or the step on each [MISS] line."
exit 1
