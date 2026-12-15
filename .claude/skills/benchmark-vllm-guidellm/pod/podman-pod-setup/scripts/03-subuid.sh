#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# Optional step 3 (setup-all.sh --subuid): give the user a subuid/subgid range
# so images whose processes switch to another user work. Fixes:
# "cannot setresuid to 1001: Invalid argument" and
# "no subuid ranges found for user <user>".
# PRIVILEGED (sudo). DESTRUCTIVE (podman system reset) only when this script
# creates the first range — an existing name or numeric-uid line is left as-is
# so images already pulled on the pod are not wiped.
# Pass --yes / FORCE=1 to skip the confirmation prompt.
set -uo pipefail
[ "${1:-}" = "--yes" ] && export ASSUME_YES=1
# shellcheck source=SCRIPTDIR/common.sh
source "$(dirname "$0")/common.sh"
need_user

hdr "rootless subuid range"
RANGE_START="${SUBUID_START:-200000}"; RANGE_SIZE="${SUBUID_SIZE:-65536}"
UIDN="$(id -u)"

command -v newuidmap >/dev/null 2>&1 || die "newuidmap missing -- run 01-tooling.sh first"

# libsubid matches the login name only. A numeric-uid line
# (50019749:200000:65536) does not satisfy a lookup for "sanadani".
# If that line is what the pod already has, copy its range onto the login
# name and do not reset the store.
name_uid="$(grep "^${U}:" /etc/subuid 2>/dev/null | head -1)"
name_gid="$(grep "^${U}:" /etc/subgid 2>/dev/null | head -1)"
num_uid="$(grep "^${UIDN}:" /etc/subuid 2>/dev/null | head -1)"
num_gid="$(grep "^${UIDN}:" /etc/subgid 2>/dev/null | head -1)"

if [ -n "$name_uid" ] && [ -n "$name_gid" ]; then
  say "OK  subuid/subgid already set for ${U}:"
  printf '     %s\n' "$name_uid" "$name_gid"
  say "mapping:"
  podman unshare cat /proc/self/uid_map 2>&1 | sed 's/^/     /' | head -3
  exit 0
fi

uid_line="${name_uid:-$num_uid}"
gid_line="${name_gid:-$num_gid}"

# Copy an existing half so the new line uses the same range (no overlap, no reset).
src_line="${uid_line:-$gid_line}"
if [ -n "$src_line" ]; then
  RANGE_START="${src_line#*:}"; RANGE_START="${RANGE_START%%:*}"
  RANGE_SIZE="${src_line##*:}"
fi
line="${U}:${RANGE_START}:${RANGE_SIZE}"

first_range=0
[ -z "$uid_line" ] && [ -z "$gid_line" ] && first_range=1
if ! have_root; then
  warn "adding the range needs root, and there is no passwordless sudo here."
  say  "   From the login VM, as root in the pod:"
  say  "     kubectl exec $POD -n $NS -- sh -c 'grep -q \"^${U}:\" /etc/subuid || echo $line >> /etc/subuid; grep -q \"^${U}:\" /etc/subgid || echo $line >> /etc/subgid'"
  if [ "$first_range" = 1 ]; then
    say  "   then, in the pod as yourself: podman system reset -f && podman system migrate"
    say  "   (DESTROYS local podman images pulled before the range existed)"
  fi
  exit 1
fi

say "Will add:  $line  to /etc/subuid and /etc/subgid"
if [ "$first_range" = 1 ]; then
  say "then run:  podman system reset -f && podman system migrate"
  say "           (DESTROYS local podman images pulled before the range existed)"
else
  say "One of the two files already has a range; the missing file is filled in."
  say "The local image store is NOT reset."
fi
confirm "Proceed?" || { say "skipped (pass --yes to proceed)."; exit 1; }

grep -q "^${U}:" /etc/subuid 2>/dev/null || echo "$line" | $SUDO tee -a /etc/subuid >/dev/null
grep -q "^${U}:" /etc/subgid 2>/dev/null || echo "$line" | $SUDO tee -a /etc/subgid >/dev/null
if [ "$first_range" = 1 ]; then
  podman system reset -f
  podman system migrate
fi
say "OK  mapping now:"
podman unshare cat /proc/self/uid_map 2>&1 | sed 's/^/     /' | head -3
