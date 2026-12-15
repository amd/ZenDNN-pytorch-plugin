#!/usr/bin/env bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# common.sh -- shared helpers for the podman-pod-setup scripts.
# Source it from the other scripts: source "$(dirname "$0")/common.sh"
# shellcheck disable=SC2034  # U, POD, NS and SUDO are for the scripts that source this file

U="$(id -un)"
POD="$(hostname 2>/dev/null || uname -n)"
NS="${K8S_NAMESPACE:-zendnn}"
STORAGE_CONF="${XDG_CONFIG_HOME:-$HOME/.config}/containers/storage.conf"

say()  { printf '%s\n' "$*"; }
hdr()  { printf '\n==== %s ====\n' "$*"; }
warn() { printf 'WARN: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# sudo wrapper: use sudo only if not already root.
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

# True when root, or when passwordless sudo works. The pods have no sudo by
# default; root commands then run from the login VM through kubectl exec.
have_root() { [ "$(id -u)" -eq 0 ] || sudo -n true 2>/dev/null; }

# True inside a Kubernetes container.
on_kubernetes() {
  [ -d /var/run/secrets/kubernetes.io/serviceaccount ] || [ -n "${KUBERNETES_SERVICE_HOST:-}" ]
}

# storage.conf and the subuid range belong to the user who runs podman; as
# root they would land in root's home.
need_user() {
  [ "$(id -u)" -ne 0 ] || die "run this as your user (kubectl exec ... -- runas <ntid> ...), not as root"
}

# yes/no confirm. Auto-yes when FORCE=1 or --yes was passed (ASSUME_YES=1).
# Without a terminal there is nobody to ask, and the answer is no.
confirm() {
  local ans=""
  [ "${ASSUME_YES:-0}" = 1 ] && return 0
  [ "${FORCE:-0}" = 1 ] && return 0
  read -r -p "$1 [y/N] " ans || true
  case "$ans" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

# Rootless podman's network helper: slirp4netns up to podman 4, pasta (package
# passt) from podman 5. Prints "<command> <package>".
net_helper() {
  local major
  major="$(podman --version 2>/dev/null | awk '{print $3}' | cut -d. -f1)"
  case "$major" in
    ''|*[!0-9]*) echo "slirp4netns slirp4netns" ;;
    *) if [ "$major" -ge 5 ]; then echo "pasta passt"; else echo "slirp4netns slirp4netns"; fi ;;
  esac
}

# graphroot set in storage.conf, empty when there is none.
conf_graphroot() {
  sed -n 's/^[[:space:]]*graphroot[[:space:]]*=[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' \
    "$STORAGE_CONF" 2>/dev/null | head -1
}

# Cores ($1 = cpus) or memory nodes ($1 = mems) the pod may use: its own
# cgroup's cpuset, else this process' allowed list. The cpuset files at the
# top of /sys/fs/cgroup describe the whole machine on these pods.
pod_cpuset() {
  local rel list=""
  rel="$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)"
  if [ -n "$rel" ] && [ -r "/sys/fs/cgroup${rel%/}/cpuset.$1.effective" ]; then
    list="$(cat "/sys/fs/cgroup${rel%/}/cpuset.$1.effective")"
  fi
  if [ -z "$list" ]; then
    case "$1" in
      cpus) list="$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null)" ;;
      mems) list="$(awk '/^Mems_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null)" ;;
    esac
  fi
  printf '%s\n' "${list:-?}"
}

# True when storage.conf keeps podman's storage on the pod's local disk.
conf_on_local_disk() {
  case "$(conf_graphroot)" in
    /tmp/*|/var/tmp/*|/scratch/*) return 0 ;;
    *) return 1 ;;
  esac
}
