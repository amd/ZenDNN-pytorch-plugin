#!/bin/bash

# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

# ============================================================================
# Core-layout discovery and checks for Kubernetes NUMA pods
# ============================================================================
# Meant to be sourced, not executed: the skill's run_sweep.sh, generate-config.sh
# and start.sh source it from here once patches/scripts-pod.patch is applied.
#
# On the Kubernetes NUMA dev pods the kubelet gives every pod one whole NUMA
# node, and the core numbers differ per pod: pod-4 gets 128-159 on NUMA 4,
# pod-5 gets 160-191 on NUMA 5, and so on. Hardcoding NGINX_CORES / GUIDELLM_CPUS /
# VLLM_START_CORE therefore breaks the moment you land on a different pod.
#
# These helpers read the cores the pod was granted -- the same numbers
# `pod-info` prints -- so the benchmark scripts can derive their layout and
# check every core they are about to use against the pod.
#
# A pod is recognised by its Kubernetes markers, not by its cpuset alone: a
# small VM can also sit on a single NUMA node.
#
#   pod-4        cores 128-159   memory node 4    Kubernetes  -> pod
#   login VM     cores 0-31      memory node 0    -           -> not a pod
#   bare metal   cores 0-255     memory 0-7       -           -> not a pod
#
# The cores are read from the pod's cgroup rather than from this process' CPU
# affinity, which a launcher started under `taskset -c 128,129` narrows to two.

# True inside a Kubernetes container.
pod_on_kubernetes() {
    [[ -d /var/run/secrets/kubernetes.io/serviceaccount || -n "${KUBERNETES_SERVICE_HOST:-}" ]]
}

# This process' cgroup v2 directory.
pod_cgroup_dir() {
    local rel
    rel=$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null)
    [[ -n "$rel" ]] || return 1
    rel="/sys/fs/cgroup${rel%/}"
    [[ -d "$rel" ]] || return 1
    printf '%s\n' "$rel"
}

# Cores ($1=cpus) or memory nodes ($1=mems) granted to the pod.
_pod_granted() {
    local dir list=""
    if dir=$(pod_cgroup_dir) && [[ -r "$dir/cpuset.$1.effective" ]]; then
        list=$(<"$dir/cpuset.$1.effective")
    fi
    if [[ -z "$list" ]]; then
        case "$1" in
            cpus) list=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null) ;;
            mems) list=$(awk '/^Mems_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null) ;;
        esac
    fi
    [[ -n "$list" ]] || return 1
    printf '%s\n' "$list"
}
pod_cpus() { _pod_granted cpus; }
pod_mems() { _pod_granted mems; }

# Contiguous core range of the pod, e.g. "128-159". A comma-separated list is
# rejected: the layout arithmetic assumes one block, which is what the pods
# always provide.
pod_cpu_range() {
    local list
    list=$(pod_cpus) || return 1
    [[ "$list" =~ ^[0-9]+-[0-9]+$ ]] || return 1
    printf '%s\n' "$list"
}

# The single NUMA node the pod's memory is bound to, e.g. "4".
pod_numa_node() {
    local list
    list=$(pod_mems) || return 1
    [[ "$list" =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$list"
}

# True on a Kubernetes pod that owns one block of cores on one NUMA node, the
# shape the automatic layouts are derived from.
pod_is_numa_pinned() {
    pod_on_kubernetes && pod_cpu_range >/dev/null 2>&1 && pod_numa_node >/dev/null 2>&1
}

# True when this user may create child cgroups here and enable cpuset in them,
# which rootless podman needs to apply --cpuset-cpus/--cpuset-mems. Without it
# podman starts the container anyway and drops the limit without a word. This
# is a heuristic and no pod that passes it has been tried; a pod that fails it
# is pinned by CPU affinity, which works on every pod.
pod_cgroup_delegated() {
    local dir
    dir=$(pod_cgroup_dir) || return 1
    [[ -w "$dir" && -w "$dir/cgroup.subtree_control" ]] \
        && grep -qw cpuset "$dir/cgroup.controllers" 2>/dev/null
}

# Set arithmetic on CPU (or NUMA node) lists such as "128-131,140":
#   cpulist_op minus A B   entries of A that are not in B
#   cpulist_op and   A B   entries in both
# Prints a compact list, empty when there are none. Exit status 2 means A or B
# is not a valid list.
cpulist_op() {
    awk -v op="$1" -v a="$2" -v b="$3" '
        function expand(list, set,    n, parts, i, r, lo, hi, c) {
            gsub(/[ \t]/, "", list)
            n = split(list, parts, ",")
            for (i = 1; i <= n; i++) {
                if (parts[i] == "") continue
                if (parts[i] ~ /^[0-9]+-[0-9]+$/) { split(parts[i], r, "-"); lo = r[1] + 0; hi = r[2] + 0 }
                else if (parts[i] ~ /^[0-9]+$/) { lo = parts[i] + 0; hi = lo }
                else { bad = 1; return }
                if (lo > hi) { bad = 1; return }
                for (c = lo; c <= hi; c++) set[c] = 1
                if (lo < min) min = lo
                if (hi > max) max = hi
            }
        }
        function emit(s, e) { out = out "," (s == e ? s : s "-" e) }
        BEGIN {
            min = 1e9; max = -1
            expand(a, A); expand(b, B)
            if (bad) exit 2
            start = -1
            for (c = min; c <= max; c++) {
                keep = (op == "minus") ? ((c in A) && !(c in B)) : ((c in A) && (c in B))
                if (!keep) continue
                if (start < 0 || c != prev + 1) { if (start >= 0) emit(start, prev); start = c }
                prev = c
            }
            if (start >= 0) emit(start, prev)
            print substr(out, 2)
        }'
}

# Prints the first core after list $2, or $1 when $2 ends below $1, is empty or
# is not a valid list. The pod layout places each derived role after this.
cpulist_after() {
    local top
    top=$(cpulist_op and "$2" "$2" 2>/dev/null) || top=""
    top="${top##*[,-]}"
    if [[ "$top" =~ ^[0-9]+$ ]] && (( top >= $1 )); then
        printf '%s\n' "$(( top + 1 ))"
    else
        printf '%s\n' "$1"
    fi
}

# Helpers for slicing a "LO-HI" range.
pod_range_lo()    { printf '%s\n' "${1%-*}"; }
pod_range_hi()    { printf '%s\n' "${1#*-}"; }
pod_range_count() { printf '%s\n' "$(( ${1#*-} - ${1%-*} + 1 ))"; }
