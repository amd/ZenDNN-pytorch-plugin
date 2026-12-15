---
name: podman-pod-setup
description: >-
  Checks and sets up rootless podman on a zendnn Kubernetes dev pod (Turin or
  Venice numa-dev pods, NFS home): fuse-overlayfs and podman's network helper
  (slirp4netns, or pasta from podman 5), image storage on the pod's local disk,
  and optionally a subuid range. Use on a fresh or recreated pod before running
  containers, when a workload needs a set-up pod (benchmark-vllm-guidellm's
  pod/run-on-pod.sh, next to this folder, runs this check first), or on
  rootless podman errors on a pod: "lsetxattr ... operation not supported",
  "Network file system detected
  as backing store", "'overlay' is not supported over overlayfs, a
  mount_program is required", container starts failing for want of
  slirp4netns, "failed to mount runtime directory for rootless netns", or
  "cannot setresuid to 1001".
---

<!-- Copyright &copy; 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Podman setup on a Kubernetes dev pod

Sets up rootless podman on a zendnn dev pod, and checks whether a pod is set
up. These pods have an **NFS `$HOME`** (`/proj/rdi/staff/<user>`), an overlay
root filesystem and no systemd. Their automatic prerequisites install podman
without its recommended packages, and the cluster recreates pods, wiping
everything outside `/proj`. Rootless podman then lacks what the bundled
scripts put back. This skill covers podman only; a workload brings its own
steps on top. It lives in benchmark-vllm-guidellm's `pod/` folder, with the
rest of that skill's pod support, but its scripts work on their own.

## Golden rules
- Run the scripts **inside the pod, as your user**
  (`kubectl exec <pod> -n zendnn -- runas <ntid> ...`). Storage and subuid
  settings belong to the user who runs podman, so the scripts refuse to run as
  root.
- **Never** put podman storage on NFS (`/proj`, `$HOME`). Always local `/tmp`.
  The pod root is overlayfs, so `storage.conf` must set `mount_program` to
  `fuse-overlayfs`. A graphroot on `/tmp` alone is not enough: native overlay
  refuses to stack on overlayfs.
- The pod is **ephemeral**: packages, `/tmp` (images included) and
  `/etc/subuid` vanish when it is recreated. Check before each use
  (`preflight.sh`) and set up again when the check fails.
- `storage.conf` is in the NFS home, so **every pod reads it**. Once it names
  fuse-overlayfs, podman works only on pods where step 1 installed it.
- The setup is what podman needs on these pods, so it runs **without
  asking**: installing the missing packages (`01-tooling.sh`) and rewriting
  `storage.conf` (`02-podman-storage.sh`, which keeps the old file as
  `storage.conf.bak-<time>`). The pods have no sudo, so `01-tooling.sh` prints
  its root command; run it from the login VM through
  `kubectl exec <pod> -n zendnn -- ...`, without `runas`.
- The optional subuid range (`03-subuid.sh`) is the user's call: it edits
  `/etc/subuid` and, on the first range, wipes the pod's images with
  `podman system reset`. Present it and ask (AskQuestion) first.

## Bundled scripts (`scripts/`)
| Script | Does | Safety |
|---|---|---|
| `preflight.sh [--subuid]` | one `[OK]`/`[MISS]`/`[WARN]`/`[INFO]` line per item; exits 0 when the pod is set up, 1 otherwise | changes nothing (`podman info` creates an empty store the first time) |
| `setup-all.sh [--subuid [--yes]]` | runs 01, 02 and (03), stopping at the first that fails, then 04 and `preflight.sh`, and exits with the check's status | as its steps; asks only before 03 |
| `01-tooling.sh` | installs whichever of `podman`, `fuse-overlayfs`, the network helper (`slirp4netns`; `passt` from podman 5) and `uidmap` is missing (retries apt) | root (sudo, else prints the `kubectl exec` command) |
| `02-podman-storage.sh` | writes `~/.config/containers/storage.conf` → `/tmp` + `fuse-overlayfs`, then checks `podman info` | keeps a copy of an existing file |
| `03-subuid.sh [--yes]` | adds a subuid/subgid range; `podman system reset` only when no range exists yet (name or numeric uid) | root; destructive only on first range; asks first |
| `04-cpu-numa.sh` | prints the pod's cpuset and NUMA map for core pinning | read-only |

## Workflow

### 1. Check
```bash
bash .claude/skills/benchmark-vllm-guidellm/pod/podman-pod-setup/scripts/preflight.sh
```
```
podman-pod-setup check: <ntid> on turin-xcovoid0021-pod-7
  [OK]   tooling: podman fuse-overlayfs slirp4netns
  [OK]   storage: /tmp/<ntid>-podman/storage through fuse-overlayfs
  [INFO] subuid: none for <ntid>, so podman maps only your uid (--subuid adds a range)
  [OK]   runtime directory: matches podman's database
  [INFO] cores: 224-255, memory node 7 (04-cpu-numa.sh)
Pod is set up.
```

### 2. Set up when the check fails
```bash
bash .claude/skills/benchmark-vllm-guidellm/pod/podman-pod-setup/scripts/setup-all.sh
```
It asks nothing, so it also runs without a terminal (`nohup`, `kubectl exec`
without `-it`). Step 1 needs root. Without it the setup stops there, prints
the command to run from the login VM and ends with the check, for example:
```bash
kubectl exec <pod> -n zendnn -- sh -c 'apt-get update -qq && apt-get install -y fuse-overlayfs slirp4netns'
```
Run it, then run `setup-all.sh` again.

### 3. Use podman
Pull images and start containers. Images last until the pod is recreated.
benchmark-vllm-guidellm's `pod/run-on-pod.sh` (`../run-on-pod.sh` from here)
runs step 1, and step 2 when needed, before every sweep.

## subuid ranges
Without a subuid range podman maps only your own uid: container root is you,
and image layers owned by other users are pulled with `ignore_chown_errors`.
An image whose processes switch to another user then fails with
`cannot setresuid to 1001`. `setup-all.sh --subuid` adds a range
(`03-subuid.sh`), which asks first; `--yes` answers for the user once they
have agreed.

Leave it off for workloads that run their containers as container root.
benchmark-vllm-guidellm does so only while your user has no range; with one,
vLLM runs as its image's user and writes the shared Hugging Face cache in
your NFS home under another owner, which has not been tested on the pods.

A pod may carry a line keyed by the numeric uid (`<uid>:200000:65536`).
Podman looks ranges up by login name, so that line does not count;
`03-subuid.sh` copies its range onto the login name without resetting the
image store.

## New / unrecognized issue
Don't guess-fix. Summarize (step + exact error line + pod + likely cause) and
use **AskQuestion** to offer how to proceed (apply a proposed fix / gather
logs / adjust config). Add the new signature and fix to
[reference.md](reference.md) once resolved.

## Full error catalog
See [reference.md](reference.md) for every signature, root cause, and exact fix.
