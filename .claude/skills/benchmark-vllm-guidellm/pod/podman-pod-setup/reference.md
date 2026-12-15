<!-- Copyright &copy; 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Known-issue catalog

Each entry: exact error signature, where it appears, root cause, and the fix.
Assumes the pod's `$HOME` is NFS (`/proj/rdi/staff/<user>`) and podman is
rootless. Replace `<user>` with `$(id -un)`. Scripts referenced live in
`scripts/`.

---

## 1. Podman image store on NFS → `lsetxattr` failure

**Signature** (during `podman pull`):
```
WARN Network file system detected as backing store. Enforcing overlay option force_mask="700"
Error: writing blob: adding layer ... processing tar file(lsetxattr /afs: operation not supported): exit status 1
```
**Root cause:** No `storage.conf` in the pod's `$HOME`, so rootless podman
defaults its graph store to `$HOME/.local/share/containers/storage` on **NFS**.
NFS can't hold the `user.*` xattrs overlay needs to unpack layers.

**Fix:** `scripts/02-podman-storage.sh` writes graphroot/runroot on local `/tmp`
and sets `mount_program` to `fuse-overlayfs` (installed by `01-tooling.sh`).
Native overlay is not enough: on these pods `/tmp` is on the overlay root, and
`podman info` fails with `'overlay' is not supported over overlayfs, a mount_program is required`
until fuse-overlayfs is configured. See issue 2.
```ini
# ~/.config/containers/storage.conf
[storage]
driver = "overlay"
runroot = "/tmp/<user>-podman-run"
graphroot = "/tmp/<user>-podman/storage"
[storage.options.overlay]
mount_program = "/usr/bin/fuse-overlayfs"
ignore_chown_errors = "true"
```
Verify: `podman info` exits 0, graphroot is under `/tmp`, and
`Backing Filesystem` is `overlayfs` (these pods) or `extfs`. There must be no
network-fs warning. A conf that only moves graphroot to `/tmp` is not done.

---

## 2. Native overlay on an overlayfs root → `mount_program is required`

**Signature** (`podman info` / `podman pull`, before any layer is written):
```
Error: 'overlay' is not supported over overlayfs, a mount_program is required: backing file system is unsupported for this graph driver
```
**Root cause:** Turin (and current Venice) numa-dev pods have an overlay root.
`/tmp` and `/var/tmp` are that same overlay filesystem, not extfs. Podman's
kernel overlay driver refuses to stack on overlayfs. `fuse-overlayfs` is not
installed by default. A `storage.conf` that only sets `graphroot = "/tmp/..."`
still fails. `XDG_DATA_HOME=/var/tmp/...` without `mount_program` fails the same way.

Switching the driver to `vfs` after a failed overlay attempt then fails with
`database graph driver "overlay" does not match our graph driver "vfs"`. Delete
the empty graphroot instead of changing drivers.

**Fix:** `scripts/01-tooling.sh` installs `fuse-overlayfs` (apt is retried; it
intermittently exits 100). `scripts/02-podman-storage.sh` sets
`mount_program = "/usr/bin/fuse-overlayfs"` and requires `podman info` to exit 0.
Verify: `podman info` shows `driver=overlay`, graphroot under `/tmp`, and
`Backing Filesystem:overlayfs`.

`storage.conf` is shared by every pod through the NFS home: on a pod without
fuse-overlayfs, podman stops working once the file names it. Run
`preflight.sh` on each pod before using podman there.

---

## 3. No network helper → containers on a bridge network fail to start

**Signature:** on a fresh or recreated pod, every container start on a podman
bridge network fails; the start log shows exit status 127, from the missing
`slirp4netns`. `preflight.sh` reports `[MISS] tooling: no slirp4netns`.

**Root cause:** rootless podman 4 runs bridge networks through `slirp4netns`
(podman 5: `pasta`, package `passt`). The pods' automatic prerequisites
install podman with `--no-install-recommends`, which leaves it out.

**Fix:** `scripts/01-tooling.sh` installs it. Without sudo, as root from the
login VM:
```bash
kubectl exec <pod> -n zendnn -- sh -c 'apt-get update -qq && apt-get install -y slirp4netns'
```
A start that already failed leaves a broken network namespace behind: see
issue 4.

---

## 4. Leftover rootless network namespace → `failed to mount runtime directory`

**Signature** (container start, after issue 3 was fixed):
```
failed to mount runtime directory for rootless netns: no such file or directory
```
**Root cause:** a start that failed for want of `slirp4netns` leaves a
half-built `rootless-netns-*` file, still mounted in podman's namespace. Later
starts find it and skip the setup that creates its directories.

**Fix:** with no containers running, remove it and start again:
```bash
d=${XDG_RUNTIME_DIR:-/tmp/podman-run-$(id -u)}/netns
podman unshare sh -c "umount $d/rootless-netns-*; rm -f $d/rootless-netns-*"
```

---

## 5. Runtime directory differs from podman's database → second user namespace

**Signature** (`podman --log-level=debug info`; `preflight.sh` prints
`[WARN] runtime directory`):
```
Overriding tmp dir "/tmp/podman-run-<uid>/libpod/tmp" with "/var/tmp/podman-<user>/run/libpod/tmp" from database
```
**Root cause:** podman's database (`<graphroot>/libpod/bolt_state.db` or
`db.sql`) keeps the `XDG_RUNTIME_DIR` of the call that created it. Pod tooling
such as the multi-instance fleet scripts uses
`XDG_RUNTIME_DIR=/var/tmp/podman-<user>/run`; a plain `kubectl exec` shell sets
none, so podman falls back to `/tmp/podman-run-<uid>`. A call with the other
directory takes the database's tmp dir but starts a second user namespace,
with its own pause process, over the same storage.

**Fix:** use the directory the database names, before running podman:
```bash
export XDG_RUNTIME_DIR=/var/tmp/podman-$(id -un)/run
```

---

## 6. Rootless has no subuid range → `setresuid` fails

**Signature** (container start):
```
no subuid ranges found for user "<user>" in /etc/subuid
Using rootless single mapping into the namespace. This might break some images
Error: OCI runtime error: crun: cannot setresuid to `1001`: Invalid argument
```
**Root cause:** images that run as a non-root user (UID 1001 for some
GuideLLM images) need that UID inside the namespace; without a subuid range
only one UID maps into it.

**Fix:** if the workload cannot run the container as root (`--user 0:0`),
`scripts/setup-all.sh --subuid` (privileged). Adds `<user>:200000:65536` to
`/etc/subuid` and `/etc/subgid` (override with `SUBUID_START` /
`SUBUID_SIZE`). Podman looks the user up by login name, so a line that
contains only the numeric uid does not count. `03-subuid.sh` copies that
line's range onto the login name (`50019749:200000:65536` →
`<user>:200000:65536`) and leaves the numeric line in place.

`podman system reset -f && podman system migrate` runs only when neither file
had a range yet. An existing numeric line is kept and the login-name line is
added beside it. Do not reset a pod that already has images just to rename the key.

Verify: `podman unshare cat /proc/self/uid_map` shows the 65536 range.

---

## 7. CPU cores outside the pod → unbound threads

**Signature** (in a vLLM container log):
```
OMP: Warning #124: Ignoring invalid OS proc ID 16. ... 47.
OMP: Warning #125: No valid OS proc IDs specified - not using affinity.
```
**Root cause:** cores named in a pinning setting are not in the pod's cpuset,
so OpenMP drops affinity and its threads float over the pod.

**Fix:** pin inside the pod's cores (`scripts/04-cpu-numa.sh`), on one NUMA
node. benchmark-vllm-guidellm derives its layout from them by itself on a pod.

---

## Environment facts
- Pods: zendnn cluster, e.g. `venice-*-os-pod-*` and `turin-xcovoid*-pod-*`,
  label `app=numa-dev`. `kubectl exec` runs as root; `runas <ntid>` runs as
  you and claims the pod. There is no sudo inside.
- `$HOME` = `/proj/rdi/staff/<user>`, **NFS**. Local disk: `/tmp` (large
  `overlay`, not extfs). Use `/tmp` for podman storage. Podman storage on that
  overlay needs `fuse-overlayfs` (issue 2).
- The pods' automatic prerequisites (run as root at pod start) install
  `podman`, `podman-compose`, `ansible`, `uidmap` and `crun` without their
  recommended packages: no `fuse-overlayfs`, no `slirp4netns`.
- `/etc/subuid` may already contain only a numeric-uid line
  (`<uid>:200000:65536`) from an earlier provision. Podman ignores it until the
  same range is also listed under the login name (issue 6).
- Packages, `/tmp` (podman storage and images) and `/etc/subuid` are per-pod
  and vanish when the pod is recreated; `storage.conf` in the NFS home
  persists and is shared by every pod.
