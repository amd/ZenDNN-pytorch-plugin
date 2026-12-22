<!-- Copyright &copy; 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# benchmark-vllm-guidellm on a Kubernetes pod

```
pod turin-xcovoid0023-pod-4: cores 128-159, memory node 4
    GuideLLM                  core 128
    -> NGINX :8080            core 129
         -> vllm-instance-1   cores 130-159   (with -N 2: 130-144, 145-159)
```

This folder holds what a run on one Kubernetes NUMA dev pod (zendnn namespace)
needs on top of the skill, with vLLM, NGINX and GuideLLM all on that pod. The
benchmarking itself is the skill's [SKILL.md](../SKILL.md): its stages, models,
workloads, images, rates and results all apply as written there. The skill's
files stay as committed; the changes a pod run needs are patches that
`setup-pod.sh` applies to your checkout. Rootless podman on the pod is set up
by [podman-pod-setup](podman-pod-setup/SKILL.md), a pod-only skill kept in
this folder, and `run-on-pod.sh` runs both before every sweep:

| File | What it is |
|------|------------|
| `run-on-pod.sh` | runs a sweep on the pod it is in: checks the pod with podman-pod-setup and sets it up when the check fails, applies the patches, then runs `run_sweep.sh --pod <pod>` |
| `podman-pod-setup/` | checks and sets up rootless podman on the pod: its own `SKILL.md`, `scripts/` and error catalog (`reference.md`) |
| `setup-pod.sh` | applies, checks (`--check`) or reverts (`--revert`) the patches below |
| `patches/scripts-pod.patch` | the skill's `scripts/run_sweep.sh`, `generate-config.sh` and `start.sh` |
| `patches/vllm-cpu-perf-eval-pod.patch` | the vllm-cpu-perf-eval clone's GuideLLM role, on top of `../patches/vllm-cpu-perf-eval.patch` |
| `patches/audio-model-pod.patch` | the clone's audio GuideLLM role, on top of `../patches/audio-model.patch` |
| `pod-core-layout.sh` | reads the pod's cores, memory node and cgroup rights; the patched scripts source it |

## Sections
- [Why a pod needs this](#why-a-pod-needs-this)
- [Setup](#setup)
- [Run](#run)
- [Core layout and checks](#core-layout-and-checks)
- [What the patches change](#what-the-patches-change)
- [Verify the pinning](#verify-the-pinning)
- [Gotchas](#gotchas)
- [Updating the patches](#updating-the-patches)

## Why a pod needs this

Every dev pod owns a different block of cores on its own NUMA node (pod-4
128-159 on node 4, pod-5 160-191 on node 5, ...). The skill's defaults are
bare-metal cores (NGINX 1-15, vLLM from 32), which on pod-4 belong to other
pods: vLLM's OpenMP binding then names cores the pod does not have, OpenMP
prints `Ignoring invalid OS proc ID` and runs unbound, and throughput
collapses. The patched `run_sweep.sh` lays the cores out from the pod it runs
in and checks every core before anything starts.

The skill pins containers with cgroup limits (`--cpuset-cpus`,
`--cpuset-mems`, `mem_limit`). On the pods that cannot work, and podman does
not tell you:

- To apply a cgroup limit, rootless podman must create a child cgroup under
  the one it runs in. The pod's cgroup belongs to root, and the pods have no
  systemd to hand a writable cgroup to your user, so podman may not create one.
- podman then starts the container anyway and drops the limit without an
  error. vLLM's API server and engine threads, NGINX and GuideLLM then roam
  every core of the pod, including the ones vLLM's OpenMP threads are bound
  to, and the run is slower with nothing in the logs to say why.
- Fixing it needs root on every pod (cgroup delegation), which a benchmark
  user does not have.

CPU affinity needs no cgroup: a process may restrict itself, and its children,
to cores it already owns. So on a pod the patched scripts switch to
`--no-limits` by themselves and pin every container by affinity. vLLM starts
under `taskset -c <its cores>`, `start.sh` pins NGINX's processes, GuideLLM
and the `-w embedding` client (`vllm bench serve`) start under
`taskset -c <GUIDELLM_CPUS>`, and the launcher pins itself to the GuideLLM and
NGINX cores so podman's helpers stay off vLLM's. Memory needs no
pinning: the pod's own cgroup already keeps every allocation on its node.
`--no-limits` also drops vLLM's `cap_add: SYS_NICE` and `seccomp=unconfined`,
as it does in the original skill, so vLLM cannot set its own NUMA memory policy
and logs `numa_migrate_pages failed. errno: 1`. On a pod this does not matter,
for the same reason.

## Setup

1. Do the skill's [Setup (one time)](../SKILL.md#setup-one-time): the
   vllm-cpu-perf-eval clone on `2bacf71` with its four patches.
2. That is all up front: `run-on-pod.sh` ([Run](#run)) does the rest before
   every sweep, **inside the pod as your NFS user**. The pod's home differs
   from the login VM's, and the podman settings only count in the pod's.
   `kubectl exec` runs as root unless you use `runas`. It does two things:
   - **The pod.** It runs podman-pod-setup's check and, when that fails, its
     setup. The pod is ephemeral, so this is checked on every run. Setting up
     a fresh pod installs `fuse-overlayfs` and `slirp4netns`, which needs root,
     and rewrites `~/.config/containers/storage.conf` to use fuse-overlayfs,
     after asking (see [podman-pod-setup](podman-pod-setup/SKILL.md)).
   - **The patches.** It runs `setup-pod.sh`. The checkout is on the shared
     `/proj` mount, so they are applied once per checkout, and every pod then
     sees the patched scripts. `audio-model-pod.patch` is skipped until
     `audio-model.patch` is on the clone. The first time, `setup-pod.sh` prints:

   ```
     [OK]   scripts: scripts-pod.patch: applied now
     [OK]   clone: vllm-cpu-perf-eval-pod.patch: applied now
     [OK]   clone: audio-model-pod.patch: applied now
     [OK]   hf CLI: <home>/.venvs/hf/bin/hf
   ```

3. Check at any time with `bash pod/podman-pod-setup/scripts/preflight.sh`
   (the pod) and `./pod/setup-pod.sh --check` (the patches); both change
   nothing and exit 1 when something is missing. `./pod/setup-pod.sh --revert`
   takes the patches out again, leaving the skill exactly as committed.

Off Kubernetes the patched skill behaves as the original except for these, so
the checkout can still serve bare-metal runs:

- `--no-limits` pins by CPU affinity (and keeps `shm_size`) instead of not
  pinning.
- A `GUIDELLM_CPUS` of fewer than 8 CPUs also gives GuideLLM
  `PYTHON_CPU_COUNT=8`, and the audio GuideLLM container honours
  `GUIDELLM_CPUS` / `GUIDELLM_NUMA_NODE` like the LLM one.
- Every `-w audio` run, whatever is set: its GuideLLM container logs through
  `k8s-file` instead of `journald`, and only the dataset cache directory is
  chmod'ed, not the files in it (see [What the patches change](#what-the-patches-change)).

Revert before committing to the skill or pulling changes to it.

The zendnn dev pods already have `podman`, `podman-compose`,
`ansible-playbook` with the `containers.podman` collection, `taskset` and
`git`. They have no Hugging Face CLI, which `start.sh` needs to fill the model
cache. Create a venv in your home once, from inside a pod (the login VM's
Python differs), and put it on `PATH` before each run; `setup-pod.sh` warns
while it is missing:

```bash
python3 -m venv ~/.venvs/hf && ~/.venvs/hf/bin/pip install huggingface_hub
export PATH="$PATH:$HOME/.venvs/hf/bin"
```

A recreated pod lacks `fuse-overlayfs` and `slirp4netns`: the pods' automatic
prerequisites install podman without its recommended packages.
podman-pod-setup keeps podman storage on fuse-overlayfs, since native overlay
refuses a `/tmp` on the pod's overlay root, and rootless podman 4 needs
slirp4netns for the bridge network vLLM and NGINX share. The pods have no
sudo, so podman-pod-setup stops and prints the root command to run from the
login VM:

```bash
kubectl exec <pod> -n zendnn -- sh -c 'apt-get update -qq && apt-get install -y fuse-overlayfs slirp4netns'
```

Both packages are required, so run it whenever the check reports them
missing, without asking. Only the optional subuid range (`/etc/subuid`, which
can wipe the pod's images) needs the user's go-ahead.

## Run

Follow the skill's
[golden rule](../SKILL.md#golden-rule-confirm-then-dry-run) and stages, with
one difference: run inside the pod, through `pod/run-on-pod.sh`. It checks the
pod with podman-pod-setup, sets the pod up when the check fails, applies the
pod patches, then runs `run_sweep.sh` with your options and
`--pod <this pod>`. If you pass `--pod` yourself and the script is running
anywhere else, it stops and prints the `kubectl exec` command for that pod.

```bash
kubectl exec -it turin-xcovoid0023-pod-4 -n zendnn -- runas <ntid> bash -lc '
  cd <checkout>/.claude/skills/benchmark-vllm-guidellm &&
  export VLLM_IMAGE=<image> PATH="$PATH:$HOME/.venvs/hf/bin" &&
  ./pod/run-on-pod.sh --dry-run -m "unsloth/gpt-oss-20b-BF16 | gptoss-20b" -w chat'
```

A dry run sets nothing up; it only reports whether the pod is ready. On a pod
that is not, a real run sets it up first without asking anything, so a run
under `nohup` does too. It rewrites `storage.conf` when needed, keeping the
old file as `storage.conf.bak-<time>`. The one thing it cannot do is install
packages: without fuse-overlayfs or slirp4netns it stops and prints the root
command above. On a new pod, run that command before starting the sweep.

The pods have no tmux. Start a real sweep with `setsid nohup` so it outlives
`kubectl exec`, and follow its log from the login VM (the checkout is on the
shared mount):

```bash
kubectl exec turin-xcovoid0023-pod-4 -n zendnn -- runas <ntid> bash -lc '
  cd <checkout>/.claude/skills/benchmark-vllm-guidellm || exit 1
  export VLLM_IMAGE=<image> PATH="$PATH:$HOME/.venvs/hf/bin"
  setsid nohup ./pod/run-on-pod.sh -m "..." -w chat < /dev/null > sweep.out 2>&1 &'
```

Keep the `&` on the `setsid` line alone. After an `&&` chain it backgrounds
the whole chain, and the shell running it holds `kubectl exec` open until the
sweep ends (the sweep itself still survives a dropped connection).

Set no core variables and no `--no-limits`; the pre-flight shows what was
derived and checked:

```
  --- pod ---
  [OK]   pod            : turin-xcovoid0023-pod-4 (named by --pod)
  [OK]   pod cores      : 128-159, memory node 4 (from the pod's cgroup)
  [INFO] guidellm       : 128 (derived from the pod), memory node 4 (derived from the pod)
  [INFO] nginx          : 129 (derived from the pod)
  [INFO] vllm           : 130-159, 1 x 30 cores, 1 per instance kept free of OpenMP (derived from the pod)
  [OK]   core check     : every core is the pod's; no two roles share one
  [OK]   pinning        : CPU affinity -- --no-limits switched on, since this pod
                          cannot apply cgroup limits for <ntid> (podman would ignore them)
  [OK]   launcher       : would pin this script to 128,129, off vLLM's cores
```

and the run banner repeats it as
`Pod : turin-xcovoid0023-pod-4, cores 128-159 -- guidellm 128, nginx 129, vllm 130-159 (CPU affinity)`.
Then drop `--dry-run`. Results land where the skill puts them.

## Core layout and checks

On a Kubernetes pod (recognised by its service-account token or
`KUBERNETES_SERVICE_HOST`, so a small VM on one NUMA node is not mistaken for
one) every core setting you leave unset is derived from the pod's cgroup:

| Setting | Derived value | On pod-4 |
|---------|---------------|----------|
| `GUIDELLM_CPUS` | the pod's first core | 128 |
| `NGINX_CORES` | the core after GuideLLM's | 129 |
| `VLLM_START_CORE` | the core after NGINX's (with `--lmcache`, after an `LMCACHE_SERVER_CORES` you set) | 130 |
| `CORES_PER_INSTANCE` | the remaining cores divided by `-N` | 30 (`-N 2`: 15) |
| `VLLM_RESERVED_CPUS_PER_INSTANCE` | 1 core per instance kept free of OpenMP for vLLM's API server and engine core | 1 |
| `GUIDELLM_NUMA_NODE` | the pod's memory node | 4 |
| `EMBEDDING_BENCH_CPUS`, `EMBEDDING_BENCH_NUMA` | GuideLLM's cores and node, for the `-w embedding` client | 128, 4 |

A value you set is kept (shown as `as set`), and the roles derived after it
start on the next free core: `GUIDELLM_CPUS=128-131` alone gives NGINX 132 and
vLLM 133-159. On
a 64-core Venice pod (448-511), `GUIDELLM_CPUS=464-479 NGINX_CORES=449-463`
gives one 32-core vLLM instance on 480-511, as on bare metal. With `--lmcache`
the LMCache server shares NGINX's core, as it shares NGINX's cores on bare
metal; `LMCACHE_SERVER_CORES` gives it its own. `AUTO_CORES=false` derives
nothing.

Either way, every value is then checked, and the pre-flight stops on any
`[BAD]` line: a core the pod does not own, two roles sharing a core, a memory
node other than the pod's, too many instances for the pod (`-N 40` on 32
cores), or no core left for OpenMP. The `-w embedding` client's cores and node,
and an `LMCACHE_SERVER_CORES` you set, are checked too. The cores are read from
the pod's cgroup, not from the launcher's affinity, so starting `run_sweep.sh`
under `taskset` cannot shrink the pod. `generate-config.sh` repeats the vLLM,
NGINX and LMCache core check, so `start.sh` run by hand on a pod refuses cores
that are not the pod's. `start.sh` also regenerates a compose it would
otherwise reuse when that compose does not pin to the pod's own cores, such as
one left in the shared checkout by a bare-metal run or by another pod.

## What the patches change

| Patch | File | Change |
|-------|------|--------|
| `scripts-pod.patch` | `run_sweep.sh` | `--pod`; the pod layout, checks and pre-flight block above; automatic `--no-limits` when the pod cannot create cgroups; the launcher pins itself to the GuideLLM and NGINX cores; under `--no-limits` the `-w embedding` client runs as `taskset -c $EMBEDDING_BENCH_CPUS vllm` (passed to Ansible as JSON, since it has spaces); the audio playbook gets `guidellm_cpus`, `guidellm_numa_node` and `guidellm_no_cgroup_limits` like the LLM one |
| | `generate-config.sh` | under `--no-limits`: each vLLM instance and the LMCache server start under `taskset -c <their cores>`, every container records its cores as `x-cpu-affinity`, and `shm_size` stays on vLLM and on a pickle-mode LMCache server (a tmpfs, not a cgroup limit; vLLM 0.34 fails with podman's 64 MB default); refuses vLLM, NGINX or LMCache cores outside the pod |
| | `start.sh` | automatic `--no-limits` on a pod that cannot create cgroups; regenerates a compose it would reuse when that compose does not pin to the pod's cores; pins NGINX's processes (its image has no `taskset`) and re-checks every container thread once the endpoint serves |
| `vllm-cpu-perf-eval-pod.patch` | `roles/benchmark_guidellm` | under `--no-limits`, GuideLLM 0.7 and later starts under `taskset -c $GUIDELLM_CPUS`; `PYTHON_CPU_COUNT=8` when GuideLLM's CPU set has fewer than 8 CPUs (an unset `GUIDELLM_CPUS` leaves it alone); with `HF_CACHE_DIR` set, `HF_MODULES_CACHE=/tmp/hf_modules`, because the shared cache is mounted read-only and a tokenizer with remote code (DeepSeek-Coder-V2-Lite) otherwise fails to load |
| `audio-model-pod.patch` | `roles/benchmark_guidellm_audio` | the same `taskset` and `PYTHON_CPU_COUNT`, no cpuset under `--no-limits`; `k8s-file` log driver; the dataset cache directory chmod'ed without recursing |

`PYTHON_CPU_COUNT`: GuideLLM runs on Python 3.13, which sizes asyncio's default
thread pool as `min(32, cpus + 4)`. GuideLLM parks several of those threads on
its events, messaging loops and startup barrier; with the 5 threads of a
one-core set the barrier never fills and the benchmark hangs after
`Setup complete, starting benchmarks...` until the safety timeout.
`PYTHON_CPU_COUNT=8` gives it the 12-thread pool of 8 CPUs; the pinning is
unchanged.

`-w audio` starts GuideLLM from its own role, which `../patches/audio-model.patch`
adds to the clone, so the GuideLLM role's changes do not reach it.
`audio-model-pod.patch` gives it the same pinning and the same
`PYTHON_CPU_COUNT` (the audio image, GuideLLM 0.8.1, is Python 3.13 too and
gets 5 threads on one core), and fixes two things the pods break:

- **Log driver.** The role asked for `journald`, and the pods have no systemd
  journal: `podman logs` then returns nothing. The role saves each stage's
  `guidellm.log`, and prints a failed stage's last lines, from `podman logs`.
  `k8s-file` is what the GuideLLM role already uses.
- **Cache directory.** The role chmod'ed the GuideLLM dataset cache
  recursively. The cache is on NFS, and files in it written by a container
  under another mapped user fail with `Operation not permitted`, which stops
  the stage. Only the directory itself has to be writable.

## Verify the pinning

`start.sh` pins right after `podman-compose up`, which is where NGINX's
processes get re-pinned, and checks every thread again once the endpoint
serves. The second pass should re-pin nothing. From a pod-4 run:

```
--- Enforcing CPU affinity (--no-limits: no cgroup cpuset) ---
  vllm-instance-1 -> cores 130-159: 30 thread(s), 0 re-pinned
  vllm-nginx-lb -> cores 129: 2 thread(s), 2 re-pinned
...
--- CPU affinity check (every thread of every container) ---
  vllm-instance-1 -> cores 130-159: 305 thread(s), 0 re-pinned
  vllm-nginx-lb -> cores 129: 2 thread(s), 0 re-pinned
```

During the run, from another shell in the pod (as your user), count every
thread of every container by the cores it may run on:

```bash
for c in $(podman ps --format '{{.Names}}'); do
  echo "$c: $(for p in $(podman top "$c" hpid | tail -n +2); do
    cat /proc/$p/task/*/status | awk '/^Cpus_allowed_list/ {print $2}'
  done | sort | uniq -c | xargs)"
done
```

Each container should show one core list, its own: vLLM `130-159`, NGINX
`129`, GuideLLM `128` on pod-4. A container on `128-159`, the whole pod, is
unpinned. The instance's log, saved as
`sweep-logs/<time>/container-logs/vllm-instance-1.log`, must show
`core ids=[130, ..., 158]` (its cores less the reserved one) and no
`Ignoring invalid OS proc ID` or `not using affinity`.

## Gotchas

- **Run as your user, inside the pod.** `kubectl exec` defaults to root; use
  `runas <ntid>`. `runas: pod ... is IN USE by: <user>` means someone else holds
  the pod; pick another.
- **Images do not survive the pod.** podman storage is on the pod's local disk
  (NFS cannot hold it), so a recreated pod pulls the image again.
- **podman errors are pod issues.** `failed to mount runtime directory for
  rootless netns`, storage or network-helper errors, and a second podman user
  namespace after the fleet scripts used the pod (`Overriding tmp dir ... from
  database`) each have a fix in podman-pod-setup's
  [reference.md](podman-pod-setup/reference.md). Its check warns about the
  runtime directory and prints the `XDG_RUNTIME_DIR` to export before running.
- **Keep your user without a subuid range here.** With none,
  `generate-config.sh` runs vLLM as container root, which is your own uid, and
  every pod sweep so far ran that way. podman-pod-setup adds a range only with
  `--subuid`. With a range, vLLM runs as the image's user instead, a different
  host uid, and writes to the NFS model cache as that uid, which has not been
  tested. Set `FORCE_ROOT_USER=1` to keep container root.
- **`podman exec` is not pinned.** A process started with `podman exec` (the
  `start.sh` health probes, a shell you open) is a child of conmon, not of the
  container, so `start.sh` neither counts nor pins it. It runs on the cores of
  the shell that started it, the whole pod from an unpinned shell, and shows in
  the `podman top` check above while it runs.
- **GuideLLM before 0.7 is not pinned.** Only the 0.7+ container start has the
  `taskset` entrypoint; an older image has just a podman cpuset, which the pods
  ignore. The entrypoint is `taskset -c <cores> /opt/app-root/bin/guidellm`,
  so an image also needs `taskset` and GuideLLM at that path. The skill's
  images (0.7.2 for chat, 0.8.1 for audio) have both; no other has been tried.
- **A pod that delegates cgroups is untested.** A pod whose cgroup and its
  `cgroup.subtree_control` are writable, with the cpuset controller, counts as
  delegated and is pinned by cgroup cpuset instead of affinity. No dev pod is
  like that, so the path has not run on a pod. If containers there show the
  whole pod in the `podman top` check above, pass `--no-limits`.
- **`[BAD] ... not on this pod`**: a core setting from another pod or from a
  bare-metal recipe. Unset it to have it derived, or pick cores from the
  `pod cores` line.
- **Two-pod and fleet runs** (load generator on another pod) are not covered
  here.

## Updating the patches

`setup-pod.sh --check` prints `[BAD] ... does not apply` once the skill's
scripts or its clone patches have moved on. Rebuild the scripts patch against
the new scripts from the repository root, with the pod patches reverted:

```bash
S=.claude/skills/benchmark-vllm-guidellm
git apply --3way --directory="$S/" "$S/pod/patches/scripts-pod.patch"
# resolve the conflicts and test, then:
git diff HEAD --relative="$S/" -- "$S/scripts" > "$S/pod/patches/scripts-pod.patch"
git checkout HEAD -- "$S/scripts"
```

`--3way` stages what it applies, hence `git diff HEAD`. The clone keeps the
original patches staged on top of `2bacf71`, so rebuild a clone patch in a
throwaway local clone where those are committed: clone `$PE`, check out
`2bacf71`, apply `git -C "$PE" diff --cached` with `--index` and commit it;
then apply the pod patch with `--3way`, resolve, and write `git diff HEAD`
back to the pod patch.
