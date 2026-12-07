# DLRMv2 benchmark on three software stacks, from an empty machine

This guide has two files:
- `README.md` (this file): the steps.
- `dlrmv2_benchmark.patch`: one patch file with all the code changes we need.

Follow the steps in order. Each step says what it does and how to check that it worked.

## 0. Words used in this guide

- **DLRMv2**: a recommendation model. The benchmark gives it batches of samples and counts **samples per second**. More is faster.
- **Stack** (or leg): one software setup we compare. We run three.
- **Conda env**: a separate Python setup with its own packages. Each stack gets its own env, so they do not mix.
- **Patch**: a text file with a list of small edits. `patch -p1` applies it to the folder you run it in.
- **Instance**: one copy of the model in its own process, pinned to fixed CPU cores.
- **Multi-instance run**: many instances at once, to fill the machine.
- **bf16 / fp32**: two number formats. bf16 is smaller and faster.
- **Submodule**: a git repo inside another git repo, in a sub-folder.

| Leg | Conda env | `--backend` | What it is |
|---|---|---|---|
| 1. `zentorch` | `zentorch-dlrm` | `zentorch` | PyTorch 2.15 + the public zentorch 2.15.0.0 release |
| 2. `inductor` | `pt-native` | `inductor` | Stock PyTorch 2.15. This is the baseline. |
| 3. `zenpt` | `zenpt-pr` | `inductor` | PyTorch built from the AMD-Zenai fork at pull request 32, with ideep at pull request 9 |

Leg 3 needs access to the AMD-Zenai GitHub organisation. If you do not have it, skip sections 5 and 9 and run only legs 1 and 2.

## 1. The machine

- Linux on x86_64 with AMD EPYC CPUs. Our test machine had 2 sockets with 128 cores each.
- Disk: about 300 GB free. The model is 98 GB, the dataset is 163 GB, and builds need more.
- RAM: about 500 GB for the full 127-instance run. Our run used about 460 GB.
- Tools: `git`, `curl`, `wget`, `patch`, `ps`. For leg 3 you also need gcc 12 or newer and a C++ toolchain.
- The system jemalloc library, `libjemalloc.so`, usually in `/usr/local/lib`. Do not use the copy inside conda. It crashes the zentorch bf16 path.
- Miniforge (conda). Download it from https://github.com/conda-forge/miniforge.

Check the CPU numbering. This guide assumes socket 0 owns CPU ids `0` to `CPUS_PER_SOCKET-1`, and socket 1 owns the next block.

```bash
lscpu -e | head -5
```

Check that the machine is quiet. Another job changes the numbers a lot.

```bash
uptime
```

If the load average is high, wait until it drops. Then continue.

## 2. Folder, repos, and the patch

### Repos used in this guide

| Repo | Where | Folder in `$SETUP` | Used for | Commit/Branch we used |
|---|---|---|---|---|
| `amd/ZenDNN-pytorch-plugin` | public GitHub | `ZenDNN_PyTorch_Plugin` | The benchmark program (legs 1 and 2) | `189548c9` |
| `amd/ZenDNN-pytorch` | public GitHub | `ZenDNN_PyTorch` | PyTorch fork, embag_harness branch (leg 3) | `be7034159a5` |
| `amd/ZenDNN-ideep` | public GitHub, a submodule of the PyTorch fork at `third_party/ideep` | `ZenDNN_PyTorch/third_party/ideep` | ideep, embag_harness branch (leg 3) | `c464193` |
| zentorch 2.15.0.0 | PyPI (public wheel, installed with pip) | none | zentorch library (leg 1) | release 2.15.0.0 |
| MLCommons model and dataset | `inference.mlcommons-storage.org` (public) | `public/` | Model and Day 23 data | not versioned |

The two AMD-Zenai repos are the only private ones. Leg 3 needs both. Legs 1 and 2 need only the public repos and PyPI.

Choose one folder and keep everything in it. This guide calls it `$SETUP`.

```bash
export SETUP=$HOME/dlrmv2
mkdir -p $SETUP && cd $SETUP
```

Clone the public plugin repo. It holds the benchmark program.

```bash
git clone https://github.com/amd/ZenDNN-pytorch-plugin.git ZenDNN_PyTorch_Plugin
git -C ZenDNN_PyTorch_Plugin checkout embag_harness
```

Clone the AMD-Zenai PyTorch fork (leg 3 only). Then check out pull request 32 and its ideep submodule at pull request 9.

```bash
git clone https://github.com/amd/ZenDNN-pytorch.git ZenDNN_PyTorch
git -C ZenDNN_PyTorch fetch
git -C ZenDNN_PyTorch checkout embag_harness
git -C ZenDNN_PyTorch submodule update --init --recursive
git -C ZenDNN_PyTorch/third_party/ideep fetch
git -C ZenDNN_PyTorch/third_party/ideep checkout embag_harness
```

Now apply the patch. Run this from `$SETUP`. Copy `dlrmv2_benchmark.patch` into `$SETUP` first.

```bash
cd $SETUP
patch -p1 --dry-run < dlrmv2_benchmark.patch    # check first, it should say "succeeded" for 6 files
patch -p1 < dlrmv2_benchmark.patch
```

The patch changes 6 files:

| File | Why |
|---|---|
| `ZenDNN_PyTorch_Plugin/benchmark/recsys/dlrmv2/main.py` | Makes the zentorch import optional. Pins each instance to its own cores and prints a `BIND` line for it. Leg 2 and leg 3 do not have zentorch. |
| `ZenDNN_PyTorch_Plugin/benchmark/recsys/dlrmv2/model_loader.py` | Same optional import. |
| `ZenDNN_PyTorch_Plugin/benchmark/recsys/dlrmv2/multihot_criteo.py` | Imports `sklearn.metrics` only when it is needed. |
| `ZenDNN_PyTorch/aten/src/ATen/native/EmbeddingBag.cpp` | Turns off a debug `std::cout` print. With it on, the log grows to hundreds of MB and the bf16 result is not valid. |
| `ZenDNN_PyTorch/aten/src/ATen/native/mkldnn/EmbeddingBag.cpp` | Keeps bf16 on the standard PyTorch kernel. The ideep path only handles fp32. Also turns off a debug print. |
| `ZenDNN_PyTorch/third_party/ideep/include/ideep/operators/embag.hpp` | Turns off a debug print in ideep. |

The patch does not change what the model computes or how throughput is measured.

Check it applied. Each command prints a line if it worked.

```bash
patch -p1 -R --dry-run < dlrmv2_benchmark.patch    # "succeeded" for all 6 files means the patch is applied
```

**Important:** do not run `git submodule update` or `git checkout` in `ZenDNN_PyTorch` after the patch. It will refuse or undo the patch. If you need to redo step 2, first undo the patch with `patch -p1 -R < dlrmv2_benchmark.patch`, then redo the checkouts, then apply again.

## 3. Model and data

Two files are large: the model (98 GB) and the dataset (163 GB). They come from MLCommons, which is public. We used the same files.

Download the MLCommons downloader script:

```bash
export MODEL_DIR=$SETUP/public/model
export DATASET_DIR=$SETUP/public/dataset
mkdir -p $MODEL_DIR $DATASET_DIR
curl -fsSL -o $SETUP/mlc-r2-downloader.sh \
  https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh
chmod +x $SETUP/mlc-r2-downloader.sh
```

Download the model (about 105 GB). The `-j 1` option downloads one file at a time.

```bash
bash $SETUP/mlc-r2-downloader.sh -d $MODEL_DIR -j 1 \
  https://inference.mlcommons-storage.org/metadata/dlrm-v2-model-weights.uri
```

Download the dataset (about 163 GB):

```bash
bash $SETUP/mlc-r2-downloader.sh -d $DATASET_DIR -j 1 \
  https://inference.mlcommons-storage.org/metadata/dlrm-v2-preprocessed-dataset.uri
```

If a download stops on one file, run the same command again. It resumes where it stopped.

The benchmark needs one file with a fixed name. Copy the model file to that name if it is not there yet:

```bash
ls $MODEL_DIR
# if dlrm-multihot-pytorch.pt is missing, copy the downloaded .pt or .pytorch file to that name:
cp $MODEL_DIR/<downloaded-file> $MODEL_DIR/dlrm-multihot-pytorch.pt
```

Check the three dataset files. Each one should be listed:

```bash
ls -la $DATASET_DIR/day_23_dense.npy $DATASET_DIR/day_23_labels.npy $DATASET_DIR/day_23_sparse_multi_hot.npz
```

The dataset license is CC BY-NC-SA 4.0 (Criteo AI Lab). Use it only for non-commercial research.

Set the two paths for the runs:

```bash
export MODEL_PATH=$MODEL_DIR
export DATASET_PATH=$DATASET_DIR
export JEMALLOC_LIB=/usr/local/lib/libjemalloc.so
```

## 4. Conda and the envs for legs 1 and 2

Set the conda location. The runs need it, so keep it in your shell.

```bash
export CONDA_ROOT=$HOME/miniforge3
source $CONDA_ROOT/etc/profile.d/conda.sh
```

### Leg 2: `pt-native` (baseline)

```bash
conda create -n pt-native python=3.12 -y
conda activate pt-native
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install scikit-learn
conda install -c conda-forge llvm-openmp=18.1.8 -y
python -c "import torch; print(torch.__version__)"      # 2.15.0+cpu
conda deactivate
```

### Leg 1: `zentorch-dlrm`

This uses the public zentorch release. It is a ready-made package, so there is nothing to compile.

```bash
conda create -n zentorch-dlrm python=3.12 -y
conda activate zentorch-dlrm
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install zentorch==2.15.0.0
python -m pip install scikit-learn
conda install -c conda-forge llvm-openmp=18.1.8 -y
python -c "import zentorch, torch; print(zentorch.__version__, torch.__version__)"   # 2.15.0.0 2.15.0+cpu
conda deactivate
```

Check that the IOMP library is there. The runs preload it:

```bash
ls $CONDA_ROOT/envs/zentorch-dlrm/lib/libiomp5.so
```

## 5. Env for leg 3: `zenpt-pr` (PyTorch build, about one hour)

Build PyTorch from the patched fork. Use the same settings we used: Release, gcc 12, no CUDA, MKLDNN on.

```bash
conda create -n zenpt-pr python=3.12 -y
conda activate zenpt-pr
cd $SETUP/ZenDNN_PyTorch
python -m pip install -r requirements.txt
USE_CUDA=0 USE_MKLDNN=1 BUILD_TEST=0 MAX_JOBS=64 python -m pip install --no-build-isolation -e .
python -m pip install scikit-learn
conda install -c conda-forge llvm-openmp=18.1.8 -y
python -c "import torch; print(torch.__version__)"    # 2.16.0a0+gitbe70341
conda deactivate
cd $SETUP
```

`BUILD_TEST=0` skips PyTorch's own test programs. It does not change the kernels. `MAX_JOBS` is how many compile jobs run at once. Lower it on a shared machine.

The version should be `2.16.0a0+gitbe70341`. The hash after `git` is the commit of pull request 32.

If the build stops with `third_party/<name>/LICENSE did not match any`, a submodule folder is empty. This happens after an interrupted `submodule update`. Run `git -C ZenDNN_PyTorch submodule update --init --recursive --force`, then apply the patch again (undo it first with `patch -p1 -R`).

## 6. Set the run settings

These variables tell the benchmark the machine's layout. The full run uses both sockets:

```bash
export NUM_SOCKETS=2
export CPUS_PER_SOCKET=128        # real cores per socket on your machine
export CPUS_PER_INSTANCE=2        # cores per instance
export CPUS_FOR_LOADGEN=1         # one core kept for the main process
export OUT=$SETUP/results-$(date +%Y%m%d-%H%M%S)
mkdir -p $OUT
```

The number of instances is `(cores per socket - 1) / CPUS_PER_INSTANCE`, summed over the two sockets. With 128 cores and 2 per instance, that is 127 instances.

## 7. Quick test: one instance, one cell

Run one small cell first. It proves that the envs, the model, the data and the patch all work.

Put the function from section 8 into your shell first. Then run:

```bash
export NUM_SOCKETS=1 CPUS_PER_SOCKET=3 CPUS_PER_INSTANCE=2 CPUS_FOR_LOADGEN=1
SAMPLES=200000 WARMUPS=2 OUT=$SETUP/quick run_cell bf16 128 zentorch
```

Then look at the log, `$SETUP/quick/bf16_bs128_zentorch.log`. You should see:
- `INSTANCES 1`
- `BIND instance=0 want=[1, 2]` (the cores you expect)
- `ALL READY`
- `throughput = ... Samples per second`

Each leg loads the 98 GB model first. On a network disk, that took about 13 minutes the first time.

Then run the same test for the other two legs (`inductor` and `zenpt`). Set the variables from section 6 again first, because the quick test changed them.

## 8. The cell function (use it for every run)

Paste this into your shell. It runs one cell: one number format, one batch size, one stack.

```bash
run_cell() {
  local dtype=$1 batch=$2 leg=$3 env_name backend samples log
  case "$leg" in
    zentorch) env_name=zentorch-dlrm; backend=zentorch ;;
    inductor) env_name=pt-native;     backend=inductor ;;
    zenpt)    env_name=zenpt-pr;      backend=inductor ;;
    *) echo "unknown leg $leg" >&2; return 1 ;;
  esac
  case "$dtype:$batch" in
    bf16:128)  samples=66000000 ;;
    bf16:256)  samples=117000000 ;;
    bf16:512 | bf16:1024)  samples=120000000 ;;
    fp32:128)  samples=13200000 ;;
    fp32:256)  samples=19600000 ;;
    fp32:512 | fp32:1024)  samples=22800000 ;;
    *) echo "no sample count for $dtype:$batch" >&2; return 1 ;;
  esac
  samples=${SAMPLES:-$samples}
  WARMUPS=${WARMUPS:-20}
  local envdir=$CONDA_ROOT/envs/$env_name
  local harness=$SETUP/ZenDNN_PyTorch_Plugin/benchmark/recsys/dlrmv2
  log=$OUT/${dtype}_bs${batch}_${leg}.log
  mkdir -p "$OUT"
  echo "[$(date '+%F %T')] start $dtype bs$batch $leg ($env_name, backend=$backend, samples=$samples)"
  (
    cd "$harness"
    exec timeout --signal=TERM --kill-after=60 5400 env -i \
      HOME=$SETUP/.home_$leg SHELL=/usr/bin/bash LANG=C.UTF-8 LC_ALL=C.UTF-8 \
      PATH=$envdir/bin:/usr/bin:/bin \
      CONDA_PREFIX=$envdir CONDA_DEFAULT_ENV=$env_name \
      PYTHONNOUSERSITE=1 PYTHONFAULTHANDLER=1 \
      LD_PRELOAD=$JEMALLOC_LIB:$CONDA_ROOT/envs/zentorch-dlrm/lib/libiomp5.so \
      MALLOC_CONF=oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1 \
      OMP_NUM_THREADS=$CPUS_PER_INSTANCE OMP_WAIT_POLICY=ACTIVE OMP_DYNAMIC=FALSE \
      KMP_BLOCKTIME=1 KMP_TPAUSE=0 \
      KMP_FORKJOIN_BARRIER_PATTERN=dist,dist KMP_PLAIN_BARRIER_PATTERN=dist,dist \
      KMP_REDUCTION_BARRIER_PATTERN=dist,dist \
      KMP_AFFINITY=granularity=fine,compact,1,0 \
      TORCHINDUCTOR_FREEZING=1 TORCHINDUCTOR_CPP_DYNAMIC_THREADS=1 TORCHINDUCTOR_CPP_WRAPPER=1 \
      TORCHINDUCTOR_CACHE_DIR=$SETUP/.inductor_cache_$leg \
      ZENDNN_WEIGHT_CACHE_CAPACITY=1024 ZENDNNL_MATMUL_ALGO=1 \
      NUM_SOCKETS=$NUM_SOCKETS CPUS_PER_SOCKET=$CPUS_PER_SOCKET \
      CPUS_PER_INSTANCE=$CPUS_PER_INSTANCE CPUS_FOR_LOADGEN=$CPUS_FOR_LOADGEN \
      $envdir/bin/python -u main.py \
        --dataset_path "$DATASET_PATH" \
        --model_path "$MODEL_PATH" \
        --model "$dtype" \
        --backend "$backend" \
        --batch_size "$batch" \
        --sample_count "$samples" \
        --num_warmups "$WARMUPS"
  ) > "$log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] done  $dtype bs$batch $leg  rc=$rc  $(sed -n 's/^throughput = \(.*\) Samples per second.*/samples\/s=\1/p' "$log" | tail -1)"
  # stop any instance left over from this cell before the next one starts
  pkill -KILL -f "^$envdir/bin/python" 2>/dev/null || true
  sleep 5
}
```

Run it like this. Each call writes one log file in `$OUT`:

```bash
run_cell bf16 128 zentorch
run_cell bf16 128 inductor
run_cell bf16 128 zenpt
```

The `SAMPLES` variable overrides the sample count for every cell. Set it when you want a shorter or longer run.

## 9. The full run

With the settings from section 6 (2 sockets, 127 instances), run the 24 cells: 2 formats × 4 batch sizes × 3 stacks. Each cell takes about 10 minutes, so plan for about 4 hours. If you will log out, run it with `setsid nohup`:

Start the run in the background. It keeps going after you log out. The command copies the `run_cell` function into the new process:

```bash
setsid nohup bash -c "$(declare -f run_cell)
for dtype in bf16 fp32; do
  for batch in 128 256 512 1024; do
    for leg in zentorch inductor zenpt; do
      run_cell \$dtype \$batch \$leg
    done
  done
done" > $OUT/run_all.out 2>&1 &
```

Leg 3 only: skip it by removing `zenpt` from the loop.

Set `OUT` before you start. The results and logs all go in that folder.

## 10. One instance on 1, 2, 4 and 8 cores

For these runs, one process uses the cores and the rest of the machine stays idle. The change is small: set `CPUS_PER_SOCKET` to `n+1`, and `CPUS_PER_INSTANCE` to `n`.

```bash
for n in 1 2 4 8; do
  export NUM_SOCKETS=1 CPUS_PER_SOCKET=$((n+1)) CPUS_PER_INSTANCE=$n CPUS_FOR_LOADGEN=1
  SAMPLES=<count> run_cell bf16 128 zentorch
done
```

`CPUS_PER_SOCKET` is `n+1` because one extra core is kept for the main process. The script sets `OMP_NUM_THREADS` to `n` for you.

Choose `SAMPLES` for each `n`. Run a small cell first, read its throughput, then set `SAMPLES` to the throughput times 60. That gives a timed window of about one minute.

## 11. Reading the results

Each cell writes `<dtype>_bs<batch>_<leg>.log` in `$OUT`. The result line looks like this:

```
throughput = 24804.2 Samples per second
```

The number is `queries × batch ÷ time`. The timer starts at `ALL READY`, after the warm-up, and stops when every instance has finished. Compare legs only at the same format, batch size and layout.

Before you trust a log, check:
- `INSTANCES` matches what you expect (127 for the full run, 1 for a single-instance run).
- Each `BIND instance=… want=[a, b]` line lists the cores you expect.
- The log is not hundreds of MB. A huge log means debug printing is on, so the patch was not applied.

To list all results at once:

```bash
grep -H "throughput = " $OUT/*.log
```

## 12. What is set for every run

The `run_cell` function starts each cell with a clean environment (`env -i`). It sets these values for you:

- OpenMP: `OMP_NUM_THREADS=$CPUS_PER_INSTANCE`, `OMP_WAIT_POLICY=ACTIVE`, `OMP_DYNAMIC=FALSE`.
- Intel OpenMP: `KMP_BLOCKTIME=1`, `KMP_TPAUSE=0`, barrier patterns `dist,dist`, and `KMP_AFFINITY=granularity=fine,compact,1,0`.
- Memory: `LD_PRELOAD` loads the system jemalloc and libiomp5. `MALLOC_CONF` sets the allocator options.
- Inductor: `TORCHINDUCTOR_FREEZING=1`, `TORCHINDUCTOR_CPP_DYNAMIC_THREADS=1`, `TORCHINDUCTOR_CPP_WRAPPER=1`.
- ZenDNN: `ZENDNN_WEIGHT_CACHE_CAPACITY=1024`, `ZENDNNL_MATMUL_ALGO=1`.

## 13. If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `libjemalloc.so` missing | Install jemalloc with your system package manager, or set `JEMALLOC_LIB` to its path. |
| Crash in the zentorch bf16 linear layer | You are using the conda jemalloc. Use the system one. |
| `ModuleNotFoundError: zentorch` in `pt-native` or `zenpt-pr` | Expected. The patch makes the import optional. Check that the patch was applied (section 2). |
| More instances than expected | `CPUS_PER_SOCKET` or `NUM_SOCKETS` is wrong for your run. |
| Patch says `previously applied` or `does not apply` | Undo it with `patch -p1 -R < dlrmv2_benchmark.patch` and apply again. If it still fails, the repo has moved. Use the commits in section 2. |
| zenpt build: `LICENSE did not match any` | A submodule folder is empty. See section 5. |
| zenpt result very low and the log is huge | The debug-print fixes were not applied. Check section 2. |
| Model download stops on one file | Run the same download command again. It resumes. |
| The `pkill` line stops more than you expect | It only stops processes started by `$envdir/bin/python`. Check with `ps` before you run the cells. |

## 14. What we measured and what is still open

Earlier full runs (127 instances, bf16 and fp32, batch sizes 128 to 1024) were done on our machine (2 sockets, 128 cores each) with the older setup. This guide has not yet been run end to end for all 24 cells. The numbers depend on the machine and its load, so compare only inside one run.

Open items you should know about before you publish numbers:
- The zenpt fp32 throughput stayed near 25,000 samples per second at every batch size. We have not explained this.
- The `bind_ok` column in the old summary file reads `0/127` for the zentorch and zenpt legs even when pinning is correct. Use the `BIND` lines to check pinning.
- Our earlier 127-instance zentorch numbers used a zentorch built from source. The public 2.15.0.0 wheel may give slightly different numbers. Re-run leg 1 before you compare with old results.
- The zenpt leg uses the AMD-Zenai fork and ideep, which are not public.
