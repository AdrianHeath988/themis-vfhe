# THEMIS

> **Please read before contacting us.** This code is released as is and is not
> maintained. If you find a soundness hole, or any other bug that breaks the
> security of the scheme, please tell us: apheath@cs.stonybrook.edu. We cannot
> respond to feature requests, to questions about other platforms, toolchains
> or library versions, or to bugs that do not affect the security of the scheme.

THEMIS is a compiler and runtime that makes RNS-CKKS homomorphic computations
verifiable with zk-SNARKs. This repository is the research artifact for the paper

> **THEMIS: Bringing Verifiability to RNS-CKKS Homomorphic Encryption**
>
> Adrian Heath¹, Amogh Dadhich¹, Seonyoung Cheon², Hanjun Kim², Yongwoo Lee³, Dongyoon Lee¹
> (¹Stony Brook University, ²Yonsei University, ³DGIST)
>
> USENIX Security 2027

It contains the compiler, the GPU proving runtime, the independent verifier, the
instrumented FHE libraries, and the scripts that produce every measured table and
figure in the paper.

**Status.** This is a research prototype, released as it was when the paper's
numbers were measured. It is not production software: the bootstrapping
experiment runs below standard security, and the client-side key-retirement
rule the paper requires (§5.3.3) is not implemented.


## What is here

| Path | Contents |
|---|---|
| `lib/`, `include/` | The compiler (MLIR dialects `Earth`, `CKKS`, `vFHE` and their passes) and the runtime: FHE backends, board generators, proof scheduler. |
| `python/` | The `hecate` front end (programs are traced from Python) and the `poly` model definitions. |
| `tools/` | `vfhe_prove_tool`, the verifier, the prime-catalog generator and its spec, unit tests, and helper scripts. |
| `examples/benchmarks/`, `examples/tests/` | One tracing program and one run driver per workload. |
| `examples/data/` | LeNet-5 weights (trained on MNIST), ResNet-20 weights, the Harris test image. |
| `reproductions/` | One script per experiment, a walkthrough (`.txt`) for the proving experiments, and the scripts that turn logs into the paper's numbers. |
| `external/` | Third-party code THEMIS builds against, copied in at fixed commits. See [`external/README.md`](external/README.md). |

THEMIS extends the [HECATE](https://github.com/corelab-src/hecate-compiler)
FHE compiler; names such as `hecate-opt`, `HECATE_*` and the `hecate` Python
package come from it. HECATE's other benchmark programs are still in
`examples/`, but they are not part of the paper's evaluation and their model
weights are not included.


## Requirements

**Hardware.** The paper's numbers were measured on one server with eight NVIDIA
L40S GPUs (48 GB each), 128 CPU cores, 1 TiB of RAM and two 7 TiB NVMe drives.
Fewer GPUs work, but host memory (up to about 860 GB while proving at
N = 2^14) and disk (see the [table below](#reproducing-the-paper)) do not
shrink with them.

The scripts start one prover server per GPU (`HECATE_PROVE_GPUS=8` on their
key-generation and prove commands). **On a machine with fewer GPUs, change that
number in the script first.** Otherwise the proofs scheduled on the missing
devices are not produced and the verifier rejects the run.

**Software.** Versions in parentheses are the ones the paper was measured with.

| Need | Why |
|---|---|
| MLIR 17 and clang 17 with its OpenMP runtime, `libomp` (17.0.6) | MLIR 18 removed an interface the CKKS dialect uses. `lib/Runtime` passes `-fopenmp=libomp`, which gcc rejects, so the C++ compiler must be clang. Both come from `llvm-project` at `llvmorg-17.0.6`. |
| g++ (13.4) | Host compiler for `nvcc`. clang does not work in this role with CUDA 12.4 on recent glibc. |
| CUDA toolkit (12.4) | The prover. |
| Go ≥ 1.25 (1.25.6) | The Lattigo backend; `lib/Runtime/lattigo/go.mod` requires it. |
| Python 3.10 or 3.11 (3.11) | `requirements.txt` pins `torch==2.0.1`, which has no wheels for later versions. |
| Microsoft SEAL 4.1 (4.1.2), installed | Found through `SEAL_ROOT`. This is separate from the instrumented copy in `external/SEAL`. |
| CMake (3.27), Ninja | Both are installed into the Python environment below: `requirements.txt` pins `cmake==3.27.1`. |
| gmp, gmpxx, OpenSSL (libcrypto), Boost (program_options, container), pkg-config | Development packages. |
| `libprocps` | The configure step looks for it, but nothing from it is used. Distributions after Ubuntu 22.04 no longer ship it; [an empty library is enough](#if-the-distribution-has-no-libprocps). |

Measured on Ubuntu 26.04 (glibc 2.43), NVIDIA driver 580. The security
estimates additionally need [SageMath](https://www.sagemath.org/) and a clone
of the [lattice estimator](https://github.com/malb/lattice-estimator).


## Build

Set the four paths for your machine, then run the rest as written. Every later
step assumes this environment is still live, so it is convenient to keep it in a
file and `source` it.

```sh
export HECATE=/path/to/this/repository
export CLANG17=/path/to/llvm-17           # contains bin/clang, bin/clang++
export MLIR_INSTALL=/path/to/mlir-17      # contains bin/mlir-tblgen, lib/cmake/mlir
export SEAL_INSTALL=/path/to/seal         # contains lib/cmake/SEAL-4.1
# python3.11, go, cmake and nvcc must be on PATH.

cd $HECATE
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt ninja
source config.sh
bash install.sh

# After config.sh, which sets CC and CXX itself.
export CC=$CLANG17/bin/clang CXX=$CLANG17/bin/clang++
export CUDAHOSTCXX=$(command -v g++)      # not clang
export PATH=$MLIR_INSTALL/bin:$PATH
export TMPDIR=$HOME/.hevm/tmp && mkdir -p "$TMPDIR"
```

`mlir-tblgen` must come from the same MLIR 17 as the headers; the `PATH` line
guarantees that. `TMPDIR` must not be on tmpfs: the runtime spills traces there
that reach hundreds of gigabytes, and removes them only on a clean exit. After
an interrupted run, delete leftover `$TMPDIR/vfhe_*.bin` files.

**If gmp, OpenSSL or Boost are not in a system prefix**, point `SYSROOT` at the
prefix that holds them and export the search paths. Leave all of this out when
they are installed normally.

```sh
export SYSROOT=/path/to/prefix            # holds usr/include and usr/lib/<arch>
A=x86_64-linux-gnu
export PKG_CONFIG_PATH=$SYSROOT/usr/lib/$A/pkgconfig:$SYSROOT/usr/share/pkgconfig
export CPATH=$SYSROOT/usr/include/$A:$SYSROOT/usr/include
export LIBRARY_PATH=$SYSROOT/usr/lib/$A
export LD_LIBRARY_PATH=$SYSROOT/usr/lib/$A:$LD_LIBRARY_PATH
```

Both build steps read `SYSROOT`. If a library cannot be found, the configure of
step 2 names it and the directories it searched.

#### If the distribution has no libprocps

Nothing from `libprocps` is used, but the top-level configure requires the
library to exist. An empty one, placed where `SYSROOT` is searched, is enough
(the paper's machine uses this):

```sh
mkdir -p $SYSROOT/usr/lib/x86_64-linux-gnu
echo 'void themis_procps_stub(void) {}' | cc -shared -fPIC -x c \
  -o $SYSROOT/usr/lib/x86_64-linux-gnu/libprocps.so -
```

If everything else is installed normally, `SYSROOT` can be a new directory that
holds only this file, and the other exports above are not needed.

### 1. The prover library

```sh
cmake -S external/lattice-zksnark -B external/lattice-zksnark/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DWITH_PROCPS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  ${SYSROOT:+-DCMAKE_PREFIX_PATH=$SYSROOT/usr} \
  ${SYSROOT:+-DCMAKE_LIBRARY_PATH=$SYSROOT/usr/lib/x86_64-linux-gnu} \
  ${SYSROOT:+"-DCMAKE_INCLUDE_PATH=$SYSROOT/usr/include/x86_64-linux-gnu;$SYSROOT/usr/include"}
cmake --build external/lattice-zksnark/build -j $(nproc)
```

- `CMAKE_CUDA_ARCHITECTURES` must match your GPUs; 89 is the L40S.
- If CUDA comes from distribution packages that put the headers in
  `/usr/include` (Ubuntu's `nvidia-cuda-toolkit`), add
  `-DCUDAToolkit_INCLUDE_DIR=/usr/include`.
- `CMAKE_POSITION_INDEPENDENT_CODE=ON` is required; without it the runtime fails
  to link and `vfhe_prove_tool` is silently skipped.
- **This build ends with an error and exit status 2** on the target
  `test_qap_gpu`, which includes a THEMIS header this standalone build cannot
  see. The libraries are complete by then: check that `liblwe_interface.a`,
  `libsnark.a`, `libff.a` and `libzm.a` exist
  (`find external/lattice-zksnark/build -name '*.a'`).

### 2. THEMIS

```sh
cmake -S . -B build -GNinja \
  -DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX \
  -DCMAKE_CXX_FLAGS="-include cstdint" \
  -DMLIR_ROOT=$MLIR_INSTALL -DSEAL_ROOT=$SEAL_INSTALL \
  ${SYSROOT:+-DVFHE_SYSROOT=$SYSROOT}
(cd build && ninja)
export LD_LIBRARY_PATH=$HECATE/build/lib:$LD_LIBRARY_PATH
```

The build takes about 30 minutes. All five of these must exist before
continuing:

```
build/bin/hecate-opt   build/bin/verify   build/bin/vfhe_prove_tool
build/lib/libLATTIGO_HEVM.so   build/lib/libSEAL_HEVM.so
```


## Quick start: the two-layer network

The smallest experiment proves and verifies the two-layer neural network of
Atapoor et al. at N = 2^13. It takes about 40 minutes on eight GPUs (30 of them
a rebuild for the parameter set) and needs 200 GB of free disk.

```sh
bash reproductions/atapoor.sh
```

The script prints one line per step and a summary, keeps the full log in
`results/repro_atapoor_<timestamp>/`, and exits 0 only if the independent
verifier accepts. The paper's run gave:

```
caps          [3,5]
proofs        114 PASS / 0 FAIL
CRS           45 keys used, 167.6 GB, 558 s
prove         64.8 s
verify        3.41 s (8 threads), 3.29 s (128 threads)
stage 7       verify: ACCEPT
```

[`reproductions/atapoor.txt`](reproductions/atapoor.txt) walks through the same
run one command at a time: choosing the modulus chain, tracing and compiling the
program, generating keys, proving, and verifying.

The prover never checks its own proofs. The verification keys (`*.vk`) hold the
secret that would let their owner forge proofs, so in a deployment they stay
with the client and only `*.crs` and `*.crs.meta` go to the proving host.


## Reproducing the paper

Run every script from the repository root with the build environment live. Each
writes to `results/<name>_<timestamp>/` and prints a summary; the values the
paper's runs gave are in the `.txt` file of the same name where there is one,
and [below](#expected-results) otherwise. Times are wall time on the machine
above and include a rebuild of about 30 minutes whenever the parameter set
changes. "Free disk" is what the script's own check asks for before it starts,
or the size its key store reaches where that is larger.

| Paper | Command | Free disk | Time |
|---|---|---|---|
| Tables 4, 5: 2-layer NN | `bash reproductions/atapoor.sh` | 200 GB | 40 min |
| Tables 4, 5: LR inference (also Table 9) | `bash reproductions/LRInference.sh` | 4.5 TB | 2 h |
| Tables 4, 5: LR training | `bash reproductions/LRTraining.sh` | 6.3 TB | 2.5 h |
| Tables 4, 5: Sobel filter | `bash reproductions/SobelFilter.sh` | 4.5 TB | 1.6 h |
| Tables 4, 5: Harris corner | `bash reproductions/HarrisCorner.sh` | 5.2 TB | 2.5 h |
| Tables 4, 5: LeNet-5 | `bash reproductions/LeNet5.sh` | 10 TB | 4.1 h |
| §8.2: where proving time goes | `bash reproductions/io_profile.sh` (the six workloads again, profiled) | 10 TB | 10 h |
| §8.3 and Table 7: RLWE security; SNARK security in §5.3.3 | see [below](#security-estimates) | none | 1 h |
| Table 6: precision | `bash reproductions/precision.sh` (no proofs; two rebuilds) | 1 GB | 1.2 h |
| §8.3: LeNet-5 accuracy; LeNet-5 row of Table 6 | `bash reproductions/lenet_accuracy.sh` (no proofs; one rebuild) | 1 GB | 1.5 h |
| Figure 6: compiler ablation | `WORKLOAD=lenet5 bash reproductions/compiler_ablation.sh` | LeNet-5 store plus 1 TB | 6.3 h |
| §8.4: grouping on Harris | `WORKLOAD=harris ARMS="full nogroup" bash reproductions/compiler_ablation.sh` | 6 TB | 3 h |
| Figure 7: runtime ablation | `WORKLOAD=lenet5 bash reproductions/runtime_ablation.sh` | LeNet-5 store | 4.2 h |
| Figure 8: GPU scaling | `bash reproductions/gpu_ablation.sh` | LeNet-5 store | 11 h |
| Table 7: bootstrap | `WIPE=1 bash reproductions/bootstrap.sh`, then `python3 reproductions/bootstrap_breakdown.py build/verify_gate_13q3d32 <prove seconds>` | 13.2 TB under `build/` | 22 h |
| Table 7: the plain FHE bootstrap | `bash reproductions/plain_bootstrap.sh` | none | 1 min |
| Table 8: Atapoor et al., k0 = 5 | same run as the 2-layer NN row | | |
| Table 8: Atapoor et al., k0 = 100 | `bash reproductions/atapoor_k100.sh` | 230 GB | 40 min |
| Table 10: Cascudo et al. | `bash reproductions/cascudo_table.sh` (four runs of `cascudo.sh`: 8 GPUs and 1 GPU, each plain and profiled) | 200 GB | 1.5 h |
| §9: ResNet-20 projection | `bash reproductions/resnet20_plans.sh` (compiles ResNet-20 at N = 2^16, proves nothing) | 4 GB | 10 min |

`bash reproductions/run-all.sh` runs the six rows, the bootstrap and the
ablations one after another, deleting the key stores before each, and collects
their summaries. `DRY_RUN=1` prints what it would run.

### Things to know before running

- **Key stores.** Each experiment writes its proving keys to
  `~/.hevm/vfhe-crs-plan-<name>` and refuses to start if that directory exists;
  add `WIPE=1` to delete it first. Nothing deletes a store at the end of a run,
  so remove them yourself to free the disk. Exceptions: the three LeNet-5
  ablations reuse the store `LeNet5.sh` leaves behind; the bootstrap keeps its
  keys under `build/verify_gate_13q3d32`; `io_profile.sh` uses stores of its
  own and deletes each when its workload has finished; `cascudo_table.sh`
  deletes and rebuilds the Cascudo store.
- **Scripts that prove nothing.** `precision.sh`, `lenet_accuracy.sh`,
  `plain_bootstrap.sh` and `resnet20_plans.sh` need no GPU and no key store,
  and leave `examples/` and `~/.hevm/LATTIGO` alone.
- **Most scripts switch the modulus chain.** Each rewrites the `active:` block of
  `tools/prime_catalog.spec.yaml`, regenerates `profiled_LATTIGO_CPU.json`,
  `profiled_SEAL_CPU.json` and the prime catalog, and rebuilds, so these
  tracked files show as modified after a run. `plain_bootstrap.sh`,
  `resnet20_plans.sh` and the security scripts do not.
- **Cached FHE context.** The runtime caches an FHE context in `~/.hevm/LATTIGO`
  and regenerates it only when the directory is absent. The scripts move it
  aside before each run; when following a walkthrough by hand, do the same
  whenever the ring degree or the chain changes.
- **Output.** The scripts time the verifier at 8 and at 128 threads; the paper
  reports the 8-thread time. Summaries carry no table numbers: a row script
  prints a `compiler` block (Table 4) and a `runtime` block (Table 5).
- **Batch drivers.** `overnight.sh`, `used_vk_watch.sh` and the
  `camera_ready_*.sh` scripts are the drivers that produced the paper's final
  numbers, kept as a record of how each was obtained (the order is in the
  header of `camera_ready_reruns.sh`). They read the build environment from
  `~/hecate-env.sh`, and `overnight.sh` expects the repository at
  `~/v-hecate-compiler`; create both, or edit the top of the script.

### LeNet-5 weights

The paper's LeNet-5 is a reduced variant (one convolution block, x² activation,
one linear layer) trained on MNIST. `examples/data/leNet5sq8_square_avgpool_model`
holds the trained weights: the seed-1 checkpoint of `tools/train_lenet_mnist.py`
(98.42 % test accuracy), also kept as
`leNet5sq8_square_avgpool_trained_seed1_model`. The weights decide the proof
plan, so a retrained model gives different proof and key counts.

### Security estimates

All three scripts need SageMath and `LATTICE_ESTIMATOR` pointing at a clone of
the lattice estimator.

```sh
sage -python reproductions/chain_security.sage.py       # §8.3: leveled chains; also the unconstrained and ResNet-20 chains
sage -python reproductions/lwe_security.sage.py         # Table 7: bootstrap key sets
sage -python reproductions/snark_lwe_security.sage.py   # SNARK encryption, §5.3.3
```

`chain_security.sage.py` takes row numbers as arguments to run a subset; its
four N = 2^16 rows take about 15 minutes each. `lwe_security.sage.py` reads the
prime catalog of the bootstrap chain, so run it after `bootstrap.sh` (which runs
it itself as its last step when `sage` is on `PATH`) and before another
experiment switches the chain.

### Precision and accuracy (Table 6 and §8.3)

`precision.sh` runs each workload three ways without proving anything, on the
tests' random inputs: as compiled for THEMIS, as plain CKKS on the same chain,
and as plain CKKS on an unconstrained chain (N = 2^14, eight 60-bit primes,
scale 2^50). It then computes the bound B with `tools/ckks_error_bound.py`.

`lenet_accuracy.sh` trains three LeNet-5 architectures in plaintext (three
seeds each; §8.3 reports the original network and the evaluated model), then
runs the MNIST test set through the trained reduced model under plain CKKS,
under THEMIS (the first 800 images by default) and on the unconstrained chain,
scoring accuracy and error against the plaintext model. The LeNet-5 row of
Table 6 comes from this script. `IMAGES`, `THEMIS_IMAGES` and `SHARDS` shrink
the run; `TRAIN=0` skips training.

### What has no script

The two throughputs of the cost model in §5.3.1 (2.29 and 0.63 GB/s) are
calibration constants set in `tools/prime_catalog.spec.yaml`. They were
measured by hand during development and no script re-measures them. The load
rate the released code reaches is the `GB/s` column that `io_profile.sh`
prints (2.2 to 3.7 GB/s in the paper's runs).

### Expected results

Each `.txt` in `reproductions/` ends with the summary of the run the paper
reports. Key counts and sizes in the paper count only keys that some proof
loads; the store on disk is larger. Repeats of the LeNet-5 run varied by up to
2.4 % in proving time and 9 % in verification time.

The scripts without a walkthrough gave:

| Script | Result |
|---|---|
| `chain_security.sage.py` | 206.9, 126.9 and 101.6 bits for the three chains at N = 2^13 and 2^14; 127.9, 125.1, 127.4 and 124.5 bits for the four ResNet-20 rows |
| `precision.sh` | the columns of Table 6; errors vary by a few percent between runs |
| `lenet_accuracy.sh` | plaintext accuracy 99.28 % (SiLU LeNet-5) and 98.41 % (the evaluated model), mean of three seeds; encrypted accuracy 98.42 % on both chains; rms error 3.8 × 10⁻⁴ (plain CKKS and THEMIS) and 1.6 × 10⁻¹⁰ (unconstrained) |
| `io_profile.sh` | the ranges of §8.2: proof arithmetic 45 to 69 % of GPU time, witness generation 11 to 20 %, key reads 9 to 25 % at 2.2 to 3.7 GB/s, CUDA copies 2 to 3 %, memory-controller utilization 4 to 34 % |
| `plain_bootstrap.sh` | 2.6 s, the mean of 20 runs; the median was 2.4 s and single runs fell between 2.3 and 3.4 s |
| `atapoor_k100.sh` | caps [3,5], 45 keys, 222.4 GB, prove 79.2 s, verify 6.94 s at 8 threads |
| `cascudo_table.sh` | prove 51.1 s on eight GPUs and 218.3 s on one; verify 4.31 s at 8 threads (16.7 s on one thread, 3.1 s on 48); comparable part 98.6 s |
| `resnet20_plans.sh` | 20, 10, 3 and 3 bootstraps for the four configurations; estimates of 160, 94, 68 and 72 days (§9 reports the first configuration) |


## Citation

```bibtex
@inproceedings{themis,
  title     = {{THEMIS}: Bringing Verifiability to {RNS-CKKS} Homomorphic Encryption},
  author    = {Heath, Adrian and Dadhich, Amogh and Cheon, Seonyoung and Kim, Hanjun and Lee, Yongwoo and Lee, Dongyoon},
  booktitle = {36th USENIX Security Symposium (USENIX Security 27)},
  year      = {2027}
}
```


## Licence and credits

THEMIS is released under the MIT licence (see `LICENSE`), as is the HECATE
compiler it extends. The code under `external/` keeps the licence of its
upstream project; see [`external/README.md`](external/README.md).
`include/nlohmann/json.hpp` is the JSON for Modern C++ library (MIT).
