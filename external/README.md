# Third-party code

THEMIS builds against the three projects below. Each is copied in at a fixed
commit, as ordinary files, so that a source archive of this repository is
complete. Each keeps its upstream licence; the licence files are in the
directories.

| Directory | Upstream | Base | Changes | Licence |
|---|---|---|---|---|
| `SEAL/` | [microsoft/SEAL](https://github.com/microsoft/SEAL) | release 4.1.2 | 4 commits: trace hooks in the evaluator and in the NTT and RNS routines, which report intermediate values to the THEMIS runtime. Fork commit `3f6a5c2`. | MIT |
| `v-lattigo/` | [tuneinsight/lattigo](https://github.com/tuneinsight/lattigo) v6 | commit `5dbffbd` | 4 commits: the same trace hooks for key switching, the CKKS evaluator, linear transformations and bootstrapping. Fork commit `7eaa9b3`. | Apache-2.0 |
| `lattice-zksnark/` | [lattice-based-zkSNARKs/lattice-zksnark](https://github.com/lattice-based-zkSNARKs/lattice-zksnark), the implementation of the lattice zk-SNARK of Ishai, Su and Wu (CCS 2021) | commit `48cb4cd` | 10 commits: GPU proving and key generation (`lwe/snark/*.cu`, `qap_gpu.hpp`) and supporting changes to the SNARK and container headers. Fork commit `e3beaa2`, with one comment removed from `lwe/snark/proof.cu`. | MIT |

`SEAL/` is the instrumented library that THEMIS compiles into its runtime. The
top-level build also needs a regular SEAL 4.1 installation (`SEAL_ROOT`); see
the main README.

## libsnark and its dependencies

`lattice-zksnark/depends/libsnark` is
[lattice-based-zkSNARKs/libsnark](https://github.com/lattice-based-zkSNARKs/libsnark)
at commit `297eb20`, unmodified, together with the dependencies that commit
records as submodules, also unmodified:

| Path under `lattice-zksnark/depends/libsnark/depends/` | Upstream | Commit | Licence |
|---|---|---|---|
| `ate-pairing` | [herumi/ate-pairing](https://github.com/herumi/ate-pairing) | `e698901` | BSD-3-Clause |
| `gtest` | [google/googletest](https://github.com/google/googletest) | `3a4cf1a` | BSD-3-Clause |
| `libff` | [scipr-lab/libff](https://github.com/scipr-lab/libff) | `176f3f4` | MIT |
| `libfqfft` | [lattice-based-zkSNARKs/libfqfft](https://github.com/lattice-based-zkSNARKs/libfqfft) | `2c55af5` | MIT |
| `libsnark-supercop` | [mbbarbosa/libsnark-supercop](https://github.com/mbbarbosa/libsnark-supercop) | `b04a0ea` | see its `README.md` |
| `xbyak` | [herumi/xbyak](https://github.com/herumi/xbyak) | `f0a8f7f` | BSD-3-Clause |

libsnark itself is MIT-licensed. `libff` and `libfqfft` carry their own nested
copies of some of these dependencies, as upstream records them.
