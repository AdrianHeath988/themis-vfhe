# vfhe_prover_pool: the shared, backend-independent streaming GPU prover pool
# (lib/Runtime/ProverPool.cpp + include/vfhe/ProverPool.h). Links ONLY pthread —
# no libsnark/CUDA/SEAL/Lattigo — because it merely fork/execs vfhe_prove_tool. Both
# the SEAL C++ runtime (linked directly) and the Lattigo Go cgo lib (via the C ABI
# in ProverPoolC.h) drive this one implementation. PIC is required: it is linked
# into shared objects (SEAL_HEVM.so and, statically, libLATTIGO_HEVM.so).
add_library(vfhe_prover_pool STATIC ProverPool.cpp)
target_include_directories(vfhe_prover_pool PUBLIC ${CMAKE_SOURCE_DIR}/include)
set_target_properties(vfhe_prover_pool PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vfhe_prover_pool PUBLIC pthread)

# vfhe_proof_scheduler: the runtime proof scheduler (crs_id -> CrsKeySlot map + the
# two-event loop + admit/drain/evict rules) and PipeServicer (spawns the persistent
# `vfhe_prove_tool --server` processes and owns their command/reply pipes). Like the
# pool it links ONLY pthread — it fork/execs the servers and never touches libsnark.
add_library(vfhe_proof_scheduler STATIC ProofScheduler.cpp)
target_include_directories(vfhe_proof_scheduler PUBLIC ${CMAKE_SOURCE_DIR}/include)
set_target_properties(vfhe_proof_scheduler PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(vfhe_proof_scheduler PUBLIC pthread)

# proof_scheduler_test: deterministic mock-driven logic test (no GPUs/proofs) for the
# scheduler's drain/admit/evict decisions.
add_executable(proof_scheduler_test ${CMAKE_SOURCE_DIR}/tools/proof_scheduler_test.cpp)
target_link_libraries(proof_scheduler_test PRIVATE vfhe_proof_scheduler)

# crs_id_test: the topology_key -> crs_id derivation. Guards the pre-existing
# crs_ids byte-for-byte (a crs_id is a filename stem; changing one orphans the
# key on disk) and checks every bootstrap family now resolves rather than
# falling through to the runtime FNV cache as an `unplanned_` op. Header-only.
add_executable(crs_id_test ${CMAKE_SOURCE_DIR}/tools/crs_id_test.cpp)
target_include_directories(crs_id_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# chain_grammar_test: ChainVerifier's port-name grammar. Every port in the system
# resolves through parse_port/net_of, so this pins that the existing names map to
# the nets they always did, and that the split key-switch's per-digit sub-index
# separates partials that would otherwise collapse onto one net. Header-only.
add_executable(chain_grammar_test ${CMAKE_SOURCE_DIR}/tools/chain_grammar_test.cpp)
target_include_directories(chain_grammar_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# chain_edge_limb_test: which limbs of a declared edge the chain walk may expect a
# hand-off on. limb_count comes from a STATIC limb-count model that can over-name,
# and counting those limbs as `unobserved` is a false REJECT (measured: zkopenfhe,
# 402/406 matched, 4 unobserved, nothing missing). Pins that over-named limbs are
# excluded via the PLAN while a planned-but-unwitnessed limb still fails.
add_executable(chain_edge_limb_test ${CMAKE_SOURCE_DIR}/tools/chain_edge_limb_test.cpp)
target_include_directories(chain_edge_limb_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# chain_stmt_check: the COMPOSITION half of verification (ChainVerifier over every
# port, against the probe's declared edges) run over the proof-less statements a
# CHAIN_ONLY sweep writes with HECATE_CHAIN_STMT_DIR -- a keyless wiring check of a
# whole capture, reported per dump family. Header-only.
add_executable(chain_stmt_check ${CMAKE_SOURCE_DIR}/tools/chain_stmt_check.cpp)
target_include_directories(chain_stmt_check PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(chain_stmt_check PRIVATE ${CMAKE_DL_LIBS})

# verifier_binding_test: the independent verifier's binding rules (VerifierPlan.h,
# ChainVerifier) with no SNARK stack -- plan binding by (op, limb, part) with the
# planned key/field/mod_count, the P-factor and drop boards as required entries,
# the recomputed split key-switch automorphism (against Lattigo's own values),
# records against bound nets, distinct-field cross-prime ties, canonical statements
# and write-once public constants. Header-only.
add_executable(verifier_binding_test ${CMAKE_SOURCE_DIR}/tools/verifier_binding_test.cpp)
target_include_directories(verifier_binding_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# sha256_test: vfhe/Sha256.h against the published SHA-256 vectors, AND
# digest_values against the fixed vectors expect_gen.go reproduces. A wrong hash
# still yields 32 consistent bytes that every proof agrees on, so nothing in a run
# would notice; a Go/C++ drift instead makes every evk endpoint report MISMATCH,
# which reads like a substituted key. Header-only.
add_executable(sha256_test ${CMAKE_SOURCE_DIR}/tools/sha256_test.cpp)
target_include_directories(sha256_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# seal_evk_index_test: do SEAL's CLIENT and PROVER address the same evaluation-key
# slice? The client digests key_vector[J].data(k) at limb `net_limb` (SEAL_HEVM
# expect_evk) while the traced key-switch copies it at factor `f`
# (evaluator.cpp switch_key_traced_inplace). Those are two independent derivations,
# and a divergence surfaces as [MISMATCH] "server's value differs from yours" --
# indistinguishable from the substituted key the pin exists to catch. The Lattigo
# backend hit exactly that, and its probe is what proved the derivations agreed and
# sent the hunt to provenance instead. Sweeps every chain length rather than one
# operating point, because the Lattigo probe first ran at MaxLevel only, passed, and
# said nothing about the level where the fault lived. Header-only.
add_executable(seal_evk_index_test ${CMAKE_SOURCE_DIR}/tools/seal_evk_index_test.cpp)
target_include_directories(seal_evk_index_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# expect_file_test: the binary endpoint-expectation format. It is a CROSS-LANGUAGE
# contract -- written by the Lattigo plan probe (expect_gen.go), read by
# vfhe_verify_tool --expect -- and a layout drift surfaces only as a verify run
# where every constant is [UNKNOWN] and every endpoint [UNPINNED], which reads
# like a program mismatch rather than a byte-order slip. Header-only.
add_executable(expect_file_test ${CMAKE_SOURCE_DIR}/tools/expect_file_test.cpp)
target_include_directories(expect_file_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# statement_codec_test: vfhe/StatementCodec.h and the ProofArtifact round trip. The
# statement is the payload -- 16 bytes an element for values that were single bits --
# and v2 encodes it per block instead. What must hold is that decoding is EXACT: the
# primary input verify() reads and the port digests nets are compared by are both
# derived from the decoded vector, so a codec that drops one element does not report a
# codec bug, it reports failed proofs and [MISMATCH] nets, i.e. the alarms that mean
# substituted key. Also pins that v1 artifacts still read, since every payload number
# measured so far came off them. Header-only.
add_executable(statement_codec_test ${CMAKE_SOURCE_DIR}/tools/statement_codec_test.cpp)
target_include_directories(statement_codec_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# port_coverage_test: does every board's port map TILE its statement? A public
# input nobody claims is one no proof and no caller is committed to -- the exact
# shape of every unbound-constant bug found so far. Needs the lattice-zksnark
# headers (it builds real protoboards) but no CUDA/GPU.
add_executable(port_coverage_test ${CMAKE_SOURCE_DIR}/tools/port_coverage_test.cpp)
target_include_directories(port_coverage_test PRIVATE
 ${CMAKE_SOURCE_DIR}/include
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/depends/libsnark
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/depends/libsnark/depends/libff
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/depends/libsnark/depends/libfqfft
)
target_link_libraries(port_coverage_test PRIVATE
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/build/lwe/liblwe_interface.a
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/build/depends/libsnark/libsnark/libsnark.a
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/build/depends/libsnark/depends/libff/libff/libff.a
 ${CMAKE_SOURCE_DIR}/external/lattice-zksnark/build/depends/libsnark/depends/libzm.a
 CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY}
)
set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/port_coverage_test.cpp PROPERTIES
 COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

# maint_cost_model_test: CALIBRATION test for the key-switch ladder cost model
# (include/vfhe/MaintenanceCostModel.h) against the measurements its constants were
# fitted to. Header-only, so it needs the include path and nothing else.
add_executable(maint_cost_model_test
               ${CMAKE_SOURCE_DIR}/tools/maint_cost_model_test.cpp)
target_include_directories(maint_cost_model_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# region_group_cost_model_test: the same for the POINTWISE side
# (include/vfhe/RegionGroupCostModel.h) -- which shapes share one region CRS key.
# Pins the closed-form crossover that decides whether merging pays at all, and the
# span-inflation case where a merge costs residency instead of saving it.
add_executable(region_group_cost_model_test
               ${CMAKE_SOURCE_DIR}/tools/region_group_cost_model_test.cpp)
target_include_directories(region_group_cost_model_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

# sidecar_grouping_test: the shape-grouping fields' round trip through the sidecar,
# including that a PRE-grouping sidecar still reads as a sane ungrouped board.
add_executable(sidecar_grouping_test
               ${CMAKE_SOURCE_DIR}/tools/sidecar_grouping_test.cpp)
target_include_directories(sidecar_grouping_test PRIVATE ${CMAKE_SOURCE_DIR}/include)

if(SEAL_FOUND)
  message(STATUS "Building SEAL_HEVM")
  add_library (SEAL_HEVM
   SHARED
   SEAL_HEVM.cpp
   LatticeZKSink.cpp)
  target_link_libraries(SEAL_HEVM
   PUBLIC
   SEAL::seal
   ConstData
   vfhe_prover_pool
   vfhe_proof_scheduler
  )
  # vFHE: link lattice-zksnark + libsnark + libff for the prover sink.
  # LatticeZKSink.cpp opts back into RTTI + exceptions so libsnark APIs work
  # (Hecate-wide flags are -fno-rtti / -fno-exceptions).
  set(VFHE_LZK_ROOT ${CMAKE_SOURCE_DIR}/external/lattice-zksnark)
  set(VFHE_LZK_BUILD ${VFHE_LZK_ROOT}/build)
  target_include_directories(SEAL_HEVM PRIVATE
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft
  )
  target_link_libraries(SEAL_HEVM PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart
   vfhe_gmp
   ${VFHE_CRYPTO_LIBRARY}
   ${VFHE_PROCPS_LIBRARY}
   OpenMP::OpenMP_CXX   # libomp: exports the GOMP ABI too, so it covers libsnark
  )
  # SEAL_HEVM.cpp includes <seal/seal.h> (try/catch) and vfhe/LatticeZKSink.h
  # (libsnark types), so it needs the same RTTI + exceptions opt-in as
  # LatticeZKSink.cpp — the Hecate-wide flags are -fno-rtti / -fno-exceptions.
  # Per-source (not per-target) so these land AFTER the global add_compile_options.
  # -fopenmp=libomp: these carry the INLINE verify (LatticeZKSink calls
  # r1cs_lattice_snark_verify directly), whose hot loop is parallel over query_num.
  # Without the flag _OPENMP is undefined, the pragma compiles away, and the inline
  # verify silently stays single-threaded -- which is the number Atapoor and Cascudo
  # report. =libomp not =libgomp: the latter does not define _OPENMP in this clang.
  set_source_files_properties(SEAL_HEVM.cpp LatticeZKSink.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -fopenmp=libomp -DCURVE_BN128")
else()
  message(STATUS "SEAL not found. Skipping SEAL_HEVM")
endif()

# vfhe_prove_tool: a standalone (no-SEAL) prover invoked out-of-process by the
# Go/Lattigo runtime, which can't link the C++ prover into its c-shared lib. It
# runs the SAME LatticeZKSink the SEAL backend uses on a raw trace buffer (the
# add/mul gadgets are backend-invariant), so the Lattigo trace is proved by the
# one shared lattice-zksnark prover. Guarded on the lattice-zksnark static libs
# being built (external/lattice-zksnark/build).
set(VFHE_LZK_ROOT ${CMAKE_SOURCE_DIR}/external/lattice-zksnark)
set(VFHE_LZK_BUILD ${VFHE_LZK_ROOT}/build)
if(EXISTS ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a)
  message(STATUS "Building vfhe_prove_tool (Lattigo out-of-process prover)")
  add_executable(vfhe_prove_tool
   ${CMAKE_SOURCE_DIR}/tools/vfhe_prove_tool.cpp
   LatticeZKSink.cpp)
  target_include_directories(vfhe_prove_tool PRIVATE
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft
  )
  target_link_libraries(vfhe_prove_tool PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart
   vfhe_gmp
   ${VFHE_CRYPTO_LIBRARY}
   ${VFHE_PROCPS_LIBRARY}
   OpenMP::OpenMP_CXX   # libomp: exports the GOMP ABI too, so it covers libsnark
  )
  # LatticeZKSink.cpp + the tool need RTTI/exceptions (libsnark) — the Hecate-wide
  # flags are -fno-rtti / -fno-exceptions, so opt back in for these two sources.
  # NOTE: this must be PER-SOURCE (set_source_files_properties), not per-target:
  # source-level flags land AFTER the global add_compile_options(-fno-exceptions)
  # and win, whereas target COMPILE_FLAGS land before and lose (LatticeZKSink.cpp
  # already has its own per-source override above; tools/vfhe_prove_tool.cpp needs
  # one too now that it uses try/catch for the gen-only sentinel).
  set_target_properties(vfhe_prove_tool PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -fopenmp=libomp -DCURVE_BN128")
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/vfhe_prove_tool.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -fopenmp=libomp -DCURVE_BN128")

  # verify: the INDEPENDENT verifier. Reads a directory of proof artifacts plus
  # the compiler's sidecar/plan, verifies each proof against the key its statement
  # names, and checks that the proofs compose. Deliberately does NOT link
  # LatticeZKSink.cpp: a verifier has no business owning a prover, and keeping the
  # dependency out is what makes "this binary cannot produce a proof, only judge
  # one" a property of the build rather than a claim in a comment. It needs the
  # lattice-zksnark verifier + the field templates, nothing else.
  message(STATUS "Building verify (independent vFHE verifier)")
  add_executable(verify ${CMAKE_SOURCE_DIR}/tools/vfhe_verify_tool.cpp)
  target_include_directories(verify PRIVATE
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft
  )
  target_link_libraries(verify PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart
   vfhe_gmp
   ${VFHE_CRYPTO_LIBRARY}
   ${VFHE_PROCPS_LIBRARY}
   OpenMP::OpenMP_CXX   # replaces ${VFHE_GOMP_LIBRARY}: see the -fopenmp note below
  )
  # Same RTTI/exception opt-back-in as the prover: libsnark needs both, and the
  # per-SOURCE form is the one that wins against the Hecate-wide -fno-exceptions.
  #
  # -fopenmp is what makes the parallel artifact loop real. libgomp was already in
  # target_link_libraries above, but without the COMPILE flag _OPENMP is undefined,
  # the `#pragma omp parallel for` is silently ignored, and the verifier keeps
  # running on one core of 128 while looking like it was parallelised.
  #
  # =libomp is required, and -fopenmp=libgomp is a TRAP here: in this clang it does
  # not define _OPENMP at all, so the pragma compiles away to nothing and the build
  # succeeds while the verifier still runs on one core. Verified with
  # `clang++ <flag> -dM -E -x c++ - | grep _OPENMP`.
  #
  # libomp then has to be the runtime that gets linked, which is why the OpenMP
  # imported target replaces the plain -lgomp below: clang emits __kmpc_* calls that
  # libgomp does not define, while libomp exports the GOMP_* ABI as well (263
  # symbols, GOMP_critical_start among them) and so still satisfies libsnark's own
  # OpenMP use. One runtime, both ABIs.
  set_target_properties(verify PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -fopenmp=libomp -DCURVE_BN128")
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/vfhe_verify_tool.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -fopenmp=libomp -DCURVE_BN128")

  # vfhe_prove_all: GPU-load-balancing batch driver for the CtoS proof set. Reads
  # the dump dir's ctos_proofs.manifest and runs every per-op proof through
  # vfhe_prove_tool, one child per GPU (pinned via CUDA_VISIBLE_DEVICES), work-
  # stealing so each device stays busy. Pure orchestrator — no libsnark/CUDA linkage
  # (it only fork/execs the prover) — so just threads + C++17 <filesystem>.
  # In a proveall/ subdir so cgo (which compiles every .cpp in the Go package dir)
  # does NOT pick it up and collide with the Go runtime's main().
  add_executable(vfhe_prove_all
   ${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_prove_tool.cpp)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_prove_tool.cpp
   PROPERTIES COMPILE_FLAGS "-fexceptions -frtti")
  target_link_libraries(vfhe_prove_all PRIVATE pthread)

  # vfhe_crs_gen: the SAME load-balancing driver compiled with CRS_GEN_MODE, so it
  # defaults to gen-only — each child only generates + persists its CRS to the disk
  # cache (HECATE_CRS_GENONLY forwarded), no prove/verify. Run it once over a dump
  # dir to pre-bake every proof shape's CRS so later streaming proof runs are pure
  # cache hits. (Equivalent to `HECATE_CRS_GENONLY=1 vfhe_prove_all <dir>`.)
  add_executable(vfhe_crs_gen
   ${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_prove_tool.cpp)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_prove_tool.cpp
   PROPERTIES COMPILE_FLAGS "-fexceptions -frtti")
  target_compile_definitions(vfhe_crs_gen PRIVATE CRS_GEN_MODE=1)
  target_link_libraries(vfhe_crs_gen PRIVATE pthread)

  # vfhe_crs_plan_gen: PLAN-driven CRS pre-generation. Reads the compiler-emitted
  # *.crs_plan.json (deduplicated distinct CRS keys) and generates each MISSING
  # key with NO trace via `vfhe_prove_tool --crs-only`, load-balanced across GPUs
  # (longest-first, memory-admitted). Pure orchestrator — only fork/execs the
  # prover and parses the plan JSON (header-only CrsPlan.h) — so no libsnark/CUDA
  # linkage, just threads + <filesystem>. In proveall/ so cgo skips it.
  add_executable(vfhe_crs_plan_gen
   ${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_crs_plan_gen.cpp)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/lib/Runtime/lattigo/proveall/vfhe_crs_plan_gen.cpp
   PROPERTIES COMPILE_FLAGS "-fexceptions -frtti")
  target_include_directories(vfhe_crs_plan_gen PRIVATE ${CMAKE_SOURCE_DIR}/include)
  # dl: PubConstGen.h dlopens the backend runtime .so to regenerate the
  # public-constants manifest before keygen. Deliberately not a link dependency —
  # a backend with no generator must still build.
  target_link_libraries(vfhe_crs_plan_gen PRIVATE pthread ${CMAKE_DL_LIBS})

  # Isolated unit test for the multi-P key-switch wide base-extension gadget.
  add_executable(wide_baseext_test
   ${CMAKE_SOURCE_DIR}/tools/wide_baseext_test.cpp)
  target_include_directories(wide_baseext_test PRIVATE
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft
  )
  target_link_libraries(wide_baseext_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart
   vfhe_gmp
   ${VFHE_CRYPTO_LIBRARY}
   ${VFHE_PROCPS_LIBRARY}
   OpenMP::OpenMP_CXX   # libomp: exports the GOMP ABI too, so it covers libsnark
  )
  # Source-level (not target) so -fexceptions/-frtti land AFTER the Hecate-wide
  # add_compile_options(-fno-exceptions) and win (same trick as LatticeZKSink.cpp).
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/wide_baseext_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  add_executable(crs_vk_split_test ${CMAKE_SOURCE_DIR}/tools/crs_vk_split_test.cpp)
  target_include_directories(crs_vk_split_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft
  )
  target_link_libraries(crs_vk_split_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart
   vfhe_gmp
   ${VFHE_CRYPTO_LIBRARY}
   ${VFHE_PROCPS_LIBRARY}
   OpenMP::OpenMP_CXX
  )
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/crs_vk_split_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  add_executable(mac_multip_test ${CMAKE_SOURCE_DIR}/tools/mac_multip_test.cpp)
  target_include_directories(mac_multip_test PRIVATE
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(mac_multip_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/mac_multip_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # a_cache_concurrency_test: the shared A-matrix device buffer under CONCURRENT
  # acquire from worker threads. Covers the lock added for in-process proof
  # concurrency; provokes the reuse-vs-realloc interleaving that has historically
  # surfaced as an illegal memory access. Seconds to run; needs a GPU (skips without).
  add_executable(a_cache_concurrency_test
   ${CMAKE_SOURCE_DIR}/tools/a_cache_concurrency_test.cpp)
  target_include_directories(a_cache_concurrency_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(a_cache_concurrency_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY}
   pthread)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/a_cache_concurrency_test.cpp
   PROPERTIES COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # region_board_test: intra-region wire aliasing in pbgen::gen_board_region.
  # Pure R1CS shape/satisfiability test (no CRS, no prover) — runs in a second.
  add_executable(region_board_test ${CMAKE_SOURCE_DIR}/tools/region_board_test.cpp)
  target_include_directories(region_board_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(region_board_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/region_board_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # modup_center_test: the ModUp centering constraint (RnsDigitBinding's
  # constrain_wrap) — that a flipped sign with a matching lift is REJECTED.
  # Pure R1CS satisfiability test (no CRS, no prover) — runs in a second.
  add_executable(modup_center_test ${CMAKE_SOURCE_DIR}/tools/modup_center_test.cpp)
  target_include_directories(modup_center_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(modup_center_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/modup_center_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # new_boards_test: the sub and intt boards -- the only two operations among the
  # previously-untraced bootstrap ops that no existing board fit. Checks each
  # proves its relation and rejects the ways it could be wrong (sub must not be
  # satisfied by an addition; intt must reject perturbing either domain alone).
  add_executable(new_boards_test ${CMAKE_SOURCE_DIR}/tools/new_boards_test.cpp)
  target_include_directories(new_boards_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(new_boards_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/new_boards_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # soundness_binding_test: the cross-limb bindings that used to be free -- the
  # rescale / key-switch mod-down wrap and range, the rescale drop board's range,
  # the mod-down P factor's iNTT tie and boundary operand, and ModUp's shared owner.
  # Honest witnesses satisfy; the specific dishonest witness each old board
  # accepted is rejected (by the R1CS, or by ChainVerifier for composition).
  add_executable(soundness_binding_test ${CMAKE_SOURCE_DIR}/tools/soundness_binding_test.cpp)
  target_include_directories(soundness_binding_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(soundness_binding_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/soundness_binding_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")

  # bootstrap_ports_test: the ConnectSpec port maps of the bootstrap boards —
  # that each port addresses exactly the board variables it names, lies inside the
  # public statement, and does not overlap its neighbours. A wrong port map is
  # worse than none: it reports broken hand-offs on honest runs, or agreement that
  # was never checked. Pure R1CS/layout test (no CRS, no prover).
  add_executable(bootstrap_ports_test ${CMAKE_SOURCE_DIR}/tools/bootstrap_ports_test.cpp)
  target_include_directories(bootstrap_ports_test PRIVATE
   ${CMAKE_SOURCE_DIR}/include
   ${VFHE_LZK_ROOT}
   ${VFHE_LZK_ROOT}/depends/libsnark
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libff
   ${VFHE_LZK_ROOT}/depends/libsnark/depends/libfqfft)
  target_link_libraries(bootstrap_ports_test PRIVATE
   ${VFHE_LZK_BUILD}/lwe/liblwe_interface.a
   ${VFHE_LZK_BUILD}/depends/libsnark/libsnark/libsnark.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libff/libff/libff.a
   ${VFHE_LZK_BUILD}/depends/libsnark/depends/libzm.a
   CUDA::cudart vfhe_gmp ${VFHE_CRYPTO_LIBRARY} ${VFHE_PROCPS_LIBRARY} ${VFHE_GOMP_LIBRARY})
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tools/bootstrap_ports_test.cpp PROPERTIES
   COMPILE_FLAGS "-fexceptions -frtti -maes -msse2 -msse3 -mpopcnt -DCURVE_BN128")
else()
  message(STATUS "lattice-zksnark not built. Skipping vfhe_prove_tool")
endif()

# Lattigo backend: a Go cgo c-shared library (NOT a C++ target). Built in-place
# via `go build -buildmode=c-shared`, output straight into the runtime lib dir so
# the Python ctypes loader finds libLATTIGO_HEVM.so alongside the C++ backends.
# Chosen over SEAL/OpenFHE here because Lattigo's ParametersLiteral takes explicit
# Q/P prime lists, so the RNS chain is pinned to the prover-bound catalog primes.
find_program(GO_EXECUTABLE go)
if(GO_EXECUTABLE)
  message(STATUS "Building LATTIGO_HEVM (Go cgo c-shared) with ${GO_EXECUTABLE}")
  set(LATTIGO_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/lattigo)
  set(LATTIGO_SO ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libLATTIGO_HEVM.so)
  # The Go pool wrappers (prover_pool.go) cgo-link the shared C++ streaming pool:
  # CGO_CFLAGS locates ProverPoolC.h; CGO_LDFLAGS pulls in the static lib (+ libstdc++
  # for its C++ runtime, pthread for std::thread). Passing the .a via the CGO_LDFLAGS
  # ENV (not a #cgo directive) avoids Go's link-flag whitelist.
  add_custom_command(
    OUTPUT ${LATTIGO_SO}
    COMMAND ${CMAKE_COMMAND} -E env CGO_ENABLED=1
            "CGO_CFLAGS=-I${CMAKE_SOURCE_DIR}/include"
            "CGO_LDFLAGS=$<TARGET_FILE:vfhe_prover_pool> $<TARGET_FILE:vfhe_proof_scheduler> -lstdc++ -lpthread"
            ${GO_EXECUTABLE} build -buildmode=c-shared -o ${LATTIGO_SO} .
    WORKING_DIRECTORY ${LATTIGO_SRC_DIR}
    DEPENDS ${LATTIGO_SRC_DIR}/main.go
            ${LATTIGO_SRC_DIR}/vm.go
            ${LATTIGO_SRC_DIR}/bytecode.go
            ${LATTIGO_SRC_DIR}/catalog.go
            ${LATTIGO_SRC_DIR}/op_prove_pool.go
            ${LATTIGO_SRC_DIR}/prover_pool.go
            ${LATTIGO_SRC_DIR}/sched_pool.go
            ${LATTIGO_SRC_DIR}/go.mod
            vfhe_prover_pool
            vfhe_proof_scheduler
            $<TARGET_FILE:vfhe_prover_pool>
            $<TARGET_FILE:vfhe_proof_scheduler>
    COMMENT "Building libLATTIGO_HEVM.so (Lattigo CKKS backend)"
    VERBATIM)
  add_custom_target(LATTIGO_HEVM ALL DEPENDS ${LATTIGO_SO})
  add_dependencies(LATTIGO_HEVM vfhe_prover_pool vfhe_proof_scheduler)
else()
  message(STATUS "Go toolchain not found. Skipping LATTIGO_HEVM")
endif()

if(HEaaN_FOUND)
  message(STATUS "Building HEaaN_HEVM")
  add_library (HEAAN_HEVM
   SHARED
   HEAAN_HEVM.cpp)
  target_link_libraries(HEAAN_HEVM
   PUBLIC
   HEaaN::HEaaN
   ConstData
  )
else()
  message(STATUS "HEaaN not found. Skipping HEaaN_HEVM")
endif()

if(HEonGPU_FOUND)
  message(STATUS "Building HEonGPU_HEVM")
  add_library(HEONGPU_HEVM
   SHARED
   HEONGPU_HEVM.cpp
  )
  target_link_libraries(HEONGPU_HEVM
	PUBLIC
   HEonGPU::heongpu
   CUDA::cudart
   ConstData
   OpenMP::OpenMP_CXX
  )
  target_compile_definitions(HEONGPU_HEVM PRIVATE BARRETT_64)
  target_compile_definitions(HEONGPU_HEVM PRIVATE FLOAT_64)
  target_compile_options(HEONGPU_HEVM 
	PUBLIC -frtti
	# PRIVATE $<$<COMPILE_LANGUAGE:CUDA>: -Xcompiler=-fopenmp>
	)
  # target_compile_options(HEONGPU_HEVM PUBLIC $<$<COMPILE_LANGUAGE:CUDA>: -Xcompiler=-fopenmp)
  # target_compile_options(${exe} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>: -Xcompiler=-fopenmp>)
  target_compile_definitions(HEONGPU_HEVM PRIVATE BARRETT_64)
  target_compile_definitions(HEONGPU_HEVM PRIVATE FLOAT_64)
  set_target_properties(HEONGPU_HEVM PROPERTIES 
	CUDA_SEPARABLE_COMPILATION ON
	# POSITION_INDEPENDENT_CODE ON
	# CUDA_RUNTIME_LIBRARY Static
	)
else()
  message(STATUS "HEonGPU not found. Skipping HEonGPU_HEVM")
endif()

if(NOT (SEAL_FOUND OR HEaaN_FOUND OR HEonGPU_FOUND))
  message(FATAL_ERROR "At least one backend (SEAL, HEaaN, HEonGPU) must be enabled.")
endif()
