// The default run asserts a NEGATIVE — that no crs_id anywhere grew a bucket token —
// so it uses implicit-check-not rather than a trailing CHECK-NOT, which would only
// cover the tail of the output.
// RUN: hecate-opt %s -mark-vfhe-traces -assign-maintenance-keys --ckks-config=%hecate_root/%ckks_config | FileCheck %s --implicit-check-not=__B
// RUN: hecate-opt %s -mark-vfhe-traces -assign-maintenance-keys=force-k=3 --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=PINNED
// RUN: hecate-opt %s -mark-vfhe-traces -assign-maintenance-keys=waste-theta=0.4 --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=SPLIT

// Two ciphertext multiplies at DIFFERENT levels. Each carries a fused relinearize,
// so each gets one relin mark per limb plus one for the special prime P.
//
// The levels here are 2 and 5, i.e. mod_counts 3 and 6. Splitting them erases all
// 18.9 GB of padding the single cap-6 blueprint forces on the low multiply, but
// costs a 37.5 GB cap-3 rung to do it:
//
//     eta = 18.9 / 37.5 = 0.504   against theta = 0.6
//
// so the model DECLINES to split — two boards this close together are dominated by
// the board's cap-independent term, and the second rung does not earn its working
// set. This is the case "bigger circuits want more keys" gets wrong.
//
// It is also the closest call any test here makes, which is why the third RUN
// exists: at theta = 0.4 the same program splits. That 0.504 is what kept the
// catalog's theta off 0.5 (see maint_waste_threshold in prime_catalog.spec.yaml),
// and if a re-calibration moves theta below it, this test is where that shows up
// rather than in a benchmark three weeks later.
module {
  func.func @two_levels(%lo: tensor<1x!ckks.poly<2 * 2>>,
                        %hi: tensor<1x!ckks.poly<2 * 5>>)
      -> (tensor<1x!ckks.poly<2 * 2>>, tensor<1x!ckks.poly<2 * 5>>) {
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 2>>
    %0 = "ckks.mulcc"(%d0, %lo, %lo) : (tensor<1x!ckks.poly<2 * 2>>, tensor<1x!ckks.poly<2 * 2>>, tensor<1x!ckks.poly<2 * 2>>) -> tensor<1x!ckks.poly<2 * 2>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 5>>
    %1 = "ckks.mulcc"(%d1, %hi, %hi) : (tensor<1x!ckks.poly<2 * 5>>, tensor<1x!ckks.poly<2 * 5>>, tensor<1x!ckks.poly<2 * 5>>) -> tensor<1x!ckks.poly<2 * 5>>
    return %0, %1 : tensor<1x!ckks.poly<2 * 2>>, tensor<1x!ckks.poly<2 * 5>>
  }
}

// One rung, at the top level the program occupies. Both multiplies share it, and
// the crs_id carries NO bucket token, so an already-generated key cache stays valid.
// CHECK-LABEL: func.func @two_levels
// CHECK: "ckks.mulcc"(%{{.*}}, %arg0, %arg0) {vfhe.maint_cap = 6 : i64}
// CHECK: vfhe.maint_crs_id = "relin__Q14_28__g1"
// CHECK: "ckks.mulcc"(%{{.*}}, %arg1, %arg1) {vfhe.maint_cap = 6 : i64}

// Pinning the rung count overrides the model (measurement mode only). Three rungs
// are asked for but only two levels are occupied, and a rung on a level nothing
// lands at is a dead rung by construction — so the ladder is {3, 6} and the low
// multiply stops paying the high board.
// PINNED-LABEL: func.func @two_levels
// PINNED: "ckks.mulcc"(%{{.*}}, %arg0, %arg0) {vfhe.maint_cap = 3 : i64}
// PINNED: vfhe.maint_crs_id = "relin__Q14_28__B3__g1"

// A limb the low-level op cannot reach at its own level is raised to that limb's
// own floor, so every stamped key is one the CRS plan actually contains.
// PINNED: vfhe.maint_crs_id = "relin__Q19_28__B6__g1"

// PINNED: "ckks.mulcc"(%{{.*}}, %arg1, %arg1) {vfhe.maint_cap = 6 : i64}

// Same program, theta lowered under this program's eta = 0.504: the model now
// splits of its own accord, reaching the {3, 6} ladder that force-k=3 had to be
// told to build. Nothing else changed, which is the point — theta alone decides.
// SPLIT-LABEL: func.func @two_levels
// SPLIT: "ckks.mulcc"(%{{.*}}, %arg0, %arg0) {vfhe.maint_cap = 3 : i64}
// SPLIT: vfhe.maint_crs_id = "relin__Q14_28__B3__g1"
// SPLIT: "ckks.mulcc"(%{{.*}}, %arg1, %arg1) {vfhe.maint_cap = 6 : i64}
// PINNED: vfhe.maint_crs_id = "relin__Q14_28__B6__g1"
