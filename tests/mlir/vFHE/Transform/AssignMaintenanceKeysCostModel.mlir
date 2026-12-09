// RUN: hecate-opt %s -mark-vfhe-traces -assign-maintenance-keys --ckks-config=%hecate_root/%ckks_config | FileCheck %s
// RUN: hecate-opt %s -mark-vfhe-traces -assign-maintenance-keys=residency-gb=120 --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=TIGHT --implicit-check-not=__B

// The cost model deciding for itself, in both directions.
//
// Same shape as AssignMaintenanceKeys.mlir but with the multiplies pushed apart:
// levels 3 and 7, i.e. mod_counts 4 and 8. Splitting erases all 42 GB of padding the
// single cap-8 blueprint forces on the low multiply and costs a 53 GB cap-4 rung:
//
//     eta = 42.0 / 53.0 = 0.792   against theta = 0.6
//
// so the rung earns its working set and K = 2. These are the paper's own benchmark
// levels, whose measured optimum was K = 2 at -30% of the proof-section wall.
//
// The second RUN squeezes the host residency budget to 120 GB, and is the case
// where the waste gate says one thing and memory says another: the rung still pays
// (eta is unchanged at 0.792) but 224 GB of key-switch working set plus 57 GB of
// everything else clears 1.1 x 120 by more than 2x. In fact not even K=1's 228 GB
// fits, so the ladder collapses to the single top-of-chain blueprint and the plan
// records "residency budget exceeded at K=1" rather than claiming the budget was
// honored. This is the ordering that made K=3 lose to K=2 on real hardware despite
// proving strictly faster.
module {
  func.func @wide_spread(%lo: tensor<1x!ckks.poly<2 * 3>>,
                         %hi: tensor<1x!ckks.poly<2 * 7>>)
      -> (tensor<1x!ckks.poly<2 * 3>>, tensor<1x!ckks.poly<2 * 7>>) {
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 3>>
    %0 = "ckks.mulcc"(%d0, %lo, %lo) : (tensor<1x!ckks.poly<2 * 3>>, tensor<1x!ckks.poly<2 * 3>>, tensor<1x!ckks.poly<2 * 3>>) -> tensor<1x!ckks.poly<2 * 3>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 7>>
    %1 = "ckks.mulcc"(%d1, %hi, %hi) : (tensor<1x!ckks.poly<2 * 7>>, tensor<1x!ckks.poly<2 * 7>>, tensor<1x!ckks.poly<2 * 7>>) -> tensor<1x!ckks.poly<2 * 7>>
    return %0, %1 : tensor<1x!ckks.poly<2 * 3>>, tensor<1x!ckks.poly<2 * 7>>
  }
}

// Two rungs, {4, 8}: the low multiply proves a cap-4 board instead of the cap-8 one
// the single blueprint would have forced on it, and the crs_ids carry the bucket.
// CHECK-LABEL: func.func @wide_spread
// CHECK: "ckks.mulcc"(%{{.*}}, %arg0, %arg0) {vfhe.maint_cap = 4 : i64}
// CHECK: vfhe.maint_crs_id = "relin__Q14_28__B4__g1"
// CHECK: "ckks.mulcc"(%{{.*}}, %arg1, %arg1) {vfhe.maint_cap = 8 : i64}
// CHECK: vfhe.maint_crs_id = "relin__Q14_28__B8__g1"

// Under a budget that cannot hold two rungs: one blueprint, no bucket token, and
// therefore the same crs_ids an existing key cache already holds.
// TIGHT-LABEL: func.func @wide_spread
// TIGHT: "ckks.mulcc"(%{{.*}}, %arg0, %arg0) {vfhe.maint_cap = 8 : i64}
// TIGHT: vfhe.maint_crs_id = "relin__Q14_28__g1"
// TIGHT: "ckks.mulcc"(%{{.*}}, %arg1, %arg1) {vfhe.maint_cap = 8 : i64}
