// Shape GROUPING in the region-builder: folding several distinct region shapes
// onto ONE concatenated CRS board, so the per-key FIXED overhead is paid once.
//
// These are the two orderings of a mulcp/addcp pair -- 4N constraints each, one
// instance each. At the catalog theta they sit just ABOVE the merge crossover
// (theta*FIXED/2K ~= 29k constraint-instances against their 32.8k), so the DEFAULT
// run keeps them on separate boards. Raising theta buys the merge.
//
// This pair sits close enough to the bar to be a live tripwire on the size model:
// re-fitting kK_native to 2479 moved the crossover to ~43k and flipped the default
// to MERGED. That re-fit was reverted (see CrsSizeModel.h) once a second circuit
// showed key size is a STEP function of the FFT domain rather than linear in
// constraints, so the default is back to SPLIT. If it flips again, the size model
// moved and this is where it shows.
//
// RUN: hecate-opt %s -mark-vfhe-traces -build-vfhe-regions --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=SPLIT
// RUN: hecate-opt %s -mark-vfhe-traces -build-vfhe-regions=region-theta=1000 --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=MERGED
// RUN: hecate-opt %s -mark-vfhe-traces -build-vfhe-regions=force-g=1 --ckks-config=%hecate_root/%ckks_config | FileCheck %s --check-prefix=MERGED

module {
  // Shape A: mulcp then addcp. Shape B: addcp then mulcp. These cannot be
  // canonicalized into one another -- mulcp multiplies the scale, so hoisting it
  // would change every downstream scale -- which is exactly the case grouping
  // exists to catch.
  func.func @two_orderings(%a: tensor<1x!ckks.poly<2 * 4>>,
                           %b: tensor<1x!ckks.poly<2 * 4>>)
      -> (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) {
    %e0 = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p0 = "ckks.encode"(%e0) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %e1 = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p1 = "ckks.encode"(%e1) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>

    // --- shape A: mulcp -> addcp ---
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %0 = "ckks.mulcp"(%d0, %a, %p0) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %1 = "ckks.addcp"(%d1, %0, %p1) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>

    // --- shape B: addcp -> mulcp ---
    %d2 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %2 = "ckks.addcp"(%d2, %b, %p0) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %d3 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %3 = "ckks.mulcp"(%d3, %2, %p1) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>

    return %1, %3 : tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>
  }

  // SPLIT (theta -> 0): two shapes, two keys. Each region sits at segment offset 0
  // of its own board, so every member index is region-local and no padding exists.
  // SPLIT-LABEL: func.func @two_orderings
  // SPLIT: "ckks.mulcp"
  // SPLIT-SAME: vfhe.region_board_members = 2
  // SPLIT-SAME: vfhe.region_seg_offset = 0
  // SPLIT: "ckks.addcp"
  // SPLIT-SAME: vfhe.region_member_index = 1
  // SPLIT-SAME: vfhe.region_seg_offset = 0

  // When they DO merge: one key holds both shapes, so the board is 4 members long
  // and the second region is placed at offset 2 -- its member indices are 2 and 3,
  // and its internal source is the ABSOLUTE board position 2, not 0. That absolute
  // rebasing is the whole correctness condition: parse_region_spec reads board
  // positions, so a source left at 0 would alias segment B's operand onto segment
  // A's head and prove a circuit nobody wrote.
  //
  // Checks run in output order, and MLIR prints an op's attributes ALPHABETICALLY,
  // so member_src precedes seg_offset within the same op.
  // MERGED-LABEL: func.func @two_orderings
  // MERGED: vfhe.region_board_members = 4
  // MERGED-SAME: vfhe.region_group_spec = "mulcp-addcp:0-addcp-mulcp:2"
  // MERGED: vfhe.region_member_src = "2"
  // MERGED-SAME: vfhe.region_seg_offset = 2
}
