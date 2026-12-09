// RUN: hecate-opt %s -canonicalize-pointwise-order --ckks-config=%hecate_root/%ckks_config | FileCheck %s

module {
  // A chain written as (add, addcp, add) must come out as (addcp, add, add) --
  // the same sum of the same wires, in the canonical order, so it shares a
  // region shape with a chain that was written that way to begin with.
  func.func @reorder_chain(%c: tensor<1x!ckks.poly<2 * 4>>,
                           %a: tensor<1x!ckks.poly<2 * 4>>,
                           %b: tensor<1x!ckks.poly<2 * 4>>)
      -> tensor<1x!ckks.poly<2 * 4>> {
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %0 = "ckks.addcc"(%d0, %c, %a) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %e = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p = "ckks.encode"(%e) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %1 = "ckks.addcp"(%d1, %0, %p) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %d2 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %2 = "ckks.addcc"(%d2, %1, %b) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    return %2 : tensor<1x!ckks.poly<2 * 4>>
  }
  // CHECK-LABEL: func.func @reorder_chain
  // The plaintext addend is applied to the chain INPUT first, then both
  // ciphertext addends, and the last op is what the function returns.
  // CHECK: %[[P:.*]] = "ckks.encode"
  // CHECK: %[[T0:.*]] = "ckks.addcp"(%{{.*}}, %arg0, %[[P]])
  // CHECK-NEXT: %[[T1:.*]] = "ckks.addcc"(%{{.*}}, %[[T0]], %arg1)
  // CHECK-NEXT: %[[T2:.*]] = "ckks.addcc"(%{{.*}}, %[[T1]], %arg2)
  // CHECK-NEXT: return %[[T2]]

  // Already canonical: (addcp, add, add) must be left exactly as it is.
  func.func @already_canonical(%c: tensor<1x!ckks.poly<2 * 4>>,
                               %a: tensor<1x!ckks.poly<2 * 4>>,
                               %b: tensor<1x!ckks.poly<2 * 4>>)
      -> tensor<1x!ckks.poly<2 * 4>> {
    %e = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p = "ckks.encode"(%e) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %0 = "ckks.addcp"(%d0, %c, %p) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %1 = "ckks.addcc"(%d1, %0, %a) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %d2 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %2 = "ckks.addcc"(%d2, %1, %b) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    return %2 : tensor<1x!ckks.poly<2 * 4>>
  }
  // CHECK-LABEL: func.func @already_canonical
  // CHECK: %[[Q:.*]] = "ckks.encode"
  // CHECK: %[[U0:.*]] = "ckks.addcp"(%{{.*}}, %arg0, %[[Q]])
  // CHECK: %[[U1:.*]] = "ckks.addcc"(%{{.*}}, %[[U0]], %arg1)
  // CHECK: %[[U2:.*]] = "ckks.addcc"(%{{.*}}, %[[U1]], %arg2)
  // CHECK-NEXT: return %[[U2]]

  // The intermediate %0 is observed by a second consumer, so rewriting the chain
  // would change what that consumer sees: the chain must NOT be reordered.
  func.func @multi_use_intermediate(%c: tensor<1x!ckks.poly<2 * 4>>,
                                    %a: tensor<1x!ckks.poly<2 * 4>>)
      -> (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) {
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %0 = "ckks.addcc"(%d0, %c, %a) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %e = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p = "ckks.encode"(%e) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %1 = "ckks.addcp"(%d1, %0, %p) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    return %1, %0 : tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>
  }
  // CHECK-LABEL: func.func @multi_use_intermediate
  // CHECK: %[[V0:.*]] = "ckks.addcc"(%{{.*}}, %arg0, %arg1)
  // CHECK: %[[V1:.*]] = "ckks.addcp"(%{{.*}}, %[[V0]], %{{.*}})
  // CHECK: return %[[V1]], %[[V0]]

  // mulcp is not reorderable (it scales the running value), so it terminates the
  // additive chain: the add before it and the add after it stay put.
  func.func @mulcp_is_a_barrier(%c: tensor<1x!ckks.poly<2 * 4>>,
                                %a: tensor<1x!ckks.poly<2 * 4>>)
      -> tensor<1x!ckks.poly<2 * 4>> {
    %d0 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %0 = "ckks.addcc"(%d0, %c, %a) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %e = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p = "ckks.encode"(%e) {level = 4 : i64, scale = 40 : i64, value = 0 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %d1 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %1 = "ckks.mulcp"(%d1, %0, %p) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    %e2 = tensor.empty() : tensor<1x!ckks.poly<1 * 4>>
    %p2 = "ckks.encode"(%e2) {level = 4 : i64, scale = 40 : i64, value = 1 : i64} : (tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<1 * 4>>
    %d2 = tensor.empty() : tensor<1x!ckks.poly<2 * 4>>
    %2 = "ckks.addcp"(%d2, %1, %p2) : (tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<2 * 4>>, tensor<1x!ckks.poly<1 * 4>>) -> tensor<1x!ckks.poly<2 * 4>>
    return %2 : tensor<1x!ckks.poly<2 * 4>>
  }
  // CHECK-LABEL: func.func @mulcp_is_a_barrier
  // CHECK: %[[W0:.*]] = "ckks.addcc"(%{{.*}}, %arg0, %arg1)
  // CHECK: %[[W1:.*]] = "ckks.mulcp"(%{{.*}}, %[[W0]], %{{.*}})
  // CHECK: %[[W2:.*]] = "ckks.addcp"(%{{.*}}, %[[W1]], %{{.*}})
  // CHECK: return %[[W2]]
}
