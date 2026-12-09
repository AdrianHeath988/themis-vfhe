import hecate as hc

# =====================================================================
# zkOpenFHE Standard Logistic Regression Inference -- DEPTH 5.
#
# Same program as zkOpenFHE.py: 512 features, SIMD-batched dot product,
# degree-8 sigmoid.  The vFHE paper describes a "depth-3, degree-eight
# polynomial approximation"; with the dot product that is a depth-5
# circuit.  zkOpenFHE.py evaluates the SAME polynomial in Horner form,
# which is depth 6 -- Horner is sequential where BSGS is parallel.
#
# Why Horner was used: plain BSGS sums terms produced at DIFFERENT
# multiplicative depths, and a ct+ct add whose operands have different
# rescale histories is incommensurate -- the verifier's scale check
# rejects it (measured: 4 incommensurate on the original BSGS circuit,
# and before that check existed it produced an answer 21x wrong).
#
# This version gets BSGS's depth WITHOUT that hazard by depth-EQUALISING
# the addends with explicit `* hc.Plain([1.0])` steps.  Those are real
# mulcp ops with real proofs -- not a compiler-inserted alignment, which
# is the thing that is unproved.  They sit on the SHALLOW branch, which
# has slack, so they cost no critical-path depth.
#
#   z    = dot + c        depth 1
#   u    = z*z            depth 2
#   w    = u*u  (= z^4)   depth 3
#   A    = c1 + c3*u      depth 3        (ct+pt only)
#   B    = c5 + c7*u      depth 3        (ct+pt only)
#   C    = w * B          depth 4
#   D    = A*1 + C        depth 4        <- both operands depth 4
#   E    = z * D          depth 5
#   F    = (c8*w) * w     depth 5
#   pred = E + F + c0     depth 5        <- both operands depth 5
# =====================================================================

ONE = 1.0


def sum_512_elements(data):
    # Logarithmic reduction to sum 512 SIMD slots: log2(512) = 9 rotations.
    # Every addend here is the same value at the same depth, so these adds
    # are commensurate by construction.
    for i in range(9):
        rot = data.rotate(1 << (8 - i))
        data = data + rot
    return data


@hc.func("c,c")
def StandardLogRegInference5(x_data, weights):
    # 1. Feature dot product: SIMD element-wise multiplication
    wx = x_data * weights

    # 2. Sum the 512 slots into a single value using homomorphic rotations
    dot_product = sum_512_elements(wx)
    z = dot_product + hc.Plain([0.01])

    # 3. Baby steps.
    u = z * z            # z^2
    w = u * u            # z^4

    # 4. Two independent degree-1 polynomials in u. Both are ct+pt only.
    A = u * hc.Plain([-0.00159]) + hc.Plain([0.15012])      # c3*u + c1
    B = u * hc.Plain([-0.0000002]) + hc.Plain([0.00004])    # c7*u + c5

    # 5. Giant step. C is depth 4; A is depth 3, so pad A to depth 4 with an
    #    explicit plaintext multiply before the ct+ct add.
    C = w * B
    D = A * hc.Plain([ONE]) + C

    # 6. Odd part, and the lone even term. Fold c8 into w BEFORE squaring so
    #    the coefficient costs no extra level.
    E = z * D
    F = (w * hc.Plain([0.00000001])) * w                    # c8 * z^8

    prediction = E + F + hc.Plain([0.5])                    # + c0
    return prediction


if __name__ == "__main__":
    modName = hc.save("traced", "traced")
    print("Saved:", modName)
