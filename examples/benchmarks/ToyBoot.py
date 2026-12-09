import hecate as hc


# Depth 2 -> exactly one ckks.bootstrapc on the 2^13 / 3-limb chain.
#
# `t * a` is a CROSS-LEVEL ciphertext multiply: t is post-rescale, a is still at the
# top of the chain. That used to crash the tracer -- traceMul took its limb count from
# operand `a` alone and indexed b past its last limb ("index out of range [3] with
# length 3", vm.go dumpCT) -- so this circuit could not run at all. Fixed by taking
# the count from the RESULT, which is the level MulRelin actually computes at.
#
# Do not "simplify" this to t = t*t, or to a pair of mulcp feeding one mulcc: both
# SEGFAULT hecate-opt in the DaCapo planner (rc=139). That is a separate, still-open
# defect; this body is the one depth-2 shape that compiles AND runs.
@hc.func("c")
def ToyBoot(a):
    t = a * a         # mulcc + fused relin + rescale
    t = t * a         # mulcc, cross-level (t post-rescale, a at top) -> a^3
    return t + 0.5    # addcp


modName = hc.save("traced", "traced")
print(modName)
