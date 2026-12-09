import hecate as hc


# Exercises every provable op in one circuit:
#   a.rotate(1) + a   -> rotate (Galois + key-switch) + addcc
#   t * t             -> mulcc + fused relin + rescale
#   u * 2.0           -> mulcp (multiply by plaintext constant) + rescale
#   v + 0.5           -> addcp (add plaintext constant)
@hc.func("c")
def ToyAllOps(a):
    t = a + a.rotate(1)
    u = t * t
    v = u * 3.0        # a plaintext MULTIPLY -- `* 2.0` folds to add(u,u)
                       # in the frontend, before any vFHE pass sees it
    w = v + 0.5
    return -w         # negate -- the last non-bootstrap op kind
                      # (`a - b` is not one: it lowers to add + negate)


modName = hc.save("traced", "traced")
print(modName)
