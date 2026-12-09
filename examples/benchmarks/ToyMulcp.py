import hecate as hc


# The weight vector is the point, and `* 2.0` was NOT.
#
# The frontend folds a multiply by two into `earth.add(a, a)` before any vFHE pass
# runs, so this benchmark used to contain no plaintext multiply at all -- it
# compiled to a single `add` and proved the add board. Which made it useless for
# the one threat mulcp exists to demonstrate: a mulcp plaintext is a PUBLIC INPUT
# of the board, not a baked coefficient, so one CRS serves every value of it and no
# proof says which was used. For a plaintext-weight workload those operands ARE the
# model, and a server that substitutes its own computes honestly with them and
# passes every per-proof, composition and plan check while returning whatever it
# chose. Only the endpoint pin catches that.
#
# A VECTOR (rather than a non-foldable scalar) because it is the realistic shape:
# the encoder tiles it across the slots exactly as a weight row would be.
@hc.func("c")
def ToyMulcp(a):
    return a * [0.5, 1.5]


modName = hc.save("traced", "traced")
print(modName)
