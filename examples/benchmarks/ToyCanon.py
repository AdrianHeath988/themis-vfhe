import hecate as hc


# Positive control for canonicalize-pointwise-order: ONE function of three wires,
# written two ways. Both compute (a + b + c + 1)^2, but the plaintext addend is
# applied at a different point in the chain. Without the pass they are two region
# shapes / two CRS keys; with it both canonicalize to (addcp, add, add, mul) and
# share one key.


@hc.func("c,c,c")
def ToyCanon(a, b, c):
    # spelling 1: ciphertext addend first, plaintext in the middle
    t = a + b
    t = t + 1
    t = t + c
    t = t * t

    # spelling 2: plaintext addend first -- same sum of the same wires
    u = a + 1
    u = u + b
    u = u + c
    u = u * u

    return t + u


modName = hc.save("traced", "traced")
print(modName)
