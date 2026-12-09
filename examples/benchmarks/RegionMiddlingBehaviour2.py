import hecate as hc

CHAINS = 20     # distinct whole-region shapes, each used exactly once
TAIL_ADDS = 5   # length of the shared tail (longer -> costlier redundant whole keys)

_PREFIXES = [
    (1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0),
    (0, 0, 0, 0, 1), (1, 1, 0, 0, 0), (1, 0, 1, 0, 0), (1, 0, 0, 1, 0),
    (1, 0, 0, 0, 1), (0, 1, 1, 0, 0), (0, 1, 0, 1, 0), (0, 1, 0, 0, 1),
    (0, 0, 1, 1, 0), (0, 0, 1, 0, 1), (0, 0, 0, 1, 1), (1, 1, 1, 0, 0),
    (1, 1, 0, 1, 0), (1, 1, 0, 0, 1), (1, 0, 1, 1, 0), (1, 0, 1, 0, 1),
]


@hc.func("c")
def RegionMiddlingBehaviour2(a):
    acc = a
    for k, prefix in enumerate(_PREFIXES[:CHAINS]):
        x = a
        # --- unique head: makes THIS chain's whole-region shape distinct ---
        for bit in prefix:
            if bit:
                x = x + (k + 1)   # addcp
            else:
                x = x + x         # add
        # --- shared tail: identical for every chain (one key could serve all) ---
        for _ in range(TAIL_ADDS):
            x = x + x
        x = x * x                 # region ends (mul + fused relin, then rescale)
        acc = acc + x
    return acc


modName = hc.save("traced", "traced")
print(modName)
