import hecate as hc

# RegionMiddlingBehaviour -- a circuit shaped as  a -> x -> b -> x -> c -> x  to probe
# whether a MIDDLE alpha can beat both extremes on prove latency.
#
#   x  = a long pointwise add-chain ending in a multiply (+ its fused relin, + the
#        rescale that follows). It is the SHARED region tail: identical across all three
#        blocks, so one region key can serve all three (multiplicity 3).
#   a,b,c = distinct cheap heads (1, 2, 3 leading plaintext-adds). They make the three
#        WHOLE regions distinct shapes, so at high alpha each gets its own whole key --
#        each redundantly re-embedding the long x.
#
# Regimes as alpha (per-GPU VRAM budget) rises:
#   low    -> nothing fits: all ops via the universal key (heavy zero-filled per-op proofs)
#   middle -> the shared x tail is keyed ONCE (mult 3); the 3 heads fall to universal
#   high   -> 3 distinct WHOLE keys, each re-embedding x; heads proved cheaply in-region
#
# Hypothesis under test: does the extra key-load of the 3 redundant whole keys at high
# alpha ever outweigh the universal zero-fill it removes, making the middle regime the
# latency optimum? (Depth is one multiply per block = 3 total, so no bootstrap at
# levelUpperBound=5.)

TAIL_ADDS = 10  # length of the shared tail x (long -> big region key -> big redundant load)


@hc.func("c")
def RegionMiddlingBehaviour(a):
    # --- block 1: head a = [addcp], then the shared tail x ---
    a = a + 1
    for _ in range(TAIL_ADDS):
        a = a + a
    a = a * a
    # --- block 2: head b = [addcp, addcp], then x ---
    a = a + 2
    a = a + 3
    for _ in range(TAIL_ADDS):
        a = a + a
    a = a * a
    # --- block 3: head c = [addcp, addcp, addcp], then x ---
    a = a + 4
    a = a + 5
    a = a + 6
    for _ in range(TAIL_ADDS):
        a = a + a
    a = a * a
    return a


modName = hc.save("traced", "traced")
print(modName)
