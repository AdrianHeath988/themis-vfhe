import sys
import random
import hecate as hc

# =====================================================================
# PEEV_Improved.py (THEMIS SIMD Batched Dot Product)
# Demonstrates the batched, logarithmic reduction approach that breaks 
# Ring-SNARKs (PEEV) but succeeds with THEMIS's native Galois support.
# =====================================================================

# Default to 8,192 elements to represent a massive SIMD throughput leap
K = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
if K < 2 or (K & (K - 1)) != 0:
    raise SystemExit("THEMIS (SIMD): K must be a power of two >= 2, got %d" % K)

# Fixed seed for reproducible bias generation
_rng = random.Random(0x9EE7)
B = _rng.uniform(-1.0, 1.0)

@hc.func("c,c")
def THEMIS_SIMD_DotProduct(x, w):
    # 1. Element-wise multiplication of the packed SIMD ciphertexts
    # Computes 8,192 feature multiplications in a single step (requires Relin)
    c_mult = x * w
    
    # 2. Logarithmic rotate-and-add reduction tree
    # For K=8192, this loop generates exactly log2(8192) = 13 rotations.
    j = 1
    while j < K:
        c_mult = c_mult + c_mult.rotate(j)
        j *= 2
        
    # 3. Add the broadcasted plaintext bias
    bias = hc.Plain([B])
    z = c_mult + bias
    
    return z

if __name__ == "__main__":
    # Compile and save the trace for the THEMIS runtime scheduler
    modName = hc.save("traced", "traced")
    print("Saved:", modName)