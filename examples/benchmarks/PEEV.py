import hecate as hc
import sys

# PEEV evaluated dot products of sizes 8, 16, and 32.
K = int(sys.argv[1]) if len(sys.argv) > 1 else 32

# Generate a signature for 2K separate ciphertexts (e.g., "c,c,c,c...")
signature = ",".join(["c"] * (2 * K))

@hc.func(signature)
def PEEV_Unbatched_DotProduct(*args):
    # Split the incoming separate ciphertexts into X and W vectors
    X = args[:K]
    W = args[K:]
    
    # 1. First pairwise multiplication (Depth-1)
    result = X[0] * W[0]
    
    # 2. Loop through and add the remaining pairwise products
    # This entirely avoids .rotate() operations!
    for i in range(1, K):
        product = X[i] * W[i]
        result = result + product
        
    return result

if __name__ == "__main__":
    modName = hc.save("traced", "traced")
    print("Saved:", modName)