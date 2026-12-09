import hecate as hc

# =====================================================================
# Benchmark: zkOpenFHE Standard Logistic Regression Inference
# Tests SIMD slot batching for 512 features and a depth-3, 
# degree-eight polynomial approximation of the sigmoid function.
# =====================================================================

def sum_512_elements(data):
    # Logarithmic reduction to sum 512 SIMD slots.
    # 512 features requires exactly log2(512) = 9 rotations.
    for i in range(9):
        rot = data.rotate(1 << (8 - i))
        data = data + rot
    return data

@hc.func("c,c")
def StandardLogRegInference(x_data, weights):
    # 1. Feature dot product: SIMD element-wise multiplication
    wx = x_data * weights

    # 2. Sum the 512 slots into a single value using homomorphic rotations
    dot_product = sum_512_elements(wx)
    z = dot_product + hc.Plain([0.01])

    
    u = z * z

    acc = hc.Plain([-0.0000002]) + z * hc.Plain([0.00000001])   # c7 + c8*z
    acc = acc * u + hc.Plain([0.00004])                          # + c5
    acc = acc * u + hc.Plain([-0.00159])                         # + c3
    acc = acc * u + hc.Plain([0.15012])                          # + c1
    prediction = acc * z + hc.Plain([0.5])                       # + c0

    return prediction


if __name__ == "__main__":
    # Compile and save the trace for the THEMIS runtime scheduler
    modName = hc.save("traced", "traced")
    print("Saved:", modName)