import hecate as hc 
import sys
import numpy as np


def roll(a, i) : 
    return a.rotate(i)

@hc.func("c")
def SobelFilter(lena_array) :

    F = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Ix = 0
    Iy = 0
    for i in range(3) : 
        for j in range(3) : 
            rot = roll (lena_array, i*64 +j)
            h = rot * F[i][j]
            v = rot * F[j][i]
            Ix = Ix + h
            Iy = Iy + v
    Ix2 = Ix * Ix 
    Iy2 = Iy * Iy 
    c = Ix2 + Iy2
    # HORNER FORM, and it must stay that way. The direct expansion
    #     d = c*c*c*0.173 - c*c*1.098 + c*2.214
    # sums terms produced at THREE different multiplicative depths (D+3, D+2,
    # D+1). A ct+ct add whose operands have different rescale histories is
    # incommensurate -- their true scales differ, so the sum is not the one the
    # program asked for -- and the verifier rejects it. Measured on that form:
    # "21 ct+ct add(s) checked, 2 incommensurate" -> REJECT.
    # Horner makes every addition ciphertext + PLAINTEXT, which can never
    # disagree. Same polynomial, same depth (D+3), and one fewer mulcc.
    t = c * hc.Plain([0.173])        # mulcp
    t = t + hc.Plain([-1.098])       # addcp  (ct + plaintext)
    t = t * c                        # mulcc
    t = t + hc.Plain([2.214])        # addcp  (ct + plaintext)
    d = t * c                        # mulcc
    return d


modName = hc.save("traced", "traced")
print (modName)
