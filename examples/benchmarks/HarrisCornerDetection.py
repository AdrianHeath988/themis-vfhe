import hecate as hc 
import sys


def sqrt(x) :
    # NOT CURRENTLY CALLED by HarrisCornerDetection, which is why this benchmark
    # verifies with 0 incommensurate adds. Kept in Horner form so it stays safe if
    # anyone wires it back in: the previous shape summed term1 (depth D+1),
    # term2 (D+2) and term4 (D+3), i.e. two ct+ct adds between values of differing
    # true scale, which the verifier rejects. See SobelFilter.py.
    t = x * hc.Plain([0.173])        # mulcp
    t = t + hc.Plain([-1.098])       # addcp  (ct + plaintext)
    t = t * x                        # mulcc
    t = t + hc.Plain([2.214])        # addcp  (ct + plaintext)
    return t * x                     # mulcc

def sum_elements(data):
    i = 4096
    for i in range(12):
        rot = data.rotate(1<<i)
        data += rot

    return data

def SobelFilter (image) :
    F = [[-1, 0.00001, 1], [-2, 0.00001, 2], [-1, 0.00001, 1]]
    for i in range(3) : 
        for j in range(3) : 
            rot = image.rotate(i*64+j)
            h = rot * hc.Plain([F[i][j]])
            v = rot * hc.Plain([F[j][i]])
            first = i == 0 and j == 0
            Ix = h if first else Ix + h
            Iy = v if first else Iy + v
    Ix2 = Ix*Ix
    Iy2 = Iy*Iy
    IxIy =Ix*Iy
    return Ix2, Iy2, IxIy;

@hc.func("c")
def HarrisCornerDetection (image) :
    IxIx, IyIy, IxIy = SobelFilter(image)
    for i in range(3):
        for j in range(3):
            rot_Ix2 = IxIx.rotate(i*64+j)
            rot_Iy2 = IyIy.rotate(i*64+j)
            rot_IxIy = IxIy.rotate(i*64+j)
            first = i == 0 and j == 0
            Mxx = rot_Ix2 if first else Mxx + rot_Ix2
            Myy = rot_Iy2 if first else Myy + rot_Iy2
            Mxy = rot_IxIy if first else Mxy + rot_IxIy
           
    trace = Mxx + Myy 
    det = Mxx * Myy
    mMxy = - Mxy
    mMxy = mMxy * Mxy
    det = det + mMxy
    trace2 = trace * trace
    lamda = hc.Plain([-0.1]) * trace2
    r = det + lamda
    
    return r

            
modName = hc.save("traced", "traced")
print (modName)
