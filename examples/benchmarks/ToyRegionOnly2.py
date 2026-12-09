import hecate as hc



@hc.func("c")
def ToyRegionOnly2(a):
    a = a + a       # add   (region member 0)
    a = a + 1       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 1)

    # regions 2..12 are identical, compiler should prioritize this

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 2)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 3)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 4)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 5)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 6)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 7)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 8)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 9)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region 10)



    return a


modName = hc.save("traced", "traced")
print(modName)
