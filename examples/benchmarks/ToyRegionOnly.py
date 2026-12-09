import hecate as hc


# 3 regions to test region formation


@hc.func("c")
def ToyRegionOnly(a):
    a = a + a       # add   (region member 0)
    a = a + 1       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region)

    #regions 2 and 3 are identical, compiler should prioritize this

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region)


    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region)

    a = a + 2       # add   (region member 0)
    a = a + 3       # addcp (region member 1)
    a = a + a       # add   (region member 2)
    a = a + a       # add   (region member 3)
    a = a * a       # mul/relin   (region member 4 and end of region)
    return a


modName = hc.save("traced", "traced")
print(modName)
