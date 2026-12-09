import hecate as hc




@hc.func("c")
def ToyRegionSmall(a):
    a = a.rotate(1)  # rotate — a Galois key-switch, outside both regions

    a = a + a       # add    (region member 0)
    a = a + 1       # addcp  (region member 1)
    a = a + a       # add    (region member 2)
    a = a * a       # mul/relin — ends region 1

    a = a + 2       # addcp  (region member 0)
    a = a + a       # add    (region member 1)
    a = a + a       # add    (region member 2)
    a = a * a       # mul/relin — ends region 2
    return a


modName = hc.save("traced", "traced")
print(modName)
