import hecate as hc


# To test our region optimization pass
@hc.func("c")
def ToyAllOps(a):
    a = a * 2
    a = a + 2
    a = a + a
    a = a + a
    a = a * a
    return a


modName = hc.save("traced", "traced")
print(modName)
