import hecate as hc



@hc.func("c")
def ToyRotate(a):
    return a + a.rotate(1)


modName = hc.save("traced", "traced")
print(modName)
