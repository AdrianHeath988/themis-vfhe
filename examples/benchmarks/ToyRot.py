import hecate as hc



@hc.func("c")
def ToyRot(a):
    w = a + a.rotate(1)
    return w


modName = hc.save("traced", "traced")
print(modName)
