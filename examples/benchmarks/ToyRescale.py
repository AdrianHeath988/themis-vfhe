import hecate as hc


@hc.func("c,c")
def ToyRescale(a, b):
    t = a + b
    return t * t


modName = hc.save("traced", "traced")
print(modName)
