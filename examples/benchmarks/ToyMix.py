import hecate as hc



@hc.func("c,c")
def ToyMix(a, b):
    m = (a + b) * (a + b)
    n = m * 2.0
    return n + 0.5


modName = hc.save("traced", "traced")
print(modName)
