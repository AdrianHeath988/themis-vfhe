import hecate as hc


@hc.func("c,c")
def ToyAdd(a, b):
    return a + b


modName = hc.save("traced", "traced")
print(modName)
