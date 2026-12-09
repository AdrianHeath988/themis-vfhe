import hecate as hc


@hc.func("c")
def ToyAddcp(a):
    return a + 0.5


modName = hc.save("traced", "traced")
print(modName)
