import hecate as hc


@hc.func("c")
def ToyReuse(a):
    def block(x):
        r = x.rotate(1)  # boundary; the block consumes ONLY r (not x directly), so
        y = r + 2        # addcp (region member)  the only wire between consecutive
        y = y + r        # add   (region member)  blocks crosses the rotate boundary,
        return y         #                        keeping each block a SEPARATE region

    for _ in range(4):
        a = block(a)
    return a


modName = hc.save("traced", "traced")
print(modName)
