import hecate as hc


# Plaintext-ops only: mulcp + addcp (no mul/relin/rotate), shallow so eva
# compiles it bootstrap-free and ops run at healthy descending levels.
@hc.func("c")
def ToyPlain(a):
    b = a * 2.0
    c = b + 0.5
    return c


modName = hc.save("traced", "traced")
print(modName)
