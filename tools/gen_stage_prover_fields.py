#!/usr/bin/env python3
"""Generate lattice-zksnark prover-field code (Phase A3) for the bootstrap stage
primes from tools/bootstrap_stage_primes.txt. Emits three artifacts:

  1. circ_lattice_params.hpp classes  (B60FpParamsBaseSN + B60CbigSN)
  2. common.hpp root-of-unity branches (Fp_b60_template_pp::init_public_params)
  3. a spec mapping prime -> (prover_base, prover_params) for the catalog spec

All stage primes use the BIG-INT SNARK ring (q_int = 0 sentinel) like q0/B60Cbig;
security (n, width, b_int) is shared, only q_log = bitsize+90 varies per size.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "tools" / "bootstrap_stage_primes.txt"
B_INT = "590679829335140766631067648"


def parse():
    primes = []  # (p, bw, twoadic, gen, root, q_log)
    cur = None
    for line in TABLE.read_text().splitlines():
        m = re.match(r"\s+(\d+)\s+bw=(\d+)\s+2adic=(\d+)\s+gen=(\d+)\s+q_log=(\d+)", line)
        if m:
            cur = [int(m.group(1)), int(m.group(2)), int(m.group(3)),
                   int(m.group(4)), None, int(m.group(5))]
            continue
        m = re.match(r"\s+root_of_unity=(\d+)", line)
        if m and cur:
            cur[4] = int(m.group(1))
            primes.append(tuple(cur))
            cur = None
    # de-dup (the 60-bit reused set may overlap nothing, but be safe), keep order
    seen = set()
    out = []
    for t in primes:
        if t[0] in seen:
            continue
        seen.add(t[0])
        out.append(t)
    return out


def main():
    primes = parse()
    classes, branches, mapping = [], [], []
    for i, (p, bw, s, g, root, q_log) in enumerate(primes, 1):
        base = f"B60FpParamsBaseS{i}"
        params = f"B60CbigS{i}"
        classes.append(f"""    // stage prime ({bw}-bit, 2-adicity {s}, q_log {q_log})
    class {base} {{
    public:
        static constexpr const uint32_t tau = 5;
        static constexpr const uint64_t p_int = {p}ULL;
    }};
    class {params} : public {base} {{
    public:
        static constexpr const uint32_t n = 8192;
        static constexpr const uint64_t q_log = {q_log};
        static constexpr const uint128_t q_int = 0;
        static constexpr const uint128_t rescale_q = 0;
        static constexpr const uint32_t query_num = 12;
        static constexpr const uint128_t b_int = {B_INT}_U128T;
        static constexpr const uint32_t pt_dim = query_num * query_size;
        static constexpr const double width = 18.0;
    }};""")
        branches.append(f"""        else if constexpr (ParamsBase::p_int == {p}ULL) {{ // {bw}-bit stage
            Fp_type::s = {s};
            Fp_type::multiplicative_generator = Fp_type({g});
            Fp_type::root_of_unity = Fp_type((unsigned __int128){root}ULL);
        }}""")
        mapping.append((p, base, params))

    (ROOT / "tools" / "_stage_classes.hpp.inc").write_text("\n".join(classes) + "\n")
    (ROOT / "tools" / "_stage_branches.hpp.inc").write_text("\n".join(branches) + "\n")
    with open(ROOT / "tools" / "_stage_spec_mapping.txt", "w") as f:
        for p, base, params in mapping:
            f.write(f"{p} {base} {params}\n")
    print(f"generated {len(primes)} stage prover fields")
    for p, base, params in mapping:
        print(f"  {p} -> {base} / {params}")


if __name__ == "__main__":
    main()
