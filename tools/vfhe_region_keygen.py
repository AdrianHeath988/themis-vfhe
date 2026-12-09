#!/usr/bin/env python3
"""vfhe_region_keygen.py -- generate the REGION / UNIVERSAL CRS keys a
region_plan.json calls for (Phase 3 of the region-builder).

For each admitted region key and the universal key, this fires one
`vfhe_prove_tool <backend> --crs-only` per prime slot the key spans, building the
region/universal R1CS board (pbgen::gen_board_region / gen_board_universal) with NO
trace and baking + persisting the CRS under HECATE_CRS_PLAN_DIR.

It also prints PREDICTED (from the plan) vs ACTUAL (.crs file) sizes so the
CrsSizeModel calibration can be checked.

Topology-key format (parsed by LatticeZKSink gen_crs_region_universal):
  region:    REGION_<hash>_K_<k0-k1-..>_LIMB_<i>_<slot>
  universal: UNIVERSAL_LIMB_<i>_<slot>

usage: vfhe_region_keygen.py <region_plan.json> [--backend Lattigo] [--dry-run]
env:   HECATE_CRS_PLAN_DIR (default ~/.hevm/vfhe-region-plan), HECATE (repo root),
       HECATE_CRS_GPU (default 1), plus the Lattigo chain env for the run.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def slot_for_limb(i: int, q0_big: bool, q_slot_base: int = 14) -> str:
    # Mirrors MarkVFHETraces slotForLimb (bootstrap chain: q0 prepended).
    if q0_big:
        if i == 0:
            return "Q0_60"
        return f"Q{q_slot_base + i - 1}_28"
    return f"Q{q_slot_base + i}_28"


def topo_keys_for(key: dict):
    """Yield (limb, slot, topology_key) for every slot this key spans."""
    mod_count = key["mod_count"]
    q0_big = key["q0_big"]
    if key["kind"] == "universal":
        for i in range(mod_count):
            s = slot_for_limb(i, q0_big)
            yield i, s, f"UNIVERSAL_LIMB_{i}_{s}"
    else:
        h = key["crs_id"].replace("region_", "", 1)
        kinds = "-".join(key["member_op_kinds"])
        for i in range(mod_count):
            s = slot_for_limb(i, q0_big)
            yield i, s, f"REGION_{h}_K_{kinds}_LIMB_{i}_{s}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--backend", default="Lattigo")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hecate = os.environ.get("HECATE", str(Path.cwd()))
    tool = Path(hecate) / "build" / "bin" / "vfhe_prove_tool"
    plan_dir = os.environ.get(
        "HECATE_CRS_PLAN_DIR", str(Path.home() / ".hevm" / "vfhe-region-plan"))
    Path(plan_dir).mkdir(parents=True, exist_ok=True)

    plan = json.load(open(args.plan))
    keys = plan.get("keys", [])
    print(f"plan: {args.plan}")
    print(f"  {len(keys)} logical keys; plan_dir={plan_dir}")

    env = dict(os.environ)
    env["HECATE_CRS_PLAN_DIR"] = plan_dir
    env["HECATE_CRS_BACKEND"] = args.backend
    env["HECATE_CRS_GENONLY"] = "1"
    env.setdefault("HECATE_CRS_GPU", "1")
    # Lattigo chain (N=2^13 bootstrap chain) for the region boards' field setup.
    env.setdefault("HECATE_LATTIGO_LOGN", "13")
    env.setdefault("HECATE_LATTIGO_QCOUNT", "6")
    env.setdefault("HECATE_LATTIGO_QBITS", "28")
    env.setdefault("HECATE_LATTIGO_Q0BITS", "60")
    env.setdefault("HECATE_LATTIGO_PCOUNT", "1")
    env.setdefault("HECATE_LATTIGO_SCALE", "30")

    total_pred = 0
    total_actual = 0
    for key in keys:
        print(f"\n== {key['crs_id']} ({key['kind']}, mult={key['multiplicity']}, "
              f"members={key['member_op_kinds']}) pred={key['predicted_bytes']/1073741824:.2f}GB ==")
        total_pred += key["predicted_bytes"]
        for i, slot, topo in topo_keys_for(key):
            phys = f"{key['crs_id']}__{slot}"
            out = Path(plan_dir) / args.backend / f"{phys}.crs"
            if args.dry_run:
                print(f"   [dry] limb {i} {slot}: {topo}")
                continue
            r = subprocess.run(
                [str(tool), args.backend, "--crs-only", "1", topo],
                env=env, capture_output=True, text=True)
            ok = out.exists()
            sz = out.stat().st_size if ok else 0
            total_actual += sz
            tag = f"{sz/1073741824:.2f}GB" if ok else f"MISSING (rc={r.returncode})"
            print(f"   limb {i} {slot:8}: {tag}")
            if not ok:
                sys.stderr.write(r.stdout[-800:] + r.stderr[-800:] + "\n")
    if not args.dry_run:
        print(f"\nTOTAL predicted={total_pred/1073741824:.2f}GB  "
              f"actual={total_actual/1073741824:.2f}GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
