#!/usr/bin/env python3
"""Alias top-cap key-switch CRS keys across blueprint ladders.

A K=1 program names its key-switch keys without a bucket token
(rotate__Q0_60__off64__g1); a K=2 program whose TOP cap is the same length names
the identical board rotate__Q0_60__B8__off64__g1.  The board is the same R1CS --
same cap, same field, same gadgets -- so the multi-gigabyte .crs payload is
byte-for-byte reusable and only the name differs.

We therefore HARDLINK the payload and REWRITE the small companion meta with the
target crs_id.  The meta is not a formality: it carries `crs_id`, `fnv_cs`, and
the whole port map, and the port map embeds the crs_id in the evk[...] Global
port names.  Hardlinking it would leave an aliased key advertising its source's
name; rewriting makes the alias indistinguishable from a generated key.

fnv_cs is deliberately NOT rewritten. It hashes the constraint system, not the
name, so it must match -- and CrsDiskCache checks it before every load and
aborts on mismatch. That check is what makes this safe: if the two ladders'
top-cap boards ever stop being identical, every aliased key fails loudly at
prove time instead of silently proving the wrong statement.

  vfhe_alias_bucket_keys.py <crs_plan.json> <top_cap> <store_dir> [--backend Lattigo] [--dry]
"""
import json, os, sys, re

def main():
    plan, top, store = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    backend = "Lattigo"
    if "--backend" in sys.argv: backend = sys.argv[sys.argv.index("--backend")+1]
    dry = "--dry" in sys.argv
    d = os.path.join(store, backend)
    tok = "__B%d__" % top
    made = have = nosrc = 0
    for c in json.load(open(plan))["crs"]:
        tgt_id = c["crs_id"]
        if tok not in tgt_id: continue
        src_id = tgt_id.replace(tok, "__")
        tgt, src = os.path.join(d, tgt_id + ".crs"), os.path.join(d, src_id + ".crs")
        # The verifier's half of the key: <id>.vk beside <id>.crs (CrsDiskCache.h).
        tgt_vk, src_vk = tgt[:-len(".crs")] + ".vk", src[:-len(".crs")] + ".vk"
        if os.path.exists(tgt):
            if not dry and os.path.exists(src_vk) and not os.path.exists(tgt_vk):
                os.link(src_vk, tgt_vk)
            have += 1; continue
        if not os.path.exists(src) or not os.path.exists(src + ".meta"):
            nosrc += 1; continue
        if dry: made += 1; continue
        os.link(src, tgt)
        if os.path.exists(src_vk):
            os.link(src_vk, tgt_vk)
        meta = open(src + ".meta").read().replace(src_id, tgt_id)
        with open(tgt + ".meta.tmp", "w") as f: f.write(meta)
        os.replace(tgt + ".meta.tmp", tgt + ".meta")
        made += 1
    print("alias(top=%d): linked=%d already_present=%d no_source=%d%s"
          % (top, made, have, nosrc, "  [dry]" if dry else ""))
    return 0

if __name__ == "__main__":
    sys.exit(main())
