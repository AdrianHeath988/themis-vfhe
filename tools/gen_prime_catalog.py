#!/usr/bin/env python3
"""
Usage:
  python3 tools/gen_prime_catalog.py
  python3 tools/gen_prime_catalog.py --spec <path> --out-json <path> --out-header <path>
  python3 tools/gen_prime_catalog.py --check     # exit 1 if regen would change files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import yaml

GENERATOR_VERSION = "0.1"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_SPEC = HERE / "prime_catalog.spec.yaml"
DEFAULT_JSON = REPO / "include" / "vfhe" / "prime_catalog.json"
DEFAULT_HEADER = REPO / "include" / "vfhe" / "PrimeCatalogGenerated.h"
DEFAULT_PROFILE = REPO / "profiled_SEAL_CPU.json"


# ---------- Miller-Rabin primality (deterministic for n < 3,317,044,064,679,887,385,961,981) ----------
# Witnesses from https://oeis.org/A014233; covers everything that fits in 64 bits.
_MR_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_WITNESSES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


# ---------- Prime picking ----------

def _generate_ntt_primes(bit_width: int, max_2N: int, count: int,
                         exclude: set[int]) -> list[int]:
    if bit_width < 2 or bit_width > 60:
        raise ValueError(f"bit_width {bit_width} out of supported range (2..60)")
    top = (1 << bit_width) - 1
    bottom = 1 << (bit_width - 1)
    # First candidate is the largest p < 2^bit_width with p == 1 mod max_2N.
    # i.e. p = top - ((top - 1) mod max_2N)
    p = top - ((top - 1) % max_2N)
    found: list[int] = []
    while p >= bottom and len(found) < count:
        if p not in exclude and _is_prime(p):
            found.append(p)
        p -= max_2N
    if len(found) < count:
        raise RuntimeError(
            f"Cannot find {count} NTT-friendly {bit_width}-bit primes for "
            f"2N={max_2N}; only found {len(found)}. Widen the bit bucket or "
            f"lower max(N_options).")
    return found


# ---------- Catalog construction ----------

# Key-switch maintenance-key cost model (computing_num_relin_keys_FOR_PAPER.md).
# name -> (yaml default, lower bound, upper bound). The bounds are sanity rails,
# not tuning advice: a zero gamma makes the board size cap-independent and the
# knee L0 = sqrt(alpha/gamma) infinite, so every K collapses to 1; a zero
# bandwidth divides by zero in T(K). Failing here beats failing in the compiler.
_MAINT_COST_MODEL = {
    "maint_board_alpha_gb":           (7.8,   0.0,      1e6),
    "maint_board_gamma_gb":           (0.175, 1e-9,     1e6),
    "maint_host_residency_gb":        (300.0, 1e-9,     1e9),
    "maint_reserved_host_gb":         (57.0,  0.0,      1e9),
    "maint_residency_slack":          (1.1,   1.0,      2.0),
    # B and R are machine-wide, not maintenance-specific: both the key-switch
    # ladder and the region-key grouping are denominated against them, so they
    # carry no maint_ prefix. tau does keep it (it is per proof PATH, not per
    # machine) -- see the B/R block in prime_catalog.spec.yaml.
    "load_bandwidth_gbps":            (0.63,  1e-9,     1e6),
    "prove_bandwidth_gbps":           (2.29,  1e-9,     1e6),
    # phi, the fraction of a CRS load that concurrent proving hides. The gate
    # theta is R/B_eff with B_eff = B/(1-phi), so phi is where the calibration
    # lives and theta itself is derived below. phi -> 1 makes residency free and
    # theta zero, which would admit every rung; the upper rail keeps that off.
    "load_overlap_fraction":          (0.50,  0.0,      0.99),
    "maint_prove_fixed_s":            (10.9,  0.0,      1e6),
    # theta for REGION GROUPING, which is a separate number from the key-switch
    # ladder's because the two gates have OPPOSITE SIGN. A maintenance rung ADDS
    # keys to remove padding, so it is admitted while eta > theta and a LOWER theta
    # admits more. A region merge REMOVES a key at the cost of padding, so it is
    # admitted while eta < theta and a HIGHER theta admits more. One machine-wide
    # theta therefore cannot serve both: measured on LeNetSq8, grouping needs
    # theta >= 1.01 to fire at all while the paper's §4.3 maintenance benchmark
    # keeps its measured K=2 only below 0.894. Shipping one number picked the
    # ladder and left grouping dead in every workload evaluated. 0 = fall back to
    # the derived maintenance theta (the historical single-number behaviour).
    "region_waste_theta":             (0.0,   0.0,      1e6),
}


# Computed from the inputs above rather than typed: see _maint_cost_model. Listed
# so the header emitter knows to hand them to the template alongside the inputs.
_MAINT_DERIVED = ("maint_waste_threshold", "region_waste_theta_resolved")


def _maint_cost_model(active: dict) -> dict:
    out: dict[str, float] = {}
    for name, (default, lo, hi) in _MAINT_COST_MODEL.items():
        v = float(active.get(name, default))
        if not (lo <= v <= hi):
            raise ValueError(
                f"active.{name} = {v} is outside [{lo}, {hi}]. See the "
                f"maintenance cost-model block in prime_catalog.spec.yaml.")
        out[name] = v
    # theta is DERIVED, not typed: a rung's benefit is delta-Waste/R seconds and
    # its wall-clock cost (1-phi)*delta-W/B, so the threshold that compares them is
    # the ratio below. Deriving it is what keeps the shipped gate in agreement with
    # the B and R printed beside it -- typed independently, it drifted from them.
    out["region_waste_theta_resolved"] = (
        out["region_waste_theta"] if out["region_waste_theta"] > 0.0 else None)
    out["maint_waste_threshold"] = (
        out["prove_bandwidth_gbps"] * (1.0 - out["load_overlap_fraction"])
        / out["load_bandwidth_gbps"])
    if out["region_waste_theta_resolved"] is None:
        out["region_waste_theta_resolved"] = out["maint_waste_threshold"]
    if "maint_waste_threshold" in active:
        raise ValueError(
            "active.maint_waste_threshold is no longer an input: theta is derived "
            "as R*(1-phi)/B from prove_bandwidth_gbps, load_bandwidth_gbps and "
            "load_overlap_fraction. Delete the key and tune "
            "active.load_overlap_fraction instead; to sweep theta for a single "
            "run set HECATE_VFHE_MAINT_WASTE_THETA.")
    for gone, now in (("maint_load_bandwidth_gbps", "load_bandwidth_gbps"),
                      ("maint_prove_bandwidth_gbps", "prove_bandwidth_gbps")):
        if gone in active:
            raise ValueError(
                f"active.{gone} was renamed to active.{now}: B and R are "
                "machine-wide and shared with the region cost model, so they no "
                "longer carry the maint_ prefix.")
    if "maint_load_bandwidth_slow_gbps" in active:
        raise ValueError(
            "active.maint_load_bandwidth_slow_gbps was removed: the post-thrash "
            "load rate is no longer modelled. A ladder that thrashes is rejected "
            "by the residency gate, so the slow rate only ever changed the "
            "reported T(K) of configurations already rejected.")
    if "vram" in active:
        raise ValueError(
            "active.vram was removed: the region-builder no longer gates "
            "admission on a per-GPU CRS-key budget. The sweep that tuned it "
            "concluded maximal was always best, and the value it settled on was "
            "~1 TB against ~0.5 GB keys -- it never bound. The resource that does "
            "is host residency, which is a different quantity (a GPU holds one "
            "prime slot of a key; the host pages through all of them).")
    if "num_maintenance_keys" in active:
        raise ValueError(
            "active.num_maintenance_keys was removed: K is now DERIVED per "
            "program from the maint_* cost model (vfhe::maint_choose_caps). "
            "Delete the key; to pin a ladder for measurement set "
            "HECATE_VFHE_MAINT_FORCE_K at compile time.")
    return out


def _slot_id(role: str, index: int, bit_width: int) -> str:
    return f"{role}{index}_{bit_width}"


def _build_catalog(spec: dict, spec_hash: str) -> dict:
    n_options: Sequence[int] = list(spec["N_options"])
    for n in n_options:
        if n & (n - 1) != 0 or n < 4:
            raise ValueError(f"N_options must be powers of two >= 4; got {n}")
    max_n = max(n_options)
    max_2n = 2 * max_n

    slots: list[dict] = []
    seen_values: set[int] = set()

    def _emit(role: str, buckets: Sequence[dict]) -> None:
        idx = 0
        for bucket in buckets:
            bw = int(bucket["bit_width"])
            prover_bits = int(bucket.get("prover_field_bucket_bits", bw))
            primes_and_bindings: list[tuple[int, dict | None]] = []
            if "explicit_values" in bucket:
                for entry in bucket["explicit_values"]:
                    if isinstance(entry, dict):
                        p = int(entry["value"])
                        binding = {
                            "prover_base": entry["prover_base"],
                            "prover_params": entry["prover_params"],
                        }
                    else:
                        p = int(entry)
                        binding = None
                    if p <= 0 or p >= (1 << 64):
                        raise ValueError(f"explicit prime {p} out of uint64 range")
                    if not _is_prime(p):
                        raise ValueError(f"explicit value {p} is not prime")
                    if (p - 1) % max_2n != 0:
                        raise ValueError(
                            f"explicit prime {p} is not NTT-friendly for max 2N={max_2n}")
                    if p in seen_values:
                        raise ValueError(f"explicit prime {p} duplicates a previous slot")
                    primes_and_bindings.append((p, binding))
            else:
                count = int(bucket["count"])
                primes_and_bindings = [
                    (p, None) for p in _generate_ntt_primes(bw, max_2n, count, seen_values)
                ]
            for p, binding in primes_and_bindings:
                slot = {
                    "id": _slot_id(role, idx, bw),
                    "role": role,
                    "bit_width": bw,
                    # JSON numbers >2^53 lose precision; store value as a
                    # decimal string. Consumers parse it back as uint64.
                    "value": str(p),
                    "prover_field_bucket_bits": prover_bits,
                    "ntt_friendly_for_N": list(n_options),
                }
                if binding is not None:
                    slot["prover_binding"] = binding
                slots.append(slot)
                seen_values.add(p)
                idx += 1

    _emit("Q", spec.get("Q_buckets") or [])
    _emit("P", spec.get("P_buckets") or [])

    active = spec.get("active", {})
    return {
        "version": int(spec["version"]),
        "spec_source": "tools/prime_catalog.spec.yaml",
        "spec_sha256": spec_hash,
        "generator_version": GENERATOR_VERSION,
        "N_options": list(n_options),
        "active": {
            "N_log2": int(active["N_log2"]),
            "q_count": int(active["q_count"]),
            "rescaling_factor": int(active["rescaling_factor"]),
            # DERIVED, never read from the spec. A q_count-limb chain has levels
            # 0..q_count-1. This used to take the spec's hand-maintained
            # `level_upper_bound`, which _update_profile_json already ignored in
            # favour of the derived value -- so the C++ header and the backend
            # profile could disagree, and did: a spec with q_count 13 and a stale
            # level_upper_bound 2 emitted kLevelUpperBound = 2 while the profile
            # said 12. MarkVFHETraces reads ActiveConfig::kLevelUpperBound for its
            # chain length, so every mark was emitted for a 3-limb chain on a
            # 13-limb ciphertext and limbs 3..12 went unproved.
            "level_upper_bound": _derived_level_upper_bound(active),
            # Per-GPU CRS-key budget (MiB) for NON-maintenance (region/universal)
            # keys. Consumed by the vFHE region-builder pass: it is the per-GPU
            # ceiling on resident region-key bytes. Raise -> keys collapse toward
            # whole maximal regions; lower -> collapse toward the single universal
            # key. 0 = unset (treated as unbounded by consumers).
            # Prover processes to run per GPU. Proofs are single-threaded on the
            # host and only ~25-35% GPU-resident, so one-per-GPU leaves both the
            # GPUs and (on a many-core box) most cores idle. >1 interleaves the
            # host phases of several proofs behind one device. 0/1 = the old
            # one-per-GPU behaviour.
            "per_gpu_servers": int(active.get("per_gpu_servers", 1)),
            # Key-switch maintenance-key cost model. How many CRS keys the
            # relin/rotate family gets per prime slot is DERIVED per program from
            # these constants (vfhe::maint_choose_caps), never set by hand.
            **_maint_cost_model(active),
        },
        "slots": slots,
        "notes": spec.get("notes", "").strip(),
    }


# ---------- C++ header emission ----------

_HEADER_TEMPLATE = """// AUTO-GENERATED by tools/gen_prime_catalog.py from
// tools/prime_catalog.spec.yaml (spec SHA-256 prefix: {spec_hash_short}).
// DO NOT EDIT BY HAND. Regenerate by re-running the script.
#ifndef VFHE_PRIME_CATALOG_GENERATED_H
#define VFHE_PRIME_CATALOG_GENERATED_H

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace vfhe {{

enum class PrimeRole : std::uint8_t {{
  Q,  // ciphertext modulus chain
  P,  // key-switching auxiliary modulus
}};

struct PrimeSlot {{
  std::string_view id;
  PrimeRole role;
  std::uint8_t bit_width;
  std::uint8_t prover_field_bucket_bits;
  std::uint64_t value;
}};

inline constexpr std::string_view kPrimeCatalogSpecSha256 =
    "{spec_hash}";
inline constexpr std::uint32_t kPrimeCatalogVersion = {version}u;

// SINGLE SOURCE OF TRUTH for the active FHE config. Mirrors
// tools/prime_catalog.spec.yaml's `active:` block.
struct ActiveConfig {{
  static constexpr std::uint32_t kPolyDegreeLog2 = {N_log2}u;
  static constexpr std::uint64_t kPolyDegree = 1ULL << kPolyDegreeLog2;
  static constexpr std::uint32_t kQChainLength = {q_count}u;
  static constexpr std::uint32_t kRescalingFactor = {rescaling_factor}u;
  static constexpr std::uint32_t kLevelUpperBound = {level_upper_bound}u;
  // A q_count-limb chain has levels 0..q_count-1. MarkVFHETraces derives its
  // chain length from kLevelUpperBound, so a drift here silently emits marks for
  // a SHORTER chain than the ciphertext has and the surplus limbs go unproved --
  // which the verifier cannot detect, because the sidecar never asks for them.
  static_assert(kLevelUpperBound + 1u == kQChainLength,
                "kLevelUpperBound must be kQChainLength - 1");
  // Prover processes per GPU (ProverPool workers / scheduler servers). A proof is
  // single-threaded on the host and only ~25-35% GPU-resident, so 1 leaves the
  // device idle most of the wall clock; >1 interleaves several proofs' host
  // phases behind one GPU. Override at runtime with HECATE_PER_GPU_SERVERS.
  static constexpr std::uint32_t kPerGpuServers = {per_gpu_servers}u;
  // ---- KEY-SWITCH maintenance-key cost model -------------------------------
  // How many CRS keys the relin/rotate family gets per prime slot is DERIVED per
  // program from these constants by vfhe::maint_choose_caps
  // (include/vfhe/MaintenanceCostModel.h); it is not a configured number. The
  // COMPILER runs the model and publishes the chosen ladder to the prover through
  // HECATE_VFHE_MAINT_CAPS, because a program-aware ladder cannot be re-derived
  // from the catalog alone. Section numbers cite
  // computing_num_relin_keys_FOR_PAPER.md.
  //
  // Board size in GB at blueprint cap c:  size(c) = alpha + gamma*c^2   [§2.1]
  // Quadratic knee L0 = sqrt(alpha/gamma); two rungs are worth separating only
  // when their squared caps differ by at least L0^2.                    [§4.1]
  static constexpr double kMaintBoardAlphaGB = {maint_board_alpha_gb};
  static constexpr double kMaintBoardGammaGB = {maint_board_gamma_gb};
  // Host residency budget M (GB) and the non-key-switch bytes resident alongside
  // the ladder. MUST agree with the prover's HECATE_SCHED_HOST_GB.       [§2.2]
  static constexpr double kMaintHostResidencyGB = {maint_host_residency_gb};
  static constexpr double kMaintReservedHostGB = {maint_reserved_host_gb};
  // W(K) + reserved is admitted while <= slack * M. > 1 because the measured
  // optimum (K=2, 326 GB) exceeds M=300 yet wins by 30%.                 [§4.2]
  static constexpr double kMaintResidencySlack = {maint_residency_slack};
  // B and R: MACHINE bandwidths, shared by every CRS cost model (the key-switch
  // ladder and the region-key grouping), hence no Maint prefix. B is CRS load off
  // disk; R is prover throughput over board bytes.                        [§3]
  static constexpr double kLoadBandwidthGBps = {load_bandwidth_gbps};
  static constexpr double kProveBandwidthGBps = {prove_bandwidth_gbps};
  // Per-limb-proof prove time t(c) = tau + size(c)/R. tau is the part that does
  // not scale with the board (witness generation, GPU setup), and unlike B/R it
  // is per proof PATH -- a region cost model needs its own.               [§3]
  static constexpr double kMaintProveFixedS = {maint_prove_fixed_s};
  // phi: the fraction of a CRS load whose wall-clock cost concurrent proving
  // hides, so a rung's marginal residency cost is (1-phi)*delta-W/B.       [§4.1]
  static constexpr double kLoadOverlapFraction = {load_overlap_fraction};
  // theta: a rung is worth its residency only if it removes more than theta GB of
  // zero padding per GB of key it makes resident. THIS is what decides K; the
  // residency budget above is a safety cap and K* is reported only.       [§4.1]
  //
  // DERIVED, not configured:  theta = R * (1 - phi) / B  = R / B_eff. Benefit is
  // delta-Waste/R seconds, cost (1-phi)*delta-W/B seconds; theta is the ratio at
  // which they trade. Tune it through load_overlap_fraction in the spec, or
  // override for one run with HECATE_VFHE_MAINT_WASTE_THETA.
  static constexpr double kMaintWasteTheta = {maint_waste_threshold};
  // theta for REGION GROUPING. Separate from kMaintWasteTheta because the gates
  // run in opposite directions: the ladder admits a rung while eta > theta (lower
  // theta = more keys), grouping admits a merge while eta < theta (higher theta =
  // fewer keys). Not derived from B and R -- the region model's benefit and cost
  // are both CRS bytes, so there is no seconds-to-seconds ratio to derive it from;
  // it is a policy knob for how much padded proving a saved key is worth. Set
  // active.region_waste_theta; 0 there falls back to kMaintWasteTheta. Override
  // for one run with HECATE_VFHE_REGION_THETA.
  static constexpr double kRegionWasteTheta = {region_waste_theta_resolved};
}};

inline constexpr PrimeSlot kPrimeCatalog[] = {{
{slot_entries}
}};

inline constexpr std::size_t kPrimeCatalogSize =
    sizeof(kPrimeCatalog) / sizeof(kPrimeCatalog[0]);

// Returns nullptr if no slot with the given id exists.
inline constexpr const PrimeSlot* find_slot(std::string_view id) {{
  for (std::size_t i = 0; i < kPrimeCatalogSize; ++i) {{
    if (kPrimeCatalog[i].id == id) return &kPrimeCatalog[i];
  }}
  return nullptr;
}}

// X-macro listing all prover-bound slots. Consumers (e.g. LatticeZKSink)
// expand this to instantiate per-slot dispatch logic without re-encoding
// the (prime_value, prover_base, prover_params) mapping. Each invocation
// receives: X(slot_id_str, prime_value, prover_base_class, prover_params_class).
// Editing tools/prime_catalog.spec.yaml + re-running gen_prime_catalog.py
// is the only place this mapping is authored.
#define VFHE_FOREACH_PROVER_BOUND_SLOT(X) \\
{prover_bound_xmacro}

}}  // namespace vfhe

#endif  // VFHE_PRIME_CATALOG_GENERATED_H
"""


def _emit_header(catalog: dict) -> str:
    rows = []
    bound_rows = []
    for slot in catalog["slots"]:
        rows.append(
            f'    {{"{slot["id"]}", PrimeRole::{slot["role"]}, '
            f'{slot["bit_width"]}, {slot["prover_field_bucket_bits"]}, '
            f'{slot["value"]}ULL}},'
        )
        binding = slot.get("prover_binding")
        if binding is not None:
            bound_rows.append(
                f'    X("{slot["id"]}", {slot["value"]}ULL, '
                f'{binding["prover_base"]}, {binding["prover_params"]})'
            )
    a = catalog["active"]
    xmacro = " \\\n".join(bound_rows) if bound_rows else "    /* no prover-bound slots */"
    return _HEADER_TEMPLATE.format(
        spec_hash=catalog["spec_sha256"],
        spec_hash_short=catalog["spec_sha256"][:12],
        version=catalog["version"],
        N_log2=a["N_log2"],
        q_count=a["q_count"],
        rescaling_factor=a["rescaling_factor"],
        level_upper_bound=a["level_upper_bound"],
        per_gpu_servers=max(1, int(a.get("per_gpu_servers", 1))),
        # Cost-model constants are emitted as C++ doubles; repr() keeps enough
        # digits to round-trip and always prints a decimal point, so the literals
        # stay `double` rather than silently becoming int.
        **{k: repr(float(a[k]))
           for k in (*_MAINT_COST_MODEL, *_MAINT_DERIVED)},
        slot_entries="\n".join(rows) if rows else "    // (empty catalog)",
        prover_bound_xmacro=xmacro,
    )


def _derived_level_upper_bound(active: dict) -> int:
    """levels 0..q_count-1. The spec's `level_upper_bound` is advisory only."""
    lub = int(active["q_count"]) - 1
    declared = active.get("level_upper_bound")
    if declared is not None and int(declared) != lub:
        print(
            f"  note: spec level_upper_bound={declared} is stale; deriving "
            f"{lub} from q_count={active['q_count']} for BOTH the header and "
            f"the profile",
            file=sys.stderr,
        )
    return lub


def _update_profile_json(path: Path, active: dict) -> None:
    """Update only the fields derived from active config; preserve tables."""
    if not path.exists():
        return
    with path.open() as f:
        cfg = json.load(f)
    cfg["polynomialDegree"] = 1 << active["N_log2"]
    cfg["rescalingFactor"] = active["rescaling_factor"]
    cfg["levelLowerBound"] = 0
    # DERIVED from q_count, not read from the spec.
    #
    # A q_count-limb chain has levels 0..q_count-1, so the upper bound is not an
    # independent knob -- but it used to be a hand-maintained `level_upper_bound`
    # field, and a hand-maintained field drifts. It sat at 7 (correct for the 8-limb
    # 2^14 chain) while the spec said q_count: 6, and compiling Atapoor against that
    # mismatch produced rms 1319 instead of 2e-06: the plan reserved levels the chain
    # does not have. Deriving it makes a ring switch a two-line spec edit that cannot
    # leave this behind.
    level_ub = active["q_count"] - 1
    declared = active.get("level_upper_bound")
    if declared is not None and declared != level_ub:
        print(
            f"  note: spec level_upper_bound={declared} disagrees with q_count="
            f"{active['q_count']} (levels 0..{level_ub}); using {level_ub}",
            file=sys.stderr,
        )
    cfg["levelUpperBound"] = level_ub
    cfg["bootstrapLevelLowerBound"] = 0
    cfg["bootstrapLevelUpperBound"] = level_ub
    with path.open("w") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")


# ---------- Driver ----------

def _spec_hash(spec_bytes: bytes) -> str:
    return hashlib.sha256(spec_bytes).hexdigest()


def _load_spec(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    spec = yaml.safe_load(raw)
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return spec, _spec_hash(raw)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    p.add_argument("--out-header", type=Path, default=DEFAULT_HEADER)
    p.add_argument("--out-profile", type=Path, default=DEFAULT_PROFILE)
    p.add_argument("--check", action="store_true",
                   help="Exit 1 if regenerated outputs differ from committed files.")
    args = p.parse_args(argv)

    spec, spec_hash = _load_spec(args.spec)
    catalog = _build_catalog(spec, spec_hash)
    json_text = json.dumps(catalog, indent=2, sort_keys=False) + "\n"
    header_text = _emit_header(catalog)

    if args.check:
        ok = True
        for path, text in ((args.out_json, json_text), (args.out_header, header_text)):
            current = path.read_text() if path.exists() else ""
            if current != text:
                print(f"OUT OF DATE: {path}", file=sys.stderr)
                ok = False
        if not ok:
            print("Re-run: python3 tools/gen_prime_catalog.py", file=sys.stderr)
            return 1
        print(f"OK: catalog up to date ({len(catalog['slots'])} slots)")
        return 0

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_header.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text)
    args.out_header.write_text(header_text)
    _update_profile_json(args.out_profile, catalog["active"])
    print(f"Wrote {args.out_json} and {args.out_header} "
          f"({len(catalog['slots'])} slots); updated {args.out_profile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
