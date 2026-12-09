package main

// Reads the SHARED prime catalog (include/vfhe/prime_catalog.json) — the same
// contract the SEAL backend and the lattice-zksnark prover use — and picks the
// prover-bound provable chain. Because Lattigo's ParametersLiteral accepts
// explicit Q/P prime lists, we pin the ciphertext modulus chain to EXACTLY these
// primes, so a captured trace limb carries a catalog prime the prover has a
// precompiled field for (mirrors SEAL's pick_provable_chain).

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
)

type catalogSlot struct {
	ID       string `json:"id"`
	Role     string `json:"role"`
	BitWidth int    `json:"bit_width"`
	Value    string `json:"value"` // decimal string (can exceed int range in JSON)
}

type catalogFile struct {
	Active struct {
		NLog2           int `json:"N_log2"`
		QCount          int `json:"q_count"`
		RescalingFactor int `json:"rescaling_factor"`
		LevelUpperBound int `json:"level_upper_bound"`
	} `json:"active"`
	Slots []catalogSlot `json:"slots"`
}

// envInt returns the integer value of env var `name`, or `def` if unset/invalid.
// envOn is the Go half of the tri-state flag contract used across the vFHE path
// (see vfhe_env_on in r1cs_lattice_snark_common.hpp). Optimizations ship enabled
// and the env var exists to turn them OFF for benchmarking/debugging:
//
//	unset                     -> def (normally true)
//	"0"/"false"/"off"/"no"/"" -> false
//	anything else (incl. "1") -> true
func envOn(name string, def bool) bool {
	switch os.Getenv(name) {
	case "":
		return def
	case "0", "false", "off", "no":
		return false
	default:
		return true
	}
}

func envInt(name string, def int) int {
	if s := os.Getenv(name); s != "" {
		if v, err := strconv.Atoi(s); err == nil {
			return v
		}
	}
	return def
}

func loadCatalog() (*catalogFile, error) {
	h := os.Getenv("HECATE")
	if h == "" {
		return nil, fmt.Errorf("HECATE env var not set (need it to find prime_catalog.json)")
	}
	p := filepath.Join(h, "include", "vfhe", "prime_catalog.json")
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, fmt.Errorf("reading catalog %s: %w", p, err)
	}
	var c catalogFile
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("parsing catalog: %w", err)
	}
	return &c, nil
}

// provableChain picks the first qCount Q slots of bit-width qBits (in catalog
// order) plus one P slot (preferring bit-width qBits). All catalog primes are
// NTT-friendly up to N=65536, so the same custom prover-bound primes serve both
// the small provable regime (N=4096, 6x 28-bit) and a larger-N regime (e.g.
// N=32768 with more 28-bit, or the 60-bit slots) — see HECATE_LATTIGO_* in
// createContext. Mirrors SEAL's pick_provable_chain but parameterized.
func qPoolOf(cat *catalogFile, bits int) ([]uint64, error) {
	var pool []uint64
	for _, s := range cat.Slots {
		if s.Role == "Q" && s.BitWidth == bits {
			v, e := strconv.ParseUint(s.Value, 10, 64)
			if e != nil {
				return nil, fmt.Errorf("slot %s bad value %q: %w", s.ID, s.Value, e)
			}
			pool = append(pool, v)
		}
	}
	return pool, nil
}

// stagePrimePool groups ALL catalog Q+P primes by bit-size, preserving catalog
// order (Q slots precede P slots, so a bit-size shared by Q-stage and P-stage
// primes lists the Q ones first). Fed to Lattigo's bootstrapping
// ParametersLiteral.StagePrimePool so the bootstrap stage primes
// (CoeffsToSlots / EvalMod / SlotsToCoeffs / P) are drawn from the catalog
// instead of auto-generated — making every bootstrap-chain prime catalog-bound.
// Residual primes are skipped by Lattigo (primesHave), and
// it only requests the bit-sizes its circuit needs, so extra sizes are inert.
func stagePrimePool(cat *catalogFile) (map[int][]uint64, error) {
	pool := map[int][]uint64{}
	for _, s := range cat.Slots {
		if s.Role != "Q" && s.Role != "P" {
			continue
		}
		v, e := strconv.ParseUint(s.Value, 10, 64)
		if e != nil {
			return nil, fmt.Errorf("slot %s bad value %q: %w", s.ID, s.Value, e)
		}
		pool[s.BitWidth] = append(pool[s.BitWidth], v)
	}
	return pool, nil
}

// provableChain builds the residual chain. q0Bits sizes the BOTTOM prime q0
// (Q[0], the one EvalMod reduces modulo during bootstrapping) independently:
// when q0Bits != qBits the chain is [q0Bits prime] ++ [qCount qBits primes], so
// the proof primes stay 28-bit while q0 can be a 60-bit bootstrap base. When
// q0Bits == qBits (default), it's a plain qCount-prime qBits chain.
func provableChain(cat *catalogFile, qCount, qBits, pCount, q0Bits int) (Q []uint64, P []uint64, err error) {
	qPool, err := qPoolOf(cat, qBits)
	if err != nil {
		return nil, nil, err
	}
	if pCount < 1 {
		pCount = 1
	}
	if q0Bits != qBits {
		q0Pool, e := qPoolOf(cat, q0Bits)
		if e != nil {
			return nil, nil, e
		}
		if len(q0Pool) == 0 {
			return nil, nil, fmt.Errorf("catalog has no %d-bit Q slot for q0", q0Bits)
		}
		// 60-bit q0 first (bottom), then the 28-bit computation primes.
		Q = append(Q, q0Pool[0])
	}
	// Keyswitching needs pCount special primes. The paper (§4.1.1) keeps them the
	// SAME small ~28-bit size as Q (the 128-bit proof budget caps limb bits), so
	// it uses MORE of them rather than larger ones. The catalog has few P-role
	// slots, so draw the first P from the P-role slot (prover-bound P0_28) and any
	// extra P primes from the Q pool BEYOND the qCount used for Q (disjoint).
	//
	// EXCEPT when the chain has an oversized q0. Hybrid key-switching decomposes Q
	// into digits of consecutive primes and divides by P; the noise it leaves behind
	// scales with (largest digit)/P. A 60-bit q0 puts 2^60 into digit 0, so a 2^30.9
	// P0_28 leaves ~2^42 of key-switch noise. That is invisible to relin (whose
	// ciphertext is at scale Delta^2 = 2^60, so 2^42/2^60 ~ 5e-6) but DESTROYS rotate
	// (at scale Delta = 2^30: 2^42/2^30 ~ 5.6e3 -- measured, rotate_isolation_test.go).
	// Adding more small P primes does NOT converge: each extra P prime merges more Q
	// primes into every digit, so digit_max grows as fast as P (measured: pCount
	// 1..5 => rms 5700, 2313, 1383, 787, 469).
	//
	// So when q0 is wider than the computation primes, P must be at least as wide as
	// q0. This costs the P factor its native 128-bit prover path (>31-bit limbs route
	// to the 256-bit big-int CPU field), but a 28-bit P simply cannot key-switch a
	// 60-bit-q0 chain -- and the bootstrap's own multi-P key-switch already runs on
	// 61-bit P primes for exactly this reason.
	if len(qPool) < qCount+(pCount-1) {
		return nil, nil, fmt.Errorf("catalog has %d %d-bit Q slots, need %d for Q + %d extra for P (regen tools/gen_prime_catalog.py)",
			len(qPool), qBits, qCount, pCount-1)
	}
	Q = append(Q, qPool[:qCount]...)

	// P must dominate the largest key-switch digit, which is >= q0.
	//
	// HECATE_LATTIGO_NARROW_P=1 SUPPRESSES that rule and forces the narrow P0_28
	// even on a 60-bit-q0 chain. This is a MEASUREMENT-ONLY escape hatch and it
	// produces NUMERICALLY WRONG ROTATIONS -- rotate rms ~5.6e3 (TestRotateBigP),
	// because a 2^30.9 P leaves ~2^42 of key-switch noise against a 2^30 rotate
	// scale. Never set it for a run whose FHE OUTPUT matters.
	//
	// Why it exists: the trace-free CRS keygen path derives P from
	// LatticeZKSink's active_p_prime(), which is hardcoded to the first 28-bit
	// role-P slot and is NOT chain-aware (its sibling chain_digit_prime() is).
	// On a hybrid q0_60 chain the prover therefore bakes u_bits_P=31 boards while
	// this function hands the trace a 61-bit P, so every key-switch key fails the
	// fnv_cs guard at load. Setting this var makes the runtime agree with the keys
	// instead of the reverse, which lets an already-generated 5 TB key store be
	// used for TIMING work without a 5-hour re-bake.
	//
	// The cost is a known, quantified bias, not an unknown: the two mod-down
	// bindings are 2*(u_bits_P-1)*N + 2*N constraints, so a 31-bit P board is
	// 983,040 constraints smaller than a 61-bit one -- 9.2% of a cap-8 key-switch
	// board. Prove times measured this way run ~9% LOW. That bias is common to
	// every arm of a compiler ablation, so RATIOS between arms survive it; absolute
	// prove seconds, Prove/FHE ratios and rms do NOT and must not be published.
	//
	// The real fix is to make active_p_prime() mirror the pMinBits rule below and
	// re-bake the key-switch keys. Do that when there is time for the re-bake.
	pMinBits := qBits
	if q0Bits > pMinBits && os.Getenv("HECATE_LATTIGO_NARROW_P") == "" {
		pMinBits = q0Bits
	}

	// First P: the NARROWEST role-P slot that is still >= pMinBits. For a uniform
	// 28-bit chain that is the prover-bound P0_28 (unchanged behaviour); once q0 is
	// 60-bit it becomes a 61-bit P.
	var pAny uint64
	var pBest uint64
	pBestBits := 1 << 30
	for _, s := range cat.Slots {
		if s.Role != "P" {
			continue
		}
		v, e := strconv.ParseUint(s.Value, 10, 64)
		if e != nil {
			continue
		}
		if pAny == 0 {
			pAny = v
		}
		if s.BitWidth >= pMinBits && s.BitWidth < pBestBits {
			pBest, pBestBits = v, s.BitWidth
		}
	}
	if pBest != 0 {
		P = append(P, pBest)
	}
	if len(P) == 0 {
		if pAny == 0 {
			return nil, nil, fmt.Errorf("catalog has no P slot")
		}
		P = append(P, pAny)
	}
	// Extra P primes from the unused tail of the Q pool (same ~28-bit size).
	for i := qCount; len(P) < pCount && i < len(qPool); i++ {
		P = append(P, qPool[i])
	}
	return Q, P, nil
}
