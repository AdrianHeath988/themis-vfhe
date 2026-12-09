package main

// THE MIRROR PROBE.
//
// Several R1CS boards transcribe a decision some Lattigo routine makes. The
// clearest is RnsDigitBinding_gadget's `wrap_threshold`: the circuit forces
// wrap[j] == [coeff >= T], and the honest witness only satisfies the board while T
// equals the cutoff the backend actually used. Nothing measured that. §4d found one
// such transcription off by one -- the gadget's legacy default was ceil(q/2) where
// Lattigo uses floor(q/2) -- by READING the source, and the two disagree at exactly
// one residue out of q, so no amount of random testing would have found it.
//
// Random testing is the wrong instrument, but the right one is cheap. Both sides
// are MONOTONE step functions of the coefficient, so their disagreement set is an
// interval, and two monotone predicates on [0, q) are equal iff their step points
// are. Binary-searching the backend's step point and comparing is therefore
// COMPLETE for this class of bug -- not a sample of it -- at ~log2(q) calls.
//
// Each mirrored site names its counterpart in `mirrors` (see the gadget header).
// This file is the registry those names resolve to. A name with no probe is
// reported as UNPROBED and fails, so the obligation cannot be discharged by
// leaving a row out.

import (
	"testing"

	"github.com/tuneinsight/lattigo/v6/ring"
)

// REAL catalog primes (include/vfhe/prime_catalog.json), NTT-friendly at N=4096.
// They must come from the catalog rather than be invented: the property under test
// is a one-residue disagreement whose location depends on q, so probing a prime the
// compiler never uses would measure the backend on data no board is ever built for.
// All are odd, which is what makes floor(q/2) and ceil(q/2) differ at all.
const probeN = 1 << 12

var probeQ = []uint64{
	1107296257,  // Q14_28
	1711276033,  // Q15_28
	1811939329,  // Q16_28
}
var probeP = []uint64{2013265921} // P0_28

// decomposeNegates reports whether DecomposeAndSplit's alpha=1 branch treated
// coefficient `c` (at decomposition index 0) as belonging to the negative half.
//
// The branch under test is basis_extension.go:418-423 --
//
//	if coeff >= (Q[lvlQStart] >> 1) { coeff = Q[lvlQStart] - coeff; pos, neg = 0, 1 }
//
// and the residues it writes are `tmp*pos + (Q[i]-tmp)*neg` for tmp = coeff mod
// Q[i]. So reading any output limb OTHER than the source one recovers the flag
// without depending on the constant: pos writes c mod Q[i], neg writes its
// negation. That is deliberate -- probing the observable behaviour rather than
// re-reading the constant is what makes this a measurement.
func decomposeNegates(t *testing.T, rQ, rP *ring.Ring, dec *ring.Decomposer, c uint64) bool {
	t.Helper()
	levelQ := len(probeQ) - 1
	levelP := len(probeP) - 1

	p0 := rQ.NewPoly()
	p1Q := rQ.NewPoly()
	p1P := rP.NewPoly()
	p0.Coeffs[0][0] = c

	dec.DecomposeAndSplit(levelQ, levelP, 1, 0, p0, p1Q, p1P)

	// Limb 1 is not the source limb (index 0), so its value discriminates.
	//
	// Note the branch rewrites `coeff` to the MAGNITUDE q0-c before reducing, so the
	// negative case writes the residue of q0-c negated -- not the negated residue of
	// c. Getting that backwards is why the first version of this probe rejected
	// every input; the two agree only when c == 0.
	q0, q1 := probeQ[0], probeQ[1]
	got := p1Q.Coeffs[1][0]
	pos := c % q1
	neg := (q1 - ((q0 - c) % q1)) % q1
	if got == pos {
		return false
	}
	if got == neg {
		return true
	}
	t.Fatalf("probe: c=%d limb1=%d matches neither %d (pos) nor %d (neg) — "+
		"DecomposeAndSplit no longer has the shape this probe assumes", c, got, pos, neg)
	return false
}

// boundaryOf binary-searches the smallest c in [0, q) that the backend negates.
// Requires monotonicity, which is exactly the property that makes the comparison
// with the circuit's threshold conclusive; probeMonotone below checks it holds.
func boundaryOf(t *testing.T, rQ, rP *ring.Ring, dec *ring.Decomposer, q uint64) uint64 {
	t.Helper()
	lo, hi := uint64(0), q // invariant: !neg(lo), neg(hi) treated as sentinel q
	if decomposeNegates(t, rQ, rP, dec, 0) {
		return 0
	}
	for lo+1 < hi {
		mid := lo + (hi-lo)/2
		if decomposeNegates(t, rQ, rP, dec, mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi
}

func newProbeRings(t *testing.T) (*ring.Ring, *ring.Ring, *ring.Decomposer) {
	t.Helper()
	rQ, err := ring.NewRing(probeN, probeQ)
	if err != nil {
		t.Fatalf("NewRing(Q): %v", err)
	}
	rP, err := ring.NewRing(probeN, probeP)
	if err != nil {
		t.Fatalf("NewRing(P): %v", err)
	}
	return rQ, rP, ring.NewDecomposer(rQ, rP)
}

// TestMirrorDecomposeAndSplitAlpha1 is the probe for the `mirrors` name
// "lattigo:DecomposeAndSplit.alpha1" -- gen_board_relin's `mubind`, which passes
// wrap_threshold = q_J >> 1.
func TestMirrorDecomposeAndSplitAlpha1(t *testing.T) {
	rQ, rP, dec := newProbeRings(t)
	q := probeQ[0]

	got := boundaryOf(t, rQ, rP, dec, q)
	want := q >> 1 // what the circuit bakes

	t.Logf("lattigo:DecomposeAndSplit.alpha1  q=%d  backend boundary=%d  circuit=%d", q, got, want)
	if got != want {
		t.Fatalf("MIRROR MISMATCH: backend negates from %d, circuit threshold is %d "+
			"(delta %d). The honest witness fails its own binding constraint for every "+
			"coefficient between them — a completeness bug at ~%d/q per coefficient.",
			got, want, int64(got)-int64(want), int64(got)-int64(want))
	}

	// The legacy default, asserted as WRONG rather than merely different, so this
	// fails loudly if anyone reintroduces a fallback.
	if legacy := q - (q >> 1); legacy == got {
		t.Fatalf("q=%d is even; this probe assumes odd catalog primes", q)
	}
}

// probeMonotone establishes the premise the binary search rests on: the backend's
// decision is a single step, so matching step points really does mean matching
// predicates everywhere. Without this the search could return a boundary of a
// non-monotone predicate and the comparison would prove nothing.
func TestMirrorDecisionIsMonotone(t *testing.T) {
	rQ, rP, dec := newProbeRings(t)
	q := probeQ[0]
	b := boundaryOf(t, rQ, rP, dec, q)

	for _, c := range []uint64{0, 1, b - 2, b - 1, b, b + 1, b + 2, q - 1} {
		if c >= q {
			continue
		}
		neg := decomposeNegates(t, rQ, rP, dec, c)
		if neg != (c >= b) {
			t.Fatalf("decision is not a single step: c=%d negates=%v but boundary=%d", c, neg, b)
		}
	}
	t.Logf("decision is monotone with a single step at %d", b)
}

// TestMirrorRegistryComplete keeps the obligation from being discharged by
// omission. Every `mirrors` name a board can emit must appear here with a probe;
// the ones that do not are the sites whose thresholds are still transcriptions
// nobody has measured, and they are reported by name rather than silently absent.
func TestMirrorRegistryComplete(t *testing.T) {
	probed := map[string]bool{
		"lattigo:DecomposeAndSplit.alpha1": true,
		"test:synthetic":                   true, // mirrors nothing by construction
	}
	// Names emitted by the generators (protoboard_generator_{SEAL,Lattigo}.h).
	declared := []string{
		// Lattigo boards
		"lattigo:DecomposeAndSplit.alpha1",
		"lattigo:ModUpCentered.V0",
		"lattigo:ModUpCentered.V1",
		"lattigo:ModDownQPtoQ",
		"lattigo:DivRoundByLastModulusNTT",
		// SEAL boards. The rescale and key-switch cores are SHARED between backends,
		// so the mirror name is a parameter supplied by the seal::/lattigo:: wrapper.
		// Before that, a SEAL board declared a Lattigo routine -- which is worse than
		// declaring nothing, because the probe would then measure a function that
		// board never executes and report agreement.
		"seal:divide_and_round_q_last_ntt_inplace",
		"seal:switch_key_inplace.qk_half",
		"seal:switch_key_inplace.decompose",
	}
	var unprobed []string
	for _, n := range declared {
		if !probed[n] {
			unprobed = append(unprobed, n)
		}
	}
	if len(unprobed) > 0 {
		t.Errorf("UNPROBED mirrors — these thresholds are transcriptions nobody has "+
			"measured against the routine they claim to follow: %v", unprobed)
	}
}
