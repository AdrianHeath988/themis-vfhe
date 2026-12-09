package main

// PORT-MAP PROBE for the multi-P key-switch (MPKS / MPKSD / MPKSC).
//
// WHY THIS EXISTS. The multi-P key-switch board publishes its digits as Advice
// (`modup_in`, justified by the Shared `dbits`) and nothing ties them to the
// polynomial being switched: `RelinMultiPLayout` has no `target` region, and the
// board has no diagonal case. So a prover may choose the digits freely, compute
// honestly from them, and satisfy every per-factor proof, every Shared net and
// every declared edge. The circuit relin does not have this hole -- `mu_gs_diag`
// constrains the diagonal digit against the target and §4 named its bits
// `mubind.<fi>` so they land on the net the other factors restate.
//
// The fix is the same shape: the board ALREADY computes
// `operands[di] = NTT(modup_in[di])`, and at an in-group factor fi that wire IS
// the switched polynomial's limb in NTT form -- which is what flushKS's own
// OP-TO-OP check already compares against the producing mod-down. Publishing it as
// a Boundary `in` port binds the digit through constraints that already exist.
//
// WHAT BLOCKS WRITING THAT PORT, and what this probe measures. The net grammar
// matches a consumer's `in<slot>.<comp>` to a producer's `out.<comp>` BY COMPONENT
// INDEX, and the decomposed polynomial is component 1 for a rotation but component
// 2 for a relin. Two facts have to be measured before the port can be named:
//
//   1. Which components of `c_in` are structurally zero, per flavour. `in0.1` is
//      already claimed by `cin_arr[1]`, so whether it is free depends on this.
//   2. Whether the slot-0 edge BINDS. flushKS declares both that edge and
//      `expectZeroPortsOf(sub, 0, "ks_c_in", ...)`, and those are mutually
//      exclusive: the zero records name `x<subop>:0.<comp>`, the net an `in` port
//      takes when it has NO producer. If the edge binds, the port resolves to
//      `v<P>.<comp>` instead and those records are [UNKNOWN]. It is self-consistent
//      only where every component of c_in is zero (the hoisted case), so the
//      non-hoisted flavours are the question.
//
// It also reports whether the diagonal digit's fingerprint matches a registered
// producer -- i.e. whether the port, once declared, would actually bind rather
// than land as an unpinnable endpoint.
//
// DIAGNOSTIC ONLY. Reads captured regions, writes nothing, changes no plan and no
// statement. Off unless HECATE_KS_PORTMAP_PROBE is set.

import (
	"fmt"
	"math/bits"
	"os"
	"sort"
	"strconv"
	"strings"
)

func ksPortMapProbeOn() bool { return os.Getenv("HECATE_KS_PORTMAP_PROBE") != "" }

// fnvQ0 is c0Commit's hash over ONE polynomial, so a value computed here is
// directly comparable to the commitments in edgeProducers (both are FNV-1a over
// the limb-0 residues reduced mod q0).
func fnvQ0(v []uint64, q0 uint64) uint64 {
	h := uint64(1469598103934665603)
	for _, x := range v {
		h = (h ^ (x % q0)) * 1099511628211
	}
	return h
}

// producerOfFP names the registered producing sub-op(s) for a commitment, which is
// what decides whether a port carrying that value would BIND or dangle.
func producerOfFP(s *modupSink, fp uint64) string {
	var subs []string
	seen := map[int]bool{}
	for _, p := range s.edgeProducers {
		if p.fp == fp && !seen[p.subOp] {
			seen[p.subOp] = true
			subs = append(subs, fmt.Sprintf("sub%d", p.subOp))
		}
	}
	if len(subs) == 0 {
		return "NO PRODUCER"
	}
	return strings.Join(subs, ",")
}

// alsoIn names the other captured regions holding a value. Needs HECATE_REGION_ID
// (regWhere is a no-op otherwise), so its absence is reported rather than read as
// "appears nowhere".
func alsoIn(fp uint64, self string) string {
	if !regionIDOn() {
		return " (set HECATE_REGION_ID to resolve regions)"
	}
	w := regWhere(fp, self)
	if len(w) == 0 {
		return " [in no other captured region]"
	}
	return " [also in: " + strings.Join(w, ", ") + "]"
}

// regWhereFull is regWhere with the index KEPT. regWhere deliberately strips it
// ("the REGION is the answer, not which slice of it"), but here the slice IS the
// answer: a ciphertext region is laid out [component][limb], so the index carries
// the producer's COMPONENT -- which is precisely what a consumer port has to name,
// because the net grammar matches `in<slot>.<comp>` to `out.<comp>` by component.
func regWhereFull(fp uint64, self string) []string {
	if !regionIDOn() {
		return nil
	}
	var out []string
	for _, e := range regIndex[fp] {
		if i := strings.IndexByte(e, '['); i > 0 && e[:i] != self {
			out = append(out, e)
		}
	}
	sort.Strings(out)
	return out
}

// producerComponentOf decodes "region[idx]" into the producing component, on the
// [component][limb] convention every captured ciphertext region follows. The
// diagonal being probed is limb 0, so an idx that is an exact multiple of the limb
// count is a clean decode and anything else means this region does not use that
// stride -- reported rather than assumed.
func producerComponentOf(entry string, limbs int) string {
	i := strings.IndexByte(entry, '[')
	j := strings.IndexByte(entry, ']')
	if i <= 0 || j <= i || limbs <= 0 {
		return "?"
	}
	idx, err := strconv.Atoi(entry[i+1 : j])
	if err != nil {
		return "?"
	}
	if idx%limbs != 0 {
		return fmt.Sprintf("idx=%d NOT a multiple of L=%d (different stride)", idx, limbs)
	}
	return fmt.Sprintf("comp %d (idx=%d, L=%d) => producer port out.%d",
		idx/limbs, idx, limbs, idx/limbs)
}

// ksPortMapProbe reports one captured multi-P key-switch. `prefix` is the sink
// region prefix the flush is draining ("ks_" for a rotation, "rl_" for a relin),
// which is also what distinguishes the two flavours whose component index differs.
func (vm *VM) ksPortMapProbe(s *modupSink, prefix string, meta []uint64,
	N, L, nP, d int) {
	if !ksPortMapProbeOn() || vm.btpEval == nil {
		return
	}
	if L <= 0 || nP <= 0 || d <= 0 || N <= 0 {
		return
	}
	Q := vm.btpEval.BootstrappingParameters.Q()
	if len(Q) == 0 {
		return
	}
	q0 := Q[0]

	// FLAVOUR. A relin does not permute and so carries no Galois element; a
	// rotation does. That is exactly the distinction the decomposed component
	// index turns on, and -- because crs_bootstrap_variant DROPS the _G token for
	// the split families -- it is also the distinction their crs_id currently
	// cannot express.
	kind, gal := "relin", uint64(0)
	if len(meta) >= 5 && meta[4] != 0 {
		kind, gal = "rotate", meta[4]
	}
	site := ""
	if len(meta) >= 8 {
		pfx := "c2s"
		if int(meta[7]) == 1 {
			pfx = "s2c"
		}
		site = fmt.Sprintf(" %s step=%d gs=%d", pfx, int(meta[5]), int(int64(meta[6])))
	}
	fmt.Fprintf(os.Stderr,
		"[ks-portmap] === %s%s prefix=%q gal=%d L=%d nP=%d d=%d F=%d\n",
		kind, site, prefix, gal, L, nP, d, L+nP)

	// (1) c_in per component: is it a structural zero, a real operand, or mixed?
	for c := 0; c < 2; c++ {
		zero, present := 0, 0
		for l := 0; l < L; l++ {
			v := s.m[msKey(prefix+"c_in", c*L+l)]
			if v == nil {
				continue
			}
			present++
			if allZero(v) {
				zero++
			}
		}
		verdict := "MIXED (some limbs zero, some not)"
		switch {
		case present == 0:
			verdict = "ABSENT (no limb captured)"
		case zero == present:
			verdict = "all-zero => a structural zero, in0." + fmt.Sprint(c) + " is FREE"
		case zero == 0:
			verdict = "all-nonzero => a real operand, in0." + fmt.Sprint(c) + " is TAKEN"
		}
		fmt.Fprintf(os.Stderr, "[ks-portmap]   c_in comp%d: %s (%d/%d captured limbs zero)\n",
			c, verdict, zero, present)
	}

	// (2) Does the slot-0 edge bind? Reported against comp0, which is what
	//     c0Commit fingerprints and therefore what the edge matches on.
	if v := s.m[msKey(prefix+"c_in", 0)]; v != nil {
		fp := fnvQ0(v, q0)
		prod := producerOfFP(s, fp)
		note := "edge BINDS => in0.* resolve to v<P>.*, so expectZeroPortsOf's " +
			"x<subop>:0.* records would be [UNKNOWN]"
		if prod == "NO PRODUCER" {
			note = "edge does NOT bind => in0.* stay x<subop>:0.*, so the zero records apply"
		}
		fmt.Fprintf(os.Stderr, "[ks-portmap]   c_in comp0 fp=%#016x producer=%s%s\n",
			fp, prod, alsoIn(fp, prefix+"c_in"))
		fmt.Fprintf(os.Stderr, "[ks-portmap]     => %s\n", note)
	} else {
		fmt.Fprintf(os.Stderr, "[ks-portmap]   c_in comp0 not captured\n")
	}

	// (3) The decomposed polynomial, as the board already holds it: for in-group Q
	//     factor fi the last NTT stage of modup_ntt[fi*d + fi/nP] is the switched
	//     input's limb fi in NTT form (flushKS's own OP-TO-OP check relies on this).
	//     Only fi = 0 is comparable to a producer commitment, because those are
	//     taken mod q0.
	last := bits.TrailingZeros(uint(N)) - 1
	if last < 0 {
		return
	}
	have, total := 0, 0
	for fi := 0; fi < L && fi < len(Q); fi++ {
		total++
		if s.m[stageKey(prefix+"modup_ntt", fi*d+fi/nP, last)] != nil {
			have++
		}
	}
	fmt.Fprintf(os.Stderr,
		"[ks-portmap]   diagonal digit (modup_ntt[fi*d+fi/nP], stage %d): %d/%d factors captured\n",
		last, have, total)

	diag := s.m[stageKey(prefix+"modup_ntt", 0, last)]
	if diag == nil {
		fmt.Fprintf(os.Stderr,
			"[ks-portmap]   fi=0 diagonal absent — cannot test whether the port would bind\n")
		return
	}
	dfp := fnvQ0(diag, q0)
	fmt.Fprintf(os.Stderr,
		"[ks-portmap]   fi=0 diagonal fp=%#016x producer=%s%s\n",
		dfp, producerOfFP(s, dfp), alsoIn(dfp, prefix+"modup_ntt"))

	// THE PORT NAME. Which component of the producing region carries this value is
	// what decides whether the new consumer port is `in0.1`, `in0.2` or something
	// else -- naming it wrong points the consumer at a net the producer never
	// publishes, which is a silent miscomparison rather than a loud failure.
	for _, e := range regWhereFull(dfp, prefix+"modup_ntt") {
		fmt.Fprintf(os.Stderr, "[ks-portmap]     producer slice %-24s %s\n",
			e, producerComponentOf(e, L))
	}

	// Is it distinct from the c_in components? It must be: the switched polynomial
	// is a DIFFERENT component of the same producer ciphertext, so a match here
	// would mean the port should reuse c_in's index rather than a new one.
	for c := 0; c < 2; c++ {
		v := s.m[msKey(prefix+"c_in", c*L+0)]
		if v == nil {
			continue
		}
		if fnvQ0(v, q0) == dfp {
			fmt.Fprintf(os.Stderr,
				"[ks-portmap]   NOTE fi=0 diagonal EQUALS c_in comp%d — the switched "+
					"polynomial is already a declared port\n", c)
		}
	}
	fmt.Fprintf(os.Stderr,
		"[ks-portmap]   => declaring the diagonal as a Boundary `in` port would %s\n",
		map[bool]string{true: "BIND to the producer above",
			false: "DANGLE (no producer registered for it)"}[producerOfFP(s, dfp) != "NO PRODUCER"])
}
