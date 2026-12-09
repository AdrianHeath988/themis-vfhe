package main

// Runtime capture of the EvalMod LINEAR op stream (ct+ct add, ct×ct mul, ct+plaintext
// add, and MulThenAdd `res += coeff·X`), emitted by the fork under "lo_*" regions. With
// the relins (flushRelinMultiP) and rescales (flushRescale) already streamed, these close
// the remaining EvalMod gaps — the double-angle's square/double/const-add AND the entire
// Chebyshev/arcsine poly-eval coefficient application (baby-step plaintext-muls + adds).
//
// Each op is (a) math self-checked over the bootstrap Q primes — the faithful-capture gate
// — and (b) when HECATE_CTOS_DUMP is set, written to a layout_add / layout_mul /
// layout_plainop buffer + manifest line so the OFFLINE prover (vfhe_prove_all) proves it by
// the SAME mechanism as the CtS ops (prove_addition / prove_multiplication / prove_plainop).
// The plaintext region is recovered from the I/O (PADD: r.c0−a.c0; MulThenAdd: tmp/X); its
// prove-time binding to the public Chebyshev coefficient is future prover work.

import (
	"encoding/binary"
	"fmt"
	"os"
)

const (
	loADD  = 0 // ct + ct
	loMUL  = 1 // ct × ct (result is size-3, unrelinearized tensor)
	loPADD = 2 // ct + plaintext/scalar (only c0 changes)
	loMTA  = 3 // MulThenAdd: r = b + coeff·a  → dumped as PMUL(a,pt,tmp) + ADD(b,tmp,r)
	// Emitted by the homomorphic DFT's real/imag split and recombination, which
	// used to be the two untraced seams around EvalMod. SUB is the one op there
	// with no pre-existing board; PMUL is a standalone multiply by a public
	// constant (Lattigo lowers `Mul(ct, ±1i)` to a piecewise-constant plaintext,
	// real on the first N/2 coefficients and imaginary on the second).
	loSUB  = 4 // ct − ct
	loPMUL = 5 // ct × plaintext/scalar
)

// ---- EvalMod op-to-op binding ----
//
// Each captured EvalMod op (linear op, relin, rescale) STORES the limb-0 (q0) content
// fingerprint of its output ciphertext, and CHECKS each input operand's fingerprint
// against the prior outputs. A hit binds "this operand is some earlier op's output" —
// the dataflow edge that lets the offline proofs compose into a verified EvalMod rather
// than a bag of independently-valid ops (capture-side self-check, mirroring CtS opMatch;
// prover-side enforcement of the bound commitments is future work).
//
// Limb 0 (q0) is present at every level, so the fingerprint is LEVEL-INDEPENDENT: a
// DropLevel (pure truncation of high limbs) is transparent, while a rescale changes the
// value — and the q0 residues of all N coeffs uniquely identify a ciphertext value, so
// the DAG (power-basis tree + accumulation) binds without modelling its structure.

// edgeRef names one ciphertext region: its component count and the limb stride (#limbs
// per component — L for most, inLimbs/outLimbs for rescale).
type edgeRef struct {
	region         string
	ctSize, stride int
}

// ctLimb0 returns a producer/consumer's COMMITMENT: the canonical (mod q0) limb-0 residues
// of every component (level-independent — q0 survives every rescale/DropLevel; the q0
// residues of all N coeffs uniquely identify a ciphertext value). Returns (fp, bytes): fp
// is a fast FNV lookup key, bytes is the actual committed value (enforced by equality).
func (s *modupSink) ctLimb0(r edgeRef, q0 uint64) (uint64, []uint64, bool) {
	const offset = uint64(1469598103934665603)
	const prime = uint64(1099511628211)
	h := offset
	var bytes []uint64
	for p := 0; p < r.ctSize; p++ {
		v := s.m[msKey(r.region, p*r.stride+0)] // limb 0 of component p
		if v == nil {
			return 0, nil, false
		}
		for x := 0; x < len(v); x++ {
			c := v[x] % q0
			h = (h ^ c) * prime
			bytes = append(bytes, c)
		}
	}
	return h, bytes, true
}

// edgeStore records an op's output COMMITMENT under its op-id (the structural edge key):
// fp→opid for fast consumer lookup, opid→bytes for the equality enforcement.
func (s *modupSink) edgeStore(q0 uint64, opid int, out edgeRef) {
	if fp, bytes, ok := s.ctLimb0(out, q0); ok {
		s.emOut[fp] = opid // fp keyed on the ORIGINAL value (so the consumer still finds this edge)
		// Tamper hook (validation only): corrupt op 0's STORED output commitment — simulates a
		// producer that committed a different output than the consumer received. The consumer's
		// byte enforcement against this commitment MUST flag it BROKEN/UNSOUND. (Op 0 = the
		// offset, whose output feeds the poly-eval base power X[1].)
		if opid == 0 && os.Getenv("HECATE_EVALMOD_TAMPER_EDGE") != "" && len(bytes) > 0 {
			bytes[0]++
			fmt.Fprintf(os.Stderr, "[evalmod-trace] TAMPER EDGE: corrupted op 0 stored output commitment\n")
		}
		s.emOpData[opid] = bytes
	}
}

// edgeCheck ENFORCES each (deduped) input operand against its bound producer's stored
// commitment: equal ⇒ bound; present-but-different ⇒ BROKEN (UNSOUND — the producer
// committed a different output than the consumer received); absent ⇒ external (EvalMod
// step input / plaintext). The byte equality is what record_chain enforces at prove time.
func (s *modupSink) edgeCheck(q0 uint64, ins ...edgeRef) {
	seen := map[uint64]bool{}
	for _, in := range ins {
		fp, bytes, ok := s.ctLimb0(in, q0)
		if !ok || seen[fp] {
			continue
		}
		seen[fp] = true
		producer, found := s.emOut[fp]
		if !found {
			s.emExt++
			continue
		}
		if equalU64(bytes, s.emOpData[producer]) {
			s.emBound++
		} else {
			s.emEdgeBad++ // commitment mismatch: producer output != consumer input
		}
	}
}

func equalU64(a, b []uint64) bool {
	if len(a) != len(b) || a == nil || b == nil {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// flushLinOp drains one captured linear op ("lo_*"), self-checks it, optionally dumps it.
// meta = [N, L, opType, aSize, bSize, rSize] (sizes = #components of a/b/r).
func (vm *VM) flushLinOp(s *modupSink, meta []uint64) {
	if len(meta) < 6 {
		s.clearPrefix("lo_")
		return
	}
	N, L, opType := int(meta[0]), int(meta[1]), int(meta[2])
	aSize, rSize := int(meta[3]), int(meta[5])
	hasRef := len(meta) >= 7 && meta[6] == 1
	if s.ksMax > 0 && s.loCount >= s.ksMax {
		s.clearPrefix("lo_")
		return
	}
	Q := vm.btpEval.BootstrappingParameters.Q()
	NHalf := N / 2
	sample := N
	if sample > 256 {
		sample = 256 // ct-op relations are uniform; a first-half sample suffices
	}
	g := func(region string, p, l int) []uint64 { return s.m[msKey(region, p*L+l)] }

	// Independent coefficient reference (hole 1): the full plaintext the PUBLIC coefficient
	// encodes to, one poly per limb — computed in the fork by running the engine's own scalar
	// encode on a zero ciphertext (from the polynomial coeff + the public scale), NOT from the
	// prover's I/O. refAt(l,x) is the exact encoded value at coeff x; a mismatch is UNSOUND.
	refPt := make([][]uint64, L)
	if hasRef {
		for l := 0; l < L; l++ {
			refPt[l] = s.m[msKey("lo_ptref", l)]
		}
	}
	refAt := func(l, x int) uint64 {
		if refPt[l] == nil || x >= len(refPt[l]) {
			return 0
		}
		return refPt[l][x]
	}

	// Tamper hook (validation only): HECATE_EVALMOD_TAMPER simulates a malicious prover using
	// a WRONG coefficient at op 0 — it perturbs the captured RESULT's c0 so the op stays
	// internally consistent (c1 unchanged, the relation still holds for the perturbed pt) but
	// the implied plaintext differs from the public-coefficient reference. The coefficient
	// binding MUST flag it UNSOUND — proving the check is real, not self-fulfilling. Only the
	// trace-sink copy is touched (production ciphertext is untouched ⇒ bootstrap stays VERIFIED).
	if hasRef && s.loCount == 0 && os.Getenv("HECATE_EVALMOD_TAMPER") != "" {
		if v := s.m[msKey("lo_r", 0)]; len(v) > 0 { // r.c0, limb 0, coeff 0
			v[0] = (v[0] + 1) % Q[0]
			fmt.Fprintf(os.Stderr, "[evalmod-trace] TAMPER: perturbed op 0 result (simulated wrong coefficient)\n")
		}
	}
	// sampleBoth runs f over a sample of BOTH halves so the real AND imag reference are each
	// validated (single-half sampling silently missed the imag half + the MTA split bug).
	sampleBoth := func(f func(x int) bool) int {
		bad, lim := 0, 128
		for x := 0; x < lim && x < NHalf; x++ {
			if f(x) {
				bad++
			}
		}
		for x := NHalf; x < NHalf+lim && x < N; x++ {
			if f(x) {
				bad++
			}
		}
		return bad
	}

	// MulThenAdd: tmp = r − res_old is the PMUL result coeff·X; the plaintext IS the reference.
	var tmp [][]uint64 // flat [2*L]
	if opType == loMTA {
		tmp = make([][]uint64, 2*L)
		for l := 0; l < L && l < len(Q); l++ {
			q := Q[l]
			for p := 0; p < 2; p++ {
				rp, bp := g("lo_r", p, l), g("lo_b", p, l)
				if rp == nil || bp == nil {
					continue
				}
				t := make([]uint64, N)
				for x := 0; x < N; x++ {
					t[x] = subModU(rp[x]%q, bp[x]%q, q)
				}
				tmp[p*L+l] = t
			}
		}
	}

	bad, coeffBad, coeffChecks := 0, 0, 0
	for l := 0; l < L && l < len(Q); l++ {
		q := Q[l]
		switch opType {
		case loADD:
			for p := 0; p < rSize; p++ {
				a, b, r := g("lo_a", p, l), g("lo_b", p, l), g("lo_r", p, l)
				if a == nil || b == nil || r == nil {
					continue
				}
				for x := 0; x < sample; x++ {
					if r[x]%q != addModU(a[x]%q, b[x]%q, q) {
						bad++
					}
				}
			}
		case loMUL:
			a0, a1 := g("lo_a", 0, l), g("lo_a", 1, l)
			b0, b1 := g("lo_b", 0, l), g("lo_b", 1, l)
			r0, r1, r2 := g("lo_r", 0, l), g("lo_r", 1, l), g("lo_r", 2, l)
			if a0 != nil && a1 != nil && b0 != nil && b1 != nil && r0 != nil && r1 != nil && r2 != nil {
				for x := 0; x < sample; x++ {
					if r0[x]%q != mulModU(a0[x]%q, b0[x]%q, q) {
						bad++
					}
					if r1[x]%q != addModU(mulModU(a0[x]%q, b1[x]%q, q), mulModU(a1[x]%q, b0[x]%q, q), q) {
						bad++
					}
					if r2[x]%q != mulModU(a1[x]%q, b1[x]%q, q) {
						bad++
					}
				}
			}
		case loPADD:
			a0, a1 := g("lo_a", 0, l), g("lo_a", 1, l)
			r0, r1 := g("lo_r", 0, l), g("lo_r", 1, l)
			if a1 != nil && r1 != nil {
				bad += sampleBoth(func(x int) bool { return r1[x]%q != a1[x]%q }) // c1 unchanged
			}
			if hasRef && a0 != nil && r0 != nil {
				// COEFFICIENT BINDING: r.c0 − a.c0 must equal the independent reference (the
				// public coefficient, engine-encoded). Both halves of the coeff vector.
				coeffChecks++
				coeffBad += sampleBoth(func(x int) bool { return subModU(r0[x]%q, a0[x]%q, q) != refAt(l, x)%q })
			}
		case loSUB:
			for p := 0; p < rSize; p++ {
				a, b, r := g("lo_a", p, l), g("lo_b", p, l), g("lo_r", p, l)
				if a == nil || b == nil || r == nil {
					continue
				}
				for x := 0; x < sample; x++ {
					if r[x]%q != subModU(a[x]%q, b[x]%q, q) {
						bad++
					}
				}
			}
		case loPMUL:
			// r = a · pt, every component the op carries (ModUp's message-ratio and
			// V[1] digit scalings are ONE polynomial). The plaintext is the
			// INDEPENDENT reference (the public constant, engine-encoded), so this is
			// the coefficient binding and the arithmetic check at once.
			if hasRef {
				for p := 0; p < rSize && p < aSize; p++ {
					a, r := g("lo_a", p, l), g("lo_r", p, l)
					if a == nil || r == nil {
						continue
					}
					coeffChecks++
					coeffBad += sampleBoth(func(x int) bool {
						return r[x]%q != mulModU(a[x]%q, refAt(l, x)%q, q)
					})
				}
			}
		case loMTA:
			t0, t1 := tmp[0*L+l], tmp[1*L+l]
			a0, a1 := g("lo_a", 0, l), g("lo_a", 1, l)
			rp0, bp0 := g("lo_r", 0, l), g("lo_b", 0, l)
			// ADD half: res_new = res_old + tmp.
			if rp0 != nil && bp0 != nil && t0 != nil {
				bad += sampleBoth(func(x int) bool { return rp0[x]%q != addModU(bp0[x]%q, t0[x]%q, q) })
			}
			// COEFFICIENT BINDING (PMUL half): tmp = coeff·X = X·reference, both components.
			if hasRef && a0 != nil && a1 != nil && t0 != nil && t1 != nil {
				coeffChecks++
				coeffBad += sampleBoth(func(x int) bool {
					pt := refAt(l, x) % q
					return t0[x]%q != mulModU(a0[x]%q, pt, q) || t1[x]%q != mulModU(a1[x]%q, pt, q)
				})
			}
		}
	}

	if bad == 0 {
		s.loPass++
	} else {
		s.loFail++
		fmt.Fprintf(os.Stderr, "[evalmod-trace] linear op %d (type=%d) self-check FAILED (%d bad, L=%d)\n",
			s.loCount, opType, bad, L)
	}
	if coeffChecks > 0 {
		if coeffBad == 0 {
			s.emCoeff++
		} else {
			s.emCoeffBad++
			fmt.Fprintf(os.Stderr,
				"[evalmod-trace] COEFFICIENT MISMATCH op %d (type=%d): plaintext != public-coefficient reference (%d bad) — UNSOUND\n",
				s.loCount, opType, coeffBad)
		}
	}

	// op-to-op binding: check inputs against prior outputs, then store this op's output.
	q0 := Q[0]
	opid := s.emOpId
	s.emOpId++
	switch opType {
	case loADD:
		s.edgeCheck(q0, edgeRef{"lo_a", 2, L}, edgeRef{"lo_b", 2, L})
		s.edgeStore(q0, opid, edgeRef{"lo_r", 2, L})
	case loMUL:
		s.edgeCheck(q0, edgeRef{"lo_a", 2, L}, edgeRef{"lo_b", 2, L}) // size-3 product is an
		// internal of the square; its size-2 logical output is stored by the following relin.
	case loPADD:
		s.edgeCheck(q0, edgeRef{"lo_a", 2, L})
		s.edgeStore(q0, opid, edgeRef{"lo_r", 2, L})
	case loMTA:
		s.edgeCheck(q0, edgeRef{"lo_a", 2, L}, edgeRef{"lo_b", 2, L}) // a=X (power), b=res_old
		s.edgeStore(q0, opid, edgeRef{"lo_r", 2, L})
	case loSUB:
		s.edgeCheck(q0, edgeRef{"lo_a", 2, L}, edgeRef{"lo_b", 2, L})
		s.edgeStore(q0, opid, edgeRef{"lo_r", 2, L})
	case loPMUL:
		s.edgeCheck(q0, edgeRef{"lo_a", aSize, L})
		s.edgeStore(q0, opid, edgeRef{"lo_r", rSize, L})
	}

	if s.ksDir != "" {
		vm.dumpLinOp(s, opType, N, L, aSize, rSize, tmp, refPt)
	}
	s.loCount++
	s.clearPrefix("lo_")
}

// dumpLinOp writes the layout_add / layout_mul / layout_plainop buffer(s) for one linear
// op + the manifest line(s) (one (limb,topo) pair per catalog-bound Q prime). MulThenAdd
// splits into a PMUL (a,pt,tmp) and an ADD (res_old,tmp,res_new) sharing `tmp`. The PADD/
// PMUL plaintext is the INDEPENDENT reference (refReal/refImag, split real|imag across the
// two coeff halves) — the hole-1 sound value, not the I/O-derived one.
func (vm *VM) dumpLinOp(s *modupSink, opType, N, L, aSize, rSize int, tmp [][]uint64, refPt [][]uint64) {
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	read := func(region string, size int) [][]uint64 {
		out := make([][]uint64, size*L)
		for i := range out {
			out[i] = s.m[msKey(region, i)]
		}
		return out
	}
	// writeFlat packs polys (flat [size*L], index p*L+l) at off in [poly][limb][coeff] order.
	writeFlat := func(buf []byte, off int, polys [][]uint64) int {
		for i, pv := range polys {
			b := off + i*N*8
			for x := 0; x < N; x++ {
				var v uint64
				if pv != nil && x < len(pv) {
					v = pv[x]
				}
				binary.LittleEndian.PutUint64(buf[b+x*8:], v)
			}
		}
		return off + len(polys)*N*8
	}
	// provenLimbs are the limbs this op actually gets a proof for: a limb whose
	// prime is absent from the catalog has no field to prove in, so it gets no
	// (limb, topo) pair and no net. Pinning is keyed off the same list, or it would
	// name nets that do not exist.
	provenLimbs := func() []int {
		var ls []int
		for l := 0; l < L && l < len(Q); l++ {
			if _, ok := vm.primeToSlot[Q[l]]; ok {
				ls = append(ls, l)
			}
		}
		return ls
	}
	pairs := func(topo string) []string {
		var p []string
		for _, l := range provenLimbs() {
			p = append(p, fmt.Sprintf("%d", l),
				fmt.Sprintf("%s_LIMB_%d_%s", topo, l, vm.primeToSlot[Q[l]]))
		}
		return p
	}
	// refPlain is the plaintext region from the independent engine-encoded reference (the
	// sound coefficient value, full N coeffs per limb — whatever layout the engine uses).
	refPlain := func() [][]uint64 {
		out := make([][]uint64, L)
		for l := 0; l < L; l++ {
			if l < len(refPt) && refPt[l] != nil {
				out[l] = refPt[l]
			} else {
				out[l] = make([]uint64, N)
			}
		}
		return out
	}
	// dump writes one proof buffer + its manifest line and returns that BUFFER's
	// sub-op index (bootstrapSubOp), or -1 if nothing was written -- so a caller
	// with a public constant to pin can name its net without re-deriving the
	// numbering. An EvalMod linear op is one buffer and one line, so the two
	// coincide here; a split key-switch is one buffer and several lines, which is
	// why the index is keyed on the buffer.
	dump := func(prefix, topo string, regions ...[][]uint64) int {
		total := 0
		for _, r := range regions {
			total += len(r) * N * 8
		}
		// The board is built at the ciphertext's COMPONENT count, and that is not
		// always 2. EvalMod adds on a DEGREE-2 (pre-relin) ciphertext carry three
		// components, and one add operates on a single polynomial. Carry the count
		// in the topology key whenever it differs from the default, so the crs id
		// separates those boards from the ordinary two-component one.
		//
		// This is not cosmetic. A 3-component capture proved by a 2-component
		// board is SATISFIED -- the two components it does read do add up -- while
		// the third polynomial never enters the statement at all and is left
		// completely unbound. A 1-component capture is read past its end instead.
		// Measured on this program: 8 lines at 3 components, 1 at 1.
		if L > 0 && len(regions) > 0 {
			if cs := len(regions[0]) / L; cs != 2 {
				topo = fmt.Sprintf("%s_C%d", topo, cs)
			}
		}
		buf := make([]byte, total)
		off := 0
		for _, r := range regions {
			off = writeFlat(buf, off, r)
		}
		name := fmt.Sprintf("%s_%05d.bin", prefix, s.loCount)
		if !s.writeDump(name, buf) {
			return -1
		}
		if len(pairs(topo)) == 0 || s.ksDir == "" {
			return -1 // no pairs / no dump dir: no proof, so nothing to pin
		}
		s.appendCtosManifest(name, total, L, 0, pairs(topo))
		return s.noteSubOp(name)
	}
	// chain declares this op's hand-offs: each ciphertext operand is bound to the
	// proof that produced it, and its result is registered for whatever consumes it
	// next. Mirrors the edgeCheck/edgeStore pair the capture-side walk already does
	// -- same q0 commitment, same regions -- but recorded as PLAN edges the verifier
	// can enforce, instead of a check the prover runs on itself.
	//
	// `ctIn` is how many components the operand regions carry (2 for a ciphertext,
	// 3 for a size-3 product), and slots follow the board's in<k> numbering.
	chain := func(subOp, ctIn, ctOut int, ins []string) {
		if subOp < 0 {
			return
		}
		q0 := Q[0]
		for k, r := range ins {
			// Per component (edgeConsumeComps): each binds to its own producer, and
			// a structurally zero one -- a 2-component operand padded to a
			// 3-component add -- is pinned as the constant it is.
			s.edgeConsume(q0, subOp, k, L, edgeRef{r, ctIn, L})
			regAsk("evalmod linear-op operand ("+r+")", s.m[msKey(r, 0)], r)
		}
		if opType == loMUL {
			// A MUL board publishes its degree-2 tensor on `t` ports (the relin that
			// follows consumes them), so the producer is registered on that family.
			s.edgeSeq++
			idx := make([]int, ctOut)
			for c := range idx {
				idx[c] = c * L
			}
			s.noteProducerCompsRole(q0, subOp, "lo_r", idx, "t", s.edgeSeq, L)
			return
		}
		s.edgeProduce(q0, subOp, edgeRef{"lo_r", ctOut, L})
	}
	// pinPlaintext records the expectation for a plaintext op's `pt` port. Only the
	// PLAINTEXT ops get one: their constant is a public coefficient of the EvalMod
	// polynomial, whereas an add/mul's operands are ciphertext wires that the
	// composition check already binds by agreement with their producer.
	pinPlaintext := func(subOpIdx int) {
		if subOpIdx >= 0 {
			s.expectPlaintext(subOpIdx, provenLimbs(), refPt, N)
		}
	}

	switch opType {
	case loADD:
		chain(dump("evalmod_add", "ADD", read("lo_a", rSize), read("lo_b", rSize), read("lo_r", rSize)),
			rSize, rSize, []string{"lo_a", "lo_b"})
	case loMUL:
		chain(dump("evalmod_mul", "MUL", read("lo_a", 2), read("lo_b", 2), read("lo_r", 3)),
			2, 3, []string{"lo_a", "lo_b"})
	case loPADD:
		a := read("lo_a", 2)
		r := read("lo_r", 2)
		// plaintext = independent coeff reference, and pinned to it
		sub := dump("evalmod_padd", "PADD", a, refPlain(), r)
		pinPlaintext(sub)
		chain(sub, 2, 2, []string{"lo_a"})
	case loSUB:
		chain(dump("evalmod_sub", "SUB", read("lo_a", rSize), read("lo_b", rSize), read("lo_r", rSize)),
			rSize, rSize, []string{"lo_a", "lo_b"})
	case loPMUL:
		// plaintext = the independent public-constant reference, as for PADD/MTA.
		// At the op's OWN component count: ModUp's message-ratio scaling (of c0) and
		// its V[1] digit scaling are one polynomial, and reading two here made the
		// second a zero the board then published and a producer's real c1 conflicted
		// with (the _C1 token gives the one-polynomial board its own key).
		sub := dump("evalmod_pmul", "PMUL", read("lo_a", aSize), refPlain(), read("lo_r", rSize))
		pinPlaintext(sub)
		chain(sub, aSize, rSize, []string{"lo_a"})
	case loMTA:
		a := read("lo_a", 2) // X (the power)
		b := read("lo_b", 2) // res_old
		r := read("lo_r", 2) // res_new
		// tmp = coeff·X, pt = reference. Only the PMUL half carries a constant; the
		// ADD half's operands are both ciphertext wires.
		subP := dump("evalmod_pmul", "PMUL", a, refPlain(), tmp)
		pinPlaintext(subP)
		subA := dump("evalmod_add", "ADD", b, tmp, r) // res_new = res_old + tmp
		// EDGES, which this case declared NONE of.
		//
		// MulThenAdd is the Paterson-Stockmeyer baby step -- res += coeff*X -- so its
		// result is the polynomial evaluation's running accumulator and the next op
		// reads it. With no producer registered for `lo_r`, every consumer of an MTA
		// result resolved to no producing proof: measured 6 EvalMod operands and 6
		// rescale operands, all of which region identification places in `lo_r`, i.e.
		// produced by a proof that simply never said so.
		//
		// It cannot use the `chain` helper: that always attributes `lo_r` to the sub-op
		// it is given, and MTA is TWO boards -- the PMUL half produces the intermediate
		// `tmp`, the ADD half produces the result. Registering lo_r under the PMUL half
		// would bind every downstream consumer to the wrong board.
		if subP >= 0 {
			s.edgeConsume(Q[0], subP, 0, L, edgeRef{"lo_a", 2, L})
		}
		if subA >= 0 {
			s.edgeConsume(Q[0], subA, 0, L, edgeRef{"lo_b", 2, L})
			s.edgeProduce(Q[0], subA, edgeRef{"lo_r", 2, L})
		}
		// `tmp`, the intermediate BETWEEN the two halves, declared DIRECTLY.
		//
		// It has no captured region, so there is nothing to fingerprint and the
		// discovery pass cannot find it -- but it needs no discovery: this code just
		// wrote both boards and knows both sub-ops, and the hand-off is structural
		// (the PMUL's result IS the ADD's second operand). Board slot 1 => MLIR
		// operand 2, the same k+1 convention resolvePlanEdges applies.
		//
		// It is NOT covered by ChainVerifier's `t` nets. Those bind the split
		// key-switch's per-digit partials, and they work because those boards share
		// ONE dump buffer and therefore one sub-op, which is the scope a `t` net is
		// defined over. The MTA halves are dumped as separate buffers with separate
		// sub-ops, so without this edge the PMUL's result and the ADD's operand are
		// two dangling endpoints per MTA op -- and, having never been registered as a
		// consumer, invisible to the coverage report as well.
		if subP >= 0 && subA >= 0 {
			// Whole ciphertext, component for component: -1/-1. (Leaving them unset
			// made both Go zero values, i.e. "every component of the ADD's operand is
			// the PMUL's component 0" -- a conflict on every component 1.)
			s.planEdges = append(s.planEdges, planEdge{
				producer: bootstrapSubOp(subP), consumer: bootstrapSubOp(subA),
				operand: 2, limbs: L, producerComponent: -1, consumerComponent: -1,
			})
		}
	}
}

// flushModswitch drains one captured limb truncation ("ms_*"), self-checks it and
// optionally dumps it for proving. meta = [N, surviving limbs, ctSize].
//
// ScaleDown drops primes by truncation before its scale-up. The surviving limbs
// are untouched, which is exactly the modswitch board's relation (result == the
// operand's first `limbs` limbs) — so this reuses that board rather than adding a
// gadget. Cheap to prove and, until it existed, the one unaccounted level change
// between the bootstrap input and the first thing ScaleDown proves.
func (vm *VM) flushModswitch(s *modupSink, meta []uint64) {
	if len(meta) < 3 {
		s.clearPrefix("ms_")
		return
	}
	N, limbs, ctSize := int(meta[0]), int(meta[1]), int(meta[2])
	if s.ksMax > 0 && s.msCount >= s.ksMax {
		s.clearPrefix("ms_")
		return
	}
	Q := vm.btpEval.BootstrappingParameters.Q()
	bad := 0
	for p := 0; p < ctSize; p++ {
		for l := 0; l < limbs && l < len(Q); l++ {
			a := s.m[msKey("ms_operand", p*limbs+l)]
			c := s.m[msKey("ms_result", p*limbs+l)]
			if a == nil || c == nil {
				bad++
				continue
			}
			q := Q[l]
			for x := 0; x < N && x < len(a) && x < len(c); x++ {
				if a[x]%q != c[x]%q {
					bad++
				}
			}
		}
	}
	if bad == 0 {
		s.msPass++
	} else {
		s.msFail++
		fmt.Fprintf(os.Stderr,
			"[bootstrap-prove] modswitch self-check FAILED (%d bad, limbs=%d)\n", bad, limbs)
	}

	// op-to-op: the truncation's operand is the prior op's output, and its result
	// is what the next one reads. Limb 0 survives every truncation, so the
	// fingerprint is comparable across the level change.
	q0 := Q[0]
	opid := s.emOpId
	s.emOpId++
	s.edgeCheck(q0, edgeRef{"ms_operand", ctSize, limbs})
	s.edgeStore(q0, opid, edgeRef{"ms_result", ctSize, limbs})

	if s.ksDir != "" {
		vm.dumpModswitch(s, N, limbs, ctSize)
	}
	s.msCount++
	s.clearPrefix("ms_")
}

// dumpModswitch writes the layout_modswitch buffer ([operand][result], both at the
// surviving limb count) plus one manifest line per catalog-bound prime.
func (vm *VM) dumpModswitch(s *modupSink, N, limbs, ctSize int) {
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	total := 2 * ctSize * limbs * N * 8
	buf := make([]byte, total)
	off := 0
	for _, region := range []string{"ms_operand", "ms_result"} {
		for p := 0; p < ctSize; p++ {
			for l := 0; l < limbs; l++ {
				v := s.m[msKey(region, p*limbs+l)]
				base := off + (p*limbs+l)*N*8
				for x := 0; x < N; x++ {
					var q uint64
					if v != nil && x < len(v) {
						q = v[x]
					}
					binary.LittleEndian.PutUint64(buf[base+x*8:], q)
				}
			}
		}
		off += ctSize * limbs * N * 8
	}
	var pairs []string
	for l := 0; l < limbs && l < len(Q); l++ {
		if slot, ok := vm.primeToSlot[Q[l]]; ok {
			pairs = append(pairs, fmt.Sprintf("%d", l),
				fmt.Sprintf("MODSWITCH_LIMB_%d_%s", l, slot))
		}
	}
	name := fmt.Sprintf("btp_modswitch_%05d.bin", s.msCount)
	if !s.writeDump(name, buf) {
		return
	}
	s.appendCtosManifest(name, total, limbs, 0, pairs)
	// DECLARED EDGES. ScaleDown's prime drop: operand in, truncated result out.
	// Both are boundary ports of the modswitch board, so the hand-off is a net.
	{
		sub := s.noteSubOp(name)
		s.edgeConsume(Q[0], sub, 0, limbs, edgeRef{region: "ms_operand", ctSize: ctSize, stride: limbs})
		s.edgeProduce(Q[0], sub, edgeRef{region: "ms_result", ctSize: ctSize, stride: limbs})
	}
}

// flushIntt drains one captured eval -> coefficient conversion ("intt_*"),
// self-checks it and optionally dumps it for proving.
// meta = [N, limbs, ctSize].
//
// This is ModUp's opening step, and the reason it matters more than its size
// suggests: it PRODUCES the bottom-limb coefficient the centered lift binds, so
// until it was captured the lift committed to an integer that nothing tied to the
// ciphertext entering the bootstrap. Board is gen_board_intt.
//
// The self-check runs the conversion FORWARD rather than reproducing the inverse:
// NTT(result) must equal the operand. Same evidence, and it reuses the forward
// stage helper already validated against the library instead of adding a second
// implementation of the inverse to keep in step with Lattigo's.
func (vm *VM) flushIntt(s *modupSink, meta []uint64) {
	if len(meta) < 3 {
		s.clearPrefix("intt_")
		return
	}
	N, limbs, ctSize := int(meta[0]), int(meta[1]), int(meta[2])
	if s.ksMax > 0 && s.inttCount >= s.ksMax {
		s.clearPrefix("intt_")
		return
	}
	ringQ := vm.btpEval.BootstrappingParameters.RingQ()
	sample := N
	if sample > 256 {
		sample = 256 // the relation is uniform across coefficients
	}
	bad := 0
	for p := 0; p < ctSize; p++ {
		for l := 0; l < limbs && l < len(ringQ.SubRings); l++ {
			op := s.m[msKey("intt_operand", p*limbs+l)]
			res := s.m[msKey("intt_result", p*limbs+l)]
			if op == nil || res == nil {
				bad++
				continue
			}
			sc := newSubringConst(ringQ.SubRings[l])
			fwd := forwardNTTStages(res, sc)
			if len(fwd) == 0 {
				bad++
				continue
			}
			got := fwd[len(fwd)-1] // last stage == canonical eval domain
			for x := 0; x < sample && x < len(got) && x < len(op); x++ {
				if got[x]%sc.q != op[x]%sc.q {
					bad++
				}
			}
		}
	}
	if bad == 0 {
		s.inttPass++
	} else {
		s.inttFail++
		fmt.Fprintf(os.Stderr,
			"[bootstrap-prove] ModUp INTT self-check FAILED (%d bad, limbs=%d)\n", bad, limbs)
	}

	// op-to-op: the eval-domain operand is ScaleDown's output, and the coefficient
	// result is what the centered lift reads.
	q0 := ringQ.SubRings[0].Modulus
	opid := s.emOpId
	s.emOpId++
	s.edgeCheck(q0, edgeRef{"intt_operand", ctSize, limbs})
	s.edgeStore(q0, opid, edgeRef{"intt_result", ctSize, limbs})

	if s.ksDir != "" {
		vm.dumpIntt(s, N, limbs, ctSize)
	}
	s.inttCount++
	s.clearPrefix("intt_")
}

// dumpIntt writes the layout_intt buffer ([operand][result], both at `limbs`)
// plus one manifest line per catalog-bound prime.
func (vm *VM) dumpIntt(s *modupSink, N, limbs, ctSize int) {
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	total := 2 * ctSize * limbs * N * 8
	buf := make([]byte, total)
	off := 0
	for _, region := range []string{"intt_operand", "intt_result"} {
		for p := 0; p < ctSize; p++ {
			for l := 0; l < limbs; l++ {
				v := s.m[msKey(region, p*limbs+l)]
				base := off + (p*limbs+l)*N*8
				for x := 0; x < N; x++ {
					var q uint64
					if v != nil && x < len(v) {
						q = v[x]
					}
					binary.LittleEndian.PutUint64(buf[base+x*8:], q)
				}
			}
		}
		off += ctSize * limbs * N * 8
	}
	var pairs []string
	for l := 0; l < limbs && l < len(Q); l++ {
		if slot, ok := vm.primeToSlot[Q[l]]; ok {
			pairs = append(pairs, fmt.Sprintf("%d", l),
				fmt.Sprintf("INTT_LIMB_%d_%s", l, slot))
		}
	}
	name := fmt.Sprintf("btp_intt_%05d.bin", s.inttCount)
	if !s.writeDump(name, buf) {
		return
	}
	s.appendCtosManifest(name, total, limbs, 0, pairs)
	// ModUp's opening eval->coefficient conversion. Its RESULT is the coefficient
	// the centered lift then binds, so registering it is what lets ModUp declare an
	// operand instead of treating the value it lifts as a program input.
	{
		sub := s.noteSubOp(name)
		regAsk("ModUp intt operand (intt_operand)", s.m[msKey("intt_operand", 0)],
			"intt_operand")
		s.edgeConsume(Q[0], sub, 0, limbs, edgeRef{region: "intt_operand", ctSize: ctSize, stride: limbs})
		s.edgeProduce(Q[0], sub, edgeRef{region: "intt_result", ctSize: ctSize, stride: limbs})
		// ...and the ModUp this INTT opens produces the lifted ciphertext NEXT, in
		// program order; hold its producer slot here (plan_edges.go).
		s.reserveModUpProducer(Q[0], ctSize, limbs)
	}
}
