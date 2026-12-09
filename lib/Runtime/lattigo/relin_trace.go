package main

// Canonical-residue relinearize (key-switch) trace producer for the Lattigo
// vFHE proof. Mirrors the rescale producer (ntt_trace.go) but for the much
// larger key-switch op.
//
// Lattigo's key-switch with a single special prime (levelP=0, our config) is
// STRUCTURALLY IDENTICAL to SEAL's hybrid key-switch and the shared
// vfhe::layout_relin / prove_relin contract (verified by reading
// evaluator_gadget_product.go::gadgetProductSinglePAndBitDecompLazy):
//   - decomposition: BaseRNSDecompositionVectorSize = levelQ+1 = L digits, one
//     per Q prime (DecomposeSingleNTT), diagonal digit reuses the NTT-form target.
//   - mod-up: digit J base-extended into every RNS factor fi of {Q_0..Q_{L-1}, P}
//     then forward-NTT'd (the diagonal fi==J copies the target, no NTT).
//   - MAC: prod[fi] = sum_J NTT_fi(c2_J) * evk[J][fi]. Lattigo uses
//     MulCoeffsMontgomeryLazy(evk_montgomery, decomp_standard) = evk_canonical *
//     decomp_standard, so de-Montgomerising the key (IMForm) gives exactly the
//     canonical product the gadget MAC computes.
//   - mod-down: divide prod by P (ModDownQPtoQNTT) = rescale Phase C with q_last->P.
// So we reuse the shared canonical prove_relin (backend-selected); only the trace
// capture is Lattigo-specific. P (special prime) is passed as aux_prime.
//
// Buffer = [layout_mul region | layout_relin region]; prove_relin (fused=true)
// reads the relin region at offset = layout_mul(...).total_bytes. We leave the
// mul region zeroed (the relin proof never reads it; the multiply is proved
// separately from its own trace).

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type relinLayout struct {
	// offsets are RELATIVE to the start of the relin region (mulOff added by caller).
	targetOff, cInOff, modupCoeffOff, modupNttOff, evkOff, prodOff    int
	mdInttOff, mdAdviceOff, mdDivroundOff, mdNttOff, ksOff, resultOff int
	relinBytes, mulBytes, total                                       int
	L, F, S, stages, ctOut                                            int
}

// layoutMulBytes mirrors vfhe::layout_mul(TraceParams{N,L}, 2, 2).total_bytes:
// operands (2+2 polys) + result (3 polys), each L limbs.
func layoutMulBytes(N, L int) int { return (2 + 2 + 3) * L * N * 8 }

func layoutRelin(N, L int) relinLayout {
	bpl := N * 8
	S := 1
	F := L + S
	ctOut := 2
	stages := bits.TrailingZeros(uint(N))
	var g relinLayout
	g.L, g.F, g.S, g.stages, g.ctOut = L, F, S, stages, ctOut
	g.mulBytes = layoutMulBytes(N, L)
	off := 0
	g.targetOff = off
	off += L * bpl
	g.cInOff = off
	off += ctOut * L * bpl
	g.modupCoeffOff = off
	off += F * L * bpl
	g.modupNttOff = off
	off += F * L * stages * bpl
	g.evkOff = off
	off += L * ctOut * F * bpl
	g.prodOff = off
	off += ctOut * F * bpl
	g.mdInttOff = off
	off += ctOut * S * stages * bpl
	g.mdAdviceOff = off
	off += ctOut * S * bpl
	g.mdDivroundOff = off
	off += ctOut * L * bpl
	g.mdNttOff = off
	off += ctOut * L * stages * bpl
	g.ksOff = off
	off += ctOut * L * bpl
	g.resultOff = off
	off += ctOut * L * bpl
	g.relinBytes = off
	g.total = g.mulBytes + g.relinBytes
	return g
}

// primeConsts bundles the per-factor canonical NTT constants for the relin op:
// Q factors 0..L-1 then the single P factor at index L.
type relinConsts struct {
	sub  []subringConst // length F = L+1; [L] is P
	mred []uint64       // Montgomery constant per factor (for de-Montgomerising evk)
}

func (vm *VM) relinConstsAtLevel(L int) relinConsts {
	ringQ := vm.params.RingQ()
	ringP := vm.params.RingP()
	rc := relinConsts{sub: make([]subringConst, L+1), mred: make([]uint64, L+1)}
	for i := 0; i < L; i++ {
		rc.sub[i] = newSubringConst(ringQ.SubRings[i])
		rc.mred[i] = ringQ.SubRings[i].MRedConstant
	}
	rc.sub[L] = newSubringConst(ringP.SubRings[0])
	rc.mred[L] = ringP.SubRings[0].MRedConstant
	return rc
}

// relinSink implements ring.TraceSink, writing the canonical key-switch regions
// emitted by ckks.RelinearizeTraced / AutomorphismTraced (and rlwe
// GadgetProductTraced + ring.ModDownQPtoQNTTTraced) into a vfhe::layout_relin
// region. `base` is the start of the relin region in the buffer: g.mulBytes for
// the fused [mul|relin] relin trace, 0 for the standalone rotate trace.
type relinSink struct {
	buf             []byte
	base, N, stages int
	g               relinLayout
}

func (s *relinSink) put(off int, vals []uint64) {
	o := s.base + off
	for k := 0; k < s.N; k++ {
		binary.LittleEndian.PutUint64(s.buf[o+k*8:], vals[k])
	}
}

func (s *relinSink) Poly(region string, idx int, vals []uint64) {
	switch region {
	case "target":
		s.put(s.g.targetOff+idx*s.N*8, vals)
	case "c_in":
		s.put(s.g.cInOff+idx*s.N*8, vals)
	case "modup_coeff":
		s.put(s.g.modupCoeffOff+idx*s.N*8, vals)
	case "evk":
		s.put(s.g.evkOff+idx*s.N*8, vals)
	case "prod":
		s.put(s.g.prodOff+idx*s.N*8, vals)
	case "md_advice":
		s.put(s.g.mdAdviceOff+idx*s.N*8, vals)
	case "md_divround":
		s.put(s.g.mdDivroundOff+idx*s.N*8, vals)
	case "ks":
		s.put(s.g.ksOff+idx*s.N*8, vals)
	case "result":
		s.put(s.g.resultOff+idx*s.N*8, vals)
	}
}

func (s *relinSink) Stage(region string, idx, stage int, vals []uint64) {
	switch region {
	case "modup_ntt":
		s.put(s.g.modupNttOff+(idx*s.stages+stage)*s.N*8, vals)
	case "md_ntt":
		s.put(s.g.mdNttOff+(idx*s.stages+stage)*s.N*8, vals)
	}
}

// relinPreconditionsOK guards the 1-prime-per-digit key-switch the relin layout
// (and prover) model: nP==1 special prime ⇒ digit count == L. A grouped
// decomposition (nP>1) is not modeled — skip gracefully with guidance.
func (vm *VM) relinPreconditionsOK(L int) bool {
	if len(vm.params.P()) != 1 || len(vm.rlk.Value) < L {
		fmt.Fprintf(os.Stderr,
			"[LATTIGO_HEVM] relin trace skipped: requires one special prime (nP=1); "+
				"got nP=%d, rlk digits=%d, L=%d. Set HECATE_LATTIGO_PCOUNT=1 and clear "+
				"~/.hevm/LATTIGO so params regenerate.\n",
			len(vm.params.P()), len(vm.rlk.Value), L)
		return false
	}
	return true
}

// captureRelinTrace runs the SEAL-style instrumented relinearization:
// ckks.RelinearizeTraced both produces `relinned` and emits the engine's real
// key-switch internals into a [mul(zeroed)|relin|digit primes] buffer via
// relinSink. No replay. Returns relinned, the buffer, the base-limb count L, and
// the special prime P (aux_prime). The mul region is left zeroed (the multiply
// is proved from its own trace).
func (vm *VM) captureRelinTrace(prod *rlwe.Ciphertext) (relinned *rlwe.Ciphertext, buf []byte, modCount uint32, pPrime uint64, ok bool) {
	if len(prod.Value) != 3 {
		return nil, nil, 0, 0, false
	}
	N := 1 << vm.logN
	L := prod.Level() + 1
	if L < 1 || !vm.relinPreconditionsOK(L) {
		return nil, nil, 0, 0, false
	}
	g := layoutRelin(N, L)
	rc := vm.relinConstsAtLevel(L)
	pPrime = rc.sub[L].q
	buf = make([]byte, g.total+L*8)
	for J := 0; J < L; J++ {
		binary.LittleEndian.PutUint64(buf[g.total+J*8:], rc.sub[J].q)
	}
	sink := &relinSink{buf: buf, base: g.mulBytes, N: N, stages: g.stages, g: g}
	relinned = ckks.NewCiphertext(vm.params, 1, prod.Level())
	if err := vm.eval.RelinearizeTraced(prod, relinned, sink); err != nil {
		chk(err, "relinearize traced")
		return nil, nil, 0, 0, false
	}
	return relinned, buf, uint32(L), pPrime, true
}

// selfCheckRelin validates the captured relin trace the way prove_relin does —
// internal consistency, not a guess at Lattigo's exact rounding:
//
//	(1) MAC: prod[k][fi] == sum_J NTT_fi(modup_coeff[fi][J]) * evk[J][k][fi]
//	    (validates evk de-Montgomerisation, the centered mod-up, diagonal reuse).
//	(2) mod-down relation: (prod_i - NTT(md_divround_i))*P^-1 == result_i - c_in_i.
//	(3) c_P roundtrip + binding: NTT_P(md_advice)==prod[P], and md_divround_i is
//	    [c_P]_{q_i} up to the +-P centering wrap.
//	(4) mod-up binding: off-diagonal modup_coeff[fi][J] is [c2_J]_{q_fi} up to the
//	    +-q_J centering wrap (the genuine Lattigo-vs-SEAL difference).
func (vm *VM) selfCheckRelin(buf []byte, L int) {
	vm.selfCheckRelinAt(buf, L, vm.relinConstsAtLevel(L), layoutRelin(1<<vm.logN, L).mulBytes)
}

// selfCheckRelinAt is selfCheckRelin with EXPLICIT per-factor constants and buffer
// base, for a key-switch captured in a chain that is not vm.params.
//
// The bootstrap's dense->sparse encapsulation switch is one: it runs in the
// BOOTSTRAP ring (its own q0 and P), and it is a STANDALONE capture, so its relin
// region starts at 0 rather than after a fused multiply. Same reasoning as
// selfCheckRotateMultiPRC, which exists for the same two reasons.
func (vm *VM) selfCheckRelinAt(buf []byte, L int, rc relinConsts, base int) {
	N := 1 << vm.logN
	g := layoutRelin(N, L)
	P := rc.sub[L].q
	get := func(off int) []uint64 {
		v := make([]uint64, N)
		o := base + off
		for k := 0; k < N; k++ {
			v[k] = binary.LittleEndian.Uint64(buf[o+k*8:])
		}
		return v
	}
	inRange := func(got, lo uint64, qfi, sub uint64) bool {
		// got == lo (mod qfi) or got == lo - sub (mod qfi) (centering wrap).
		return got == lo%qfi || got == subModU(lo%qfi, sub%qfi, qfi)
	}
	bad := 0
	// (4) + diagonal: c2_J digit integers.
	c2c := make([][]uint64, L)
	target := make([][]uint64, L)
	for J := 0; J < L; J++ {
		target[J] = get(g.targetOff + J*N*8)
		c2c[J] = get(g.modupCoeffOff + (J*L+J)*N*8) // diagonal stores c2_J
		for x := 0; x < N; x++ {
			if c2c[J][x] >= rc.sub[J].q {
				bad++
			}
		}
	}
	for fi := 0; fi < g.F; fi++ {
		qfi := rc.sub[fi].q
		for J := 0; J < L; J++ {
			if fi < L && fi == J {
				continue
			}
			mc := get(g.modupCoeffOff + (fi*L+J)*N*8)
			for x := 0; x < N; x++ {
				if !inRange(mc[x], c2c[J][x], qfi, rc.sub[J].q) {
					bad++
				}
			}
		}
	}
	// (1) MAC, (2) mod-down, (3) c_P.
	for k := 0; k < g.ctOut; k++ {
		// c_P from prod[P].
		prodP := get(g.prodOff + (k*g.F+L)*N*8)
		_, cP := inverseNTTStages(prodP, rc.sub[L])
		adv := get(g.mdAdviceOff + k*N*8)
		reP := forwardNTTStages(adv, rc.sub[L])
		for x := 0; x < N; x++ {
			if reP[len(reP)-1][x] != prodP[x] || adv[x] != cP[x] {
				bad++
			}
		}
		for fi := 0; fi < g.F; fi++ {
			qfi := rc.sub[fi].q
			prodF := get(g.prodOff + (k*g.F+fi)*N*8)
			mac := make([]uint64, N)
			for J := 0; J < L; J++ {
				evk := get(g.evkOff + ((J*g.ctOut+k)*g.F+fi)*N*8)
				var ntt []uint64
				if fi < L && fi == J {
					ntt = target[J]
				} else {
					st := forwardNTTStages(get(g.modupCoeffOff+(fi*L+J)*N*8), rc.sub[fi])
					ntt = st[len(st)-1]
				}
				for x := 0; x < N; x++ {
					mac[x] = addModU(mac[x], mulModU(ntt[x], evk[x], qfi), qfi)
				}
			}
			for x := 0; x < N; x++ {
				if mac[x] != prodF[x] {
					bad++
				}
			}
		}
		for i := 0; i < L; i++ {
			qi := rc.sub[i].q
			invP := modInverse(P, qi)
			prodI := get(g.prodOff + (k*g.F+i)*N*8)
			cIn := get(g.cInOff + (k*L+i)*N*8)
			res := get(g.resultOff + (k*L+i)*N*8)
			divr := get(g.mdDivroundOff + (k*L+i)*N*8)
			st := forwardNTTStages(divr, rc.sub[i])
			D := st[len(st)-1]
			for x := 0; x < N; x++ {
				ks := mulModU(subModU(prodI[x], D[x], qi), invP, qi)
				if addModU(cIn[x], ks, qi) != res[x] {
					bad++
				}
				if !inRange(divr[x], cP[x], qi, P) {
					bad++
				}
			}
		}
	}
	vm.lastSelfCheckOK = bad == 0
	if bad == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck relin: PASS (%d base limbs)\n", L)
	} else {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck relin: FAIL (%d mismatches)\n", bad)
	}
}
