package main

// Multi-special-prime (nP>=2) key-switch (rotate) trace capture + self-check — the
// foundation for proving the bootstrap CoeffsToSlots giant-step key-switch + ÷P
// mod-down, which run with nP=4 special primes (the single-P relin_trace.go path
// can't model the grouped RNS decomposition). Mirrors the multi-P engine:
//   - decomposition: d = BaseRNSDecompositionVectorSize(levelQ,levelP) digit-groups,
//     each base-extended into ALL F=L+nP factors with a real NTT (no diagonal reuse).
//   - MAC: prod[k][fi] = Σ_i NTT_fi(modup_coeff[fi][i]) · evk[i][k][fi].
//   - mod-down: ÷P (P=∏Pᵥ); ModUpPtoQ reconstructs [a mod P] via CRT over nP primes.
// The self-check validates the captured relations (MAC + advice roundtrip + mod-down
// + output permutation); the divround↔advice CRT binding is the C++ prover's new
// multi-P base-extension gadget (next batch).

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

type relinMultiPLayout struct {
	cInOff, modupCoeffOff, modupNttOff, evkOff, prodOff               int
	mdInttOff, mdAdviceOff, mdDivroundOff, mdNttOff, ksOff, resultOff int
	relinBytes                                                        int
	L, nP, d, F, stages, ctOut                                        int
}

func layoutRelinMultiP(N, L, nP, d int) relinMultiPLayout {
	bpl := N * 8
	F := L + nP
	ctOut := 2
	stages := bits.TrailingZeros(uint(N))
	var g relinMultiPLayout
	g.L, g.nP, g.d, g.F, g.stages, g.ctOut = L, nP, d, F, stages, ctOut
	off := 0
	g.cInOff = off
	off += ctOut * L * bpl
	g.modupCoeffOff = off
	off += F * d * bpl
	g.modupNttOff = off
	off += F * d * stages * bpl
	g.evkOff = off
	off += d * ctOut * F * bpl
	g.prodOff = off
	off += ctOut * F * bpl
	g.mdInttOff = off
	off += ctOut * nP * stages * bpl
	g.mdAdviceOff = off
	off += ctOut * nP * bpl
	g.mdDivroundOff = off
	off += ctOut * L * bpl
	g.mdNttOff = off
	off += ctOut * L * stages * bpl
	g.ksOff = off
	off += ctOut * L * bpl
	g.resultOff = off
	off += ctOut * L * bpl
	g.relinBytes = off
	return g
}

// relinConstsMultiP: F = L + nP subring constants; [0,L) are Q primes, [L,L+nP) P.
func (vm *VM) relinConstsMultiP(L, nP int) relinConsts {
	return vm.relinConstsMultiPRings(vm.params.RingQ(), vm.params.RingP(), L, nP)
}

// relinConstsMultiPRings builds the per-factor NTT constants from EXPLICIT rings —
// used to self-check a giant-step key-switch captured in the BOOTSTRAP chain
// (60-bit stage primes), where vm.params (the 28-bit residual) would be wrong.
func (vm *VM) relinConstsMultiPRings(ringQ, ringP *ring.Ring, L, nP int) relinConsts {
	rc := relinConsts{sub: make([]subringConst, L+nP), mred: make([]uint64, L+nP)}
	for i := 0; i < L; i++ {
		rc.sub[i] = newSubringConst(ringQ.SubRings[i])
		rc.mred[i] = ringQ.SubRings[i].MRedConstant
	}
	for v := 0; v < nP; v++ {
		rc.sub[L+v] = newSubringConst(ringP.SubRings[v])
		rc.mred[L+v] = ringP.SubRings[v].MRedConstant
	}
	return rc
}

type relinMultiPSink struct {
	buf             []byte
	base, N, stages int
	g               relinMultiPLayout
}

func (s *relinMultiPSink) put(off int, vals []uint64) {
	o := s.base + off
	for k := 0; k < s.N; k++ {
		binary.LittleEndian.PutUint64(s.buf[o+k*8:], vals[k])
	}
}

func (s *relinMultiPSink) Poly(region string, idx int, vals []uint64) {
	switch region {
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

func (s *relinMultiPSink) Stage(region string, idx, stage int, vals []uint64) {
	switch region {
	case "modup_ntt":
		s.put(s.g.modupNttOff+(idx*s.stages+stage)*s.N*8, vals)
	case "md_ntt":
		s.put(s.g.mdNttOff+(idx*s.stages+stage)*s.N*8, vals)
	}
}

// captureRotateMultiP runs the multi-P instrumented rotation. Buffer layout:
// [relin_multip region | Q primes (L) | P primes (nP) | automorphism index (N)].
func (vm *VM) captureRotateMultiP(src *rlwe.Ciphertext, offset int16) (output *rlwe.Ciphertext, buf []byte, L, nP, d int, ok bool) {
	if len(src.Value) != 2 {
		return nil, nil, 0, 0, 0, false
	}
	N := 1 << vm.logN
	L = src.Level() + 1
	nP = len(vm.params.P())
	if L < 1 || nP < 2 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P rotate skipped: need nP>=2, got nP=%d\n", nP)
		return nil, nil, 0, 0, 0, false
	}
	d = vm.params.BaseRNSDecompositionVectorSize(L-1, nP-1)
	galEl := vm.params.GaloisElementForRotation(int(offset))
	index, err := ring.AutomorphismNTTIndex(N, vm.params.RingQ().NthRoot(), galEl)
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] multi-P rotate: automorphism index:", err)
		return nil, nil, 0, 0, 0, false
	}

	g := layoutRelinMultiP(N, L, nP, d)
	rc := vm.relinConstsMultiP(L, nP)
	total := g.relinBytes + (L+nP)*8 + N*8
	buf = make([]byte, total)
	for i := 0; i < L+nP; i++ {
		binary.LittleEndian.PutUint64(buf[g.relinBytes+i*8:], rc.sub[i].q)
	}
	for j := 0; j < N; j++ {
		binary.LittleEndian.PutUint64(buf[g.relinBytes+(L+nP)*8+j*8:], index[j])
	}

	sink := &relinMultiPSink{buf: buf, base: 0, N: N, stages: g.stages, g: g}
	output = ckks.NewCiphertext(vm.params, src.Degree(), src.Level())
	if err := vm.eval.AutomorphismMultiPTraced(src, galEl, output, sink); err != nil {
		chk(err, "automorphism multi-P traced")
		return nil, nil, 0, 0, 0, false
	}
	return output, buf, L, nP, d, true
}

// selfCheckRotateMultiP validates the captured multi-P rotate trace:
//
//	(1) MAC:     prod[k][fi] == Σ_i NTT_fi(modup_coeff[fi][i]) · evk[i][k][fi].
//	(2) advice:  NTT_{Pᵥ}(md_advice[k][v]) == prod[k][L+v]  (c_P roundtrip).
//	(3) modown:  ks[k][i] == (prod[k][i] − NTT(md_divround[k][i]))·P⁻¹ mod q_i,
//	             P=∏Pᵥ; and result[k] == γ(c_in[k] + ks[k]) (Lattigo output perm).
func (vm *VM) selfCheckRotateMultiP(buf []byte, L, nP, d int) {
	vm.selfCheckRotateMultiPRC(buf, L, nP, d, vm.relinConstsMultiP(L, nP))
}

// selfCheckRotateMultiPRC is selfCheckRotateMultiP with EXPLICIT per-factor
// constants (so a bootstrap-chain giant-step KS can be checked against the
// bootstrap rings rather than the residual vm.params).
func (vm *VM) selfCheckRotateMultiPRC(buf []byte, L, nP, d int, rc relinConsts) {
	N := 1 << vm.logN
	g := layoutRelinMultiP(N, L, nP, d)
	F := L + nP
	index := make([]uint64, N)
	for j := 0; j < N; j++ {
		index[j] = binary.LittleEndian.Uint64(buf[g.relinBytes+F*8+j*8:])
	}
	get := func(off, idx int) []uint64 {
		v := make([]uint64, N)
		o := off + idx*N*8
		for k := 0; k < N; k++ {
			v[k] = binary.LittleEndian.Uint64(buf[o+k*8:])
		}
		return v
	}
	bad := 0

	// (1) MAC over d digits, every factor fi (no diagonal).
	for k := 0; k < g.ctOut; k++ {
		for fi := 0; fi < F; fi++ {
			qfi := rc.sub[fi].q
			prodF := get(g.prodOff, k*F+fi)
			mac := make([]uint64, N)
			for i := 0; i < d; i++ {
				st := forwardNTTStages(get(g.modupCoeffOff, fi*d+i), rc.sub[fi])
				ntt := st[len(st)-1]
				evk := get(g.evkOff, (i*g.ctOut+k)*F+fi)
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
	}

	// (2) advice roundtrip: NTT_{Pᵥ}(md_advice[k][v]) == prod[k][L+v].
	for k := 0; k < g.ctOut; k++ {
		for v := 0; v < nP; v++ {
			adv := get(g.mdAdviceOff, k*nP+v)
			reP := forwardNTTStages(adv, rc.sub[L+v])
			prodP := get(g.prodOff, k*F+L+v)
			last := reP[len(reP)-1]
			for x := 0; x < N; x++ {
				if last[x] != prodP[x] {
					bad++
				}
			}
		}
	}

	// (3) mod-down relation + output permutation.
	for k := 0; k < g.ctOut; k++ {
		for i := 0; i < L; i++ {
			qi := rc.sub[i].q
			// P = ∏ Pᵥ mod qi, then invert.
			pmod := uint64(1)
			for v := 0; v < nP; v++ {
				pmod = mulModU(pmod, rc.sub[L+v].q%qi, qi)
			}
			invP := modInverse(pmod, qi)
			prodI := get(g.prodOff, k*F+i)
			divr := get(g.mdDivroundOff, k*L+i)
			ks := get(g.ksOff, k*L+i)
			cIn := get(g.cInOff, k*L+i)
			res := get(g.resultOff, k*L+i)
			st := forwardNTTStages(divr, rc.sub[i])
			D := st[len(st)-1]
			inter := make([]uint64, N)
			for x := 0; x < N; x++ {
				ksx := mulModU(subModU(prodI[x], D[x], qi), invP, qi)
				if ksx != ks[x] {
					bad++
				}
				inter[x] = addModU(cIn[x], ks[x], qi)
			}
			for j := 0; j < N; j++ {
				if res[j] != inter[index[j]] {
					bad++
				}
			}
		}
	}

	vm.lastSelfCheckOK = bad == 0
	if bad == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rotate multi-P: PASS (L=%d nP=%d d=%d)\n", L, nP, d)
	} else {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rotate multi-P: FAIL (%d mismatches, L=%d nP=%d d=%d)\n", bad, L, nP, d)
	}
}
