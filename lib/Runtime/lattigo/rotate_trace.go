package main

// Canonical-residue ROTATE (Galois key-switch) trace producer for the Lattigo
// vFHE proof. Mirrors Lattigo's ACTUAL execution order (evaluator_automorphism.go
// Automorphism), which differs from SEAL's:
//
//   Lattigo:  ks = GadgetProduct(c1, galoisKey)   // key-switch c1 (un-permuted)
//             inter = (c0 + ks0, ks1)
//             output = gamma(inter)                // permute the OUTPUT
//
//   SEAL:     output = gamma(c0) + GadgetProduct(gamma(c1))  // permute the INPUT
//
// So the proof is the Lattigo key-switch of c1 (same gadget MATH as relin: centered
// mod-up + MAC + mod-down) followed by an OUTPUT permutation using Lattigo's own
// automorphism index (ring.AutomorphismNTTIndex), appended to the trace verbatim.
// We do NOT reshape the trace to fit SEAL's input-permutation do_perm.
//
// Buffer = [layout_relin region | digit primes (L) | automorphism index (N)].
// fused=false (standalone key-switch, no multiply prefix), centered_modup=true.

import (
	"encoding/binary"
	"fmt"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// captureRotateTrace runs the SEAL-style instrumented rotation:
// ckks.AutomorphismTraced both produces the rotated `output` and emits the
// engine's real Galois key-switch internals (key-switch of c1 + the output
// automorphism) into a standalone [relin | digit primes (L) | automorphism index
// (N)] buffer via relinSink (base=0). No replay. Returns output, the buffer, the
// base-limb count L, and the special prime P (aux_prime).
func (vm *VM) captureRotateTrace(src *rlwe.Ciphertext, offset int16) (output *rlwe.Ciphertext, modCount uint32, pPrime uint64, buf []byte, ok bool) {
	if len(src.Value) != 2 {
		return nil, 0, 0, nil, false
	}
	N := 1 << vm.logN
	L := src.Level() + 1
	if L < 1 {
		return nil, 0, 0, nil, false
	}
	if len(vm.params.P()) != 1 {
		fmt.Fprintf(os.Stderr,
			"[LATTIGO_HEVM] rotate trace skipped: requires one special prime (nP=1); got nP=%d\n",
			len(vm.params.P()))
		return nil, 0, 0, nil, false
	}
	galEl := vm.params.GaloisElementForRotation(int(offset))
	index, err := ring.AutomorphismNTTIndex(N, vm.params.RingQ().NthRoot(), galEl)
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] rotate: automorphism index:", err)
		return nil, 0, 0, nil, false
	}

	g := layoutRelin(N, L)
	rc := vm.relinConstsAtLevel(L)
	pPrime = rc.sub[L].q
	// Standalone (fused=false): relin region at offset 0, then digit primes (L) and
	// the automorphism index (N) the prover binds output = gamma(c_in + ks) with.
	relinBytes := g.relinBytes
	total := relinBytes + L*8 + N*8
	buf = make([]byte, total)
	for J := 0; J < L; J++ {
		binary.LittleEndian.PutUint64(buf[relinBytes+J*8:], rc.sub[J].q)
	}
	for j := 0; j < N; j++ {
		binary.LittleEndian.PutUint64(buf[relinBytes+L*8+j*8:], index[j])
	}

	sink := &relinSink{buf: buf, base: 0, N: N, stages: g.stages, g: g}
	output = ckks.NewCiphertext(vm.params, src.Degree(), src.Level())
	if err := vm.eval.AutomorphismTraced(src, galEl, output, sink); err != nil {
		chk(err, "automorphism traced")
		return nil, 0, 0, nil, false
	}
	return output, uint32(L), pPrime, buf, true
}

// selfCheckRotate verifies the captured rotate trace: (a) MAC reproduces prod from
// c1 + galois key, (b) mod-down relation, (c) the OUTPUT permutation
// output = gamma(c_in + ks) holds against Lattigo's appended index.
func (vm *VM) selfCheckRotate(buf []byte, L int) {
	N := 1 << vm.logN
	g := layoutRelin(N, L)
	rc := vm.relinConstsAtLevel(L)
	P := rc.sub[L].q
	relinBytes := g.relinBytes
	index := make([]uint64, N)
	for j := 0; j < N; j++ {
		index[j] = binary.LittleEndian.Uint64(buf[relinBytes+L*8+j*8:])
	}
	get := func(off int) []uint64 {
		v := make([]uint64, N)
		for k := 0; k < N; k++ {
			v[k] = binary.LittleEndian.Uint64(buf[off+k*8:])
		}
		return v
	}
	bad := 0
	for k := 0; k < g.ctOut; k++ {
		prodP := get(g.prodOff + (k*g.F+L)*N*8)
		_, cP := inverseNTTStages(prodP, rc.sub[L])
		for fi := 0; fi < g.F; fi++ {
			qfi := rc.sub[fi].q
			prodF := get(g.prodOff + (k*g.F+fi)*N*8)
			mac := make([]uint64, N)
			for J := 0; J < L; J++ {
				evk := get(g.evkOff + ((J*g.ctOut+k)*g.F+fi)*N*8)
				var ntt []uint64
				if fi < L && fi == J {
					ntt = get(g.targetOff + J*N*8)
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
			inter := make([]uint64, N)
			for x := 0; x < N; x++ {
				ks := mulModU(subModU(prodI[x], D[x], qi), invP, qi)
				inter[x] = addModU(cIn[x], ks, qi)
				// c_P binding within +-P.
				if divr[x] != cP[x]%qi && divr[x] != subModU(cP[x]%qi, P%qi, qi) {
					bad++
				}
			}
			// (c) output permutation: result[j] == inter[index[j]].
			for j := 0; j < N; j++ {
				if res[j] != inter[index[j]] {
					bad++
				}
			}
		}
	}
	vm.lastSelfCheckOK = bad == 0
	if bad == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rotate: PASS (%d base limbs)\n", L)
	} else {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rotate: FAIL (%d mismatches)\n", bad)
	}
}
