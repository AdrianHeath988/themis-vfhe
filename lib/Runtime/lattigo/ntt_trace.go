package main

// Canonical-residue NTT/iNTT trace producer for the Lattigo rescale proof.
//
// Per the vFHE design decision (algorithm-faithful, canonical residues): the
// proof gadgets follow LATTIGO'S OWN (i)NTT schedule and rescale rounding, but
// over fully-reduced residues — Montgomery/lazy form is a representation detail,
// not part of the FHE math. So we reproduce Lattigo's butterfly network exactly
// (same index pairing, same bit-reversed root table, same Gentleman-Sande
// inverse with the trailing N^-1), only canonicalised, and dump the per-stage
// scratch the CT_NTT_lattigo / GS_INTT_lattigo gadgets read.
//
// Schedule references (external/v-lattigo/ring):
//   forward  nttLazy   (ntt.go): m=1,2,..; t=N/2>>; W=RootsForward[m+i];
//                                 butterfly X=U+W*V, Y=U-W*V; pairs (2it+j,+t).
//   inverse  inttLazy  (ntt.go): m=N..2; h=m/2; t=1<<; W=RootsBackward[h+i];
//                                 invbutterfly X=U+V, Y=(U-V)*W; then x N^-1.
// RootsForward/Backward are psi^bitrev(k) / psiInv^bitrev(k) (subring.go), i.e.
// the SAME twiddle the SEAL gadget recovers — declared here independently and
// de-Montgomerised, not borrowed from the SEAL path.

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
)

// subringConst holds one limb's canonical (non-Montgomery) NTT constants.
type subringConst struct {
	q    uint64
	cf   []uint64 // forward roots, canonical: cf[k] = psi^bitrev(k) mod q
	cb   []uint64 // backward roots, canonical: cb[k] = psiInv^bitrev(k) mod q
	nInv uint64   // N^-1 mod q, canonical
	n    int
}

// newSubringConst de-Montgomerises a Lattigo SubRing's NTT tables so the trace
// and gadgets operate on plain residues. IMForm(x) = x * R^-1 mod q undoes the
// Montgomery form Lattigo stores its roots in.
func newSubringConst(s *ring.SubRing) subringConst {
	q := s.Modulus
	mred := s.MRedConstant
	n := s.N
	half := n // RootsForward has NthRoot>>1 == N entries; we index [0,N).
	cf := make([]uint64, half)
	cb := make([]uint64, half)
	for k := 0; k < half; k++ {
		cf[k] = ring.IMForm(s.RootsForward[k], q, mred)
		cb[k] = ring.IMForm(s.RootsBackward[k], q, mred)
	}
	return subringConst{
		q:    q,
		cf:   cf,
		cb:   cb,
		nInv: ring.IMForm(s.NInv, q, mred),
		n:    n,
	}
}

func mulModU(a, b, q uint64) uint64 {
	hi, lo := bits.Mul64(a%q, b%q)
	_, rem := bits.Div64(hi, lo, q)
	return rem
}
func addModU(a, b, q uint64) uint64 { return (a%q + b%q) % q }
func subModU(a, b, q uint64) uint64 { return (a%q + q - b%q) % q }

// modInverse returns a^-1 mod q for prime q.
func modInverse(a, q uint64) uint64 { return ring.ModExp(a%q, q-2, q) }

// forwardNTTStages computes the canonical forward NTT of coefficient-domain
// `in` (length n) following Lattigo's nttLazy schedule. Returns `logn`
// snapshots; stages[s] is the full array state after butterfly stage s, and
// stages[logn-1] == NTT(in). This is exactly the trace the CT_NTT gadget reads
// (one state per stage, last == output).
func forwardNTTStages(in []uint64, sc subringConst) [][]uint64 {
	n, q := sc.n, sc.q
	logn := bits.TrailingZeros(uint(n))
	p := make([]uint64, n)
	for i := range in {
		p[i] = in[i] % q
	}
	stages := make([][]uint64, logn)
	t := n >> 1
	sidx := 0
	for m := 1; m < n; m <<= 1 {
		for i := 0; i < m; i++ {
			w := sc.cf[m+i]
			j1 := 2 * i * t
			for j := j1; j < j1+t; j++ {
				x := p[j]
				wy := mulModU(w, p[j+t], q)
				p[j] = addModU(x, wy, q)
				p[j+t] = subModU(x, wy, q)
			}
		}
		snap := make([]uint64, n)
		copy(snap, p)
		stages[sidx] = snap
		sidx++
		t >>= 1
	}
	return stages
}

// inverseNTTStages computes the canonical inverse NTT of evaluation-domain `in`
// following Lattigo's inttLazy (Gentleman-Sande) schedule. Returns `logn` stage
// snapshots plus the normalised result out == iNTT(in).
//
// Stage normalisation contract (matches GS_INTT_gadget): the gadget applies the
// N^-1 factor on the LAST stage only (n_factor=N there, 1 elsewhere) and assigns
// each butterfly's output variable from the stage snapshot — so the middle
// stages are RAW (un-normalised) and the LAST stage snapshot must already be the
// normalised output (== out == the bound advice c_last). We therefore overwrite
// the final raw snapshot with `out` below; the per-butterfly N constraint then
// holds (raw = N*out) and the output binds to advice.
func inverseNTTStages(in []uint64, sc subringConst) (stages [][]uint64, out []uint64) {
	n, q := sc.n, sc.q
	logn := bits.TrailingZeros(uint(n))
	p := make([]uint64, n)
	for i := range in {
		p[i] = in[i] % q
	}
	stages = make([][]uint64, logn)
	sidx := 0
	t := 1
	for m := n; m > 1; m >>= 1 {
		h := m >> 1
		for i := 0; i < h; i++ {
			w := sc.cb[h+i]
			j1 := 2 * i * t
			for j := j1; j < j1+t; j++ {
				u, v := p[j], p[j+t]
				p[j] = addModU(u, v, q)
				p[j+t] = mulModU(subModU(u, v, q), w, q)
			}
		}
		snap := make([]uint64, n)
		copy(snap, p)
		stages[sidx] = snap
		sidx++
		t <<= 1
	}
	out = make([]uint64, n)
	for k := 0; k < n; k++ {
		out[k] = mulModU(p[k], sc.nInv, q)
	}
	// Last-stage snapshot carries the N^-1 normalisation (see contract above):
	// the GS_INTT gadget's final-stage constraint multiplies it by N to recover
	// the raw butterfly sum, and binds it to the advice c_last.
	stages[len(stages)-1] = out
	return stages, out
}

// ---- Rescale trace assembly (mirrors vfhe::layout_rescale) ----
//
// Buffer regions, in order: operand (all in-limbs), iNTT scratch of the dropped
// limb, advice (= c_last coeff), divide-and-round coeff (per surviving limb),
// NTT scratch (per surviving limb), result (surviving limbs). Indexing matches
// the C++ prove_rescale / prove_rescale_dropped readers exactly:
//   operand  [comp][in_limb][coeff]      intt   [comp][stage][coeff]
//   advice   [comp][coeff]               divround [comp][out_limb][coeff]
//   ntt      [comp][out_limb][stage][coeff]   result [comp][out_limb][coeff]

type rescaleLayout struct {
	operandOff, inttOff, adviceOff, divroundOff, nttOff, resultOff, total int
}

// rescaleSink implements ring.TraceSink, writing the canonical-residue regions
// emitted by ring.DivRoundByLastModulusNTTTraced into a vfhe::layout_rescale
// buffer. Region/idx/stage indexing mirrors the C++ prove_rescale readers (and
// the now-removed Go reconstruction); see the region map above.
type rescaleSink struct {
	buf       []byte
	N, stages int
	L         rescaleLayout
}

func (s *rescaleSink) put(off int, vals []uint64) {
	for k := 0; k < s.N; k++ {
		binary.LittleEndian.PutUint64(s.buf[off+k*8:], vals[k])
	}
}

func (s *rescaleSink) Poly(region string, idx int, vals []uint64) {
	switch region {
	case "operand":
		s.put(s.L.operandOff+idx*s.N*8, vals)
	case "advice":
		s.put(s.L.adviceOff+idx*s.N*8, vals)
	case "divround":
		s.put(s.L.divroundOff+idx*s.N*8, vals)
	case "result":
		s.put(s.L.resultOff+idx*s.N*8, vals)
	}
}

func (s *rescaleSink) Stage(region string, idx, stage int, vals []uint64) {
	switch region {
	case "intt":
		s.put(s.L.inttOff+(idx*s.stages+stage)*s.N*8, vals)
	case "ntt":
		s.put(s.L.nttOff+(idx*s.stages+stage)*s.N*8, vals)
	}
}

// captureRescale runs the SEAL-style instrumented rescale: ckks.RescaleTraced
// both produces `out` and emits the real divide-and-round internals into the
// layout buffer via rescaleSink. No replay — the trace is the engine's own
// computation. Returns the buffer, surviving-limb count, and dropped prime.
func (vm *VM) captureRescale(in, out *rlwe.Ciphertext) (buf []byte, modCount uint32, qLast uint64, ok bool) {
	ctSize := len(in.Value)
	if ctSize != 2 {
		return nil, 0, 0, false
	}
	inLimbs := in.Level() + 1
	outLimbs := inLimbs - 1
	if outLimbs < 1 {
		return nil, 0, 0, false
	}
	N := 1 << vm.logN
	qLast = vm.params.RingQ().SubRings[in.Level()].Modulus
	L := layoutRescale(N, inLimbs, ctSize)
	buf = make([]byte, L.total)
	sink := &rescaleSink{buf: buf, N: N, stages: bits.TrailingZeros(uint(N)), L: L}
	if err := vm.eval.RescaleTraced(in, out, sink); err != nil {
		chk(err, "rescale traced")
		return nil, 0, 0, false
	}
	return buf, uint32(outLimbs), qLast, true
}

func layoutRescale(N, inLimbs, ctSize int) rescaleLayout {
	bpl := N * 8
	outLimbs := inLimbs - 1
	stages := bits.TrailingZeros(uint(N))
	var L rescaleLayout
	off := 0
	L.operandOff = off
	off += ctSize * inLimbs * bpl
	L.inttOff = off
	off += stages * ctSize * 1 * bpl
	L.adviceOff = off
	off += ctSize * 1 * bpl
	L.divroundOff = off
	off += ctSize * outLimbs * bpl
	L.nttOff = off
	off += stages * ctSize * outLimbs * bpl
	L.resultOff = off
	off += ctSize * outLimbs * bpl
	L.total = off
	return L
}

// selfCheckRescale recomputes the rescale relations from the assembled buffer
// (validating both the math and the byte layout), mirroring the add/mul
// selfCheck. Checks, per ct component and surviving limb i:
//   (a) NTT(advice) == operand_last           (advice = iNTT(dropped limb))
//   (b) (operand_i - NTT(delta_i)) * q_last^-1 == result_i   (rescale relation)
//   (c) delta_i ≡ c_last (mod q_i) up to the ±q_last centering wrap
func (vm *VM) selfCheckRescale(buf []byte, inLimbs int) {
	N := 1 << vm.logN
	ctSize := 2
	outLimbs := inLimbs - 1
	ringQ := vm.params.RingQ()
	sub := make([]subringConst, inLimbs)
	for l := 0; l < inLimbs; l++ {
		sub[l] = newSubringConst(ringQ.SubRings[l])
	}
	d := inLimbs - 1
	qLast := sub[d].q
	L := layoutRescale(N, inLimbs, ctSize)
	get := func(off int) []uint64 {
		v := make([]uint64, N)
		for k := 0; k < N; k++ {
			v[k] = binary.LittleEndian.Uint64(buf[off+k*8:])
		}
		return v
	}
	bad := 0
	for p := 0; p < ctSize; p++ {
		opLast := get(L.operandOff + (p*inLimbs+d)*N*8)
		advice := get(L.adviceOff + p*N*8)
		// (a) NTT(advice) == operand_last
		reNTT := forwardNTTStages(advice, sub[d])
		fin := reNTT[len(reNTT)-1]
		for k := 0; k < N; k++ {
			if fin[k] != opLast[k]%qLast {
				bad++
			}
		}
		for i := 0; i < outLimbs; i++ {
			qi := sub[i].q
			invq := modInverse(qLast, qi)
			opI := get(L.operandOff + (p*inLimbs+i)*N*8)
			delta := get(L.divroundOff + (p*outLimbs+i)*N*8)
			res := get(L.resultOff + (p*outLimbs+i)*N*8)
			Dst := forwardNTTStages(delta, sub[i])
			Di := Dst[len(Dst)-1]
			for k := 0; k < N; k++ {
				// (b) rescale relation
				lhs := mulModU(subModU(opI[k], Di[k], qi), invq, qi)
				if lhs != res[k]%qi {
					bad++
				}
				// (c) delta_i bound to c_last up to ±q_last wrap
				cl := advice[k] % qi
				clWrap := subModU(advice[k], qLast, qi)
				if delta[k] != cl && delta[k] != clWrap {
					bad++
				}
			}
		}
	}
	vm.lastSelfCheckOK = bad == 0
	if bad == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rescale: PASS (%d limbs)\n", outLimbs)
	} else {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck rescale: FAIL (%d mismatches)\n", bad)
	}
}
