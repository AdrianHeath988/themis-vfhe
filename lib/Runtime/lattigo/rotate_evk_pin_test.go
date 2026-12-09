package main

// DOES THE CLIENT PIN THE KEY THE PROVER ACTUALLY USED? (rotate)
//
// The endpoint check compares a digest of the client's evaluation-key slice against
// the `evk` port of the proof's statement. On a real ToyAllOps run all 12 RELIN
// records agree and all 12 ROTATE records disagree -- deterministically, byte for
// byte, across a dozen runs -- even though both families go through the same client
// code (evkSliceIMForm, el[J][0][k] + ring.IMForm) and the same tracer emission
// (emitEvk, el[i][0][k] + ring.IMForm).
//
// A mismatch there is reported as [MISMATCH] "server's value differs from yours",
// which is indistinguishable from the substitution attack the check exists to catch.
// So it must not be guessed at: either the client is pinning the wrong key and the
// check is broken, or the prover is switching under a key the client never
// published and the check is right. This test measures WHICH, by taking both sides
// from one process and comparing the bytes.
//
// It deliberately does not go through the HEVM/bytecode path: the question is about
// the two derivations, and the fewer layers between them the sharper the answer.
//
// (rotate_isolation_test.go records the standing suspicion this is downstream of:
// "Lattigo reports NO error, so the key is found; the question is whether it is the
// RIGHT key.")

import (
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// evkRecorder captures every `evk` polynomial the traced gadget product emits,
// keyed by the stream index the emitter computes, and forwards everything to the
// real sink so the traced path behaves exactly as it does in a run.
type evkRecorder struct {
	inner ring.TraceSink
	evk   map[int][]uint64
}

func (r *evkRecorder) Poly(region string, idx int, vals []uint64) {
	if region == "evk" {
		cp := make([]uint64, len(vals))
		copy(cp, vals)
		r.evk[idx] = cp
	}
	if r.inner != nil {
		r.inner.Poly(region, idx, vals)
	}
}

func (r *evkRecorder) Stage(region string, idx, stage int, vals []uint64) {
	if r.inner != nil {
		r.inner.Stage(region, idx, stage, vals)
	}
}

func TestRotateEvkPinMatchesProver(t *testing.T) {
	// SWEEP THE LEVEL. The first version of this probe ran only at MaxLevel and
	// passed, which proved nothing about the failure: the rotate that mismatches in
	// a real ToyAllOps run sits at mod_count 2, and the whole evk story is
	// level-dependent -- a bucketed board is built at the blueprint cap and
	// zero-fills digits [Lq..Lq_bp), so which slices are real key material and which
	// are padding changes with the level. Measuring at the wrong operating point is
	// how a probe reports health the system does not have.
	for _, lvl := range []int{-1, 1, 2, 3} {
		name := "level=max"
		if lvl >= 0 {
			name = "level=" + itoa(lvl)
		}
		t.Run(name, func(t *testing.T) { rotateEvkPinAt(t, lvl) })
	}
}

// rotateEvkPinAt compares the two derivations with the input ciphertext at `lvl`
// (-1 = MaxLevel), i.e. with L = lvl+1 RNS limbs feeding the key-switch.
func rotateEvkPinAt(t *testing.T, lvl int) {
	const step = 1

	// Build the VM the way vm.go does for a rotate: one Galois key for this step,
	// wrapped with the relin key in a MemEvaluationKeySet. evkSet is set explicitly
	// because that is what the CLIENT side (galoisKeyForCrsID) looks the key up in.
	vm := newTestVM(t)
	galEl := vm.params.GaloisElementForRotation(step)
	kgen := rlwe.NewKeyGenerator(vm.params)
	gks := kgen.GenGaloisKeysNew([]uint64{galEl}, vm.sk)
	evkSet := rlwe.NewMemEvaluationKeySet(vm.rlk, gks...)
	vm.evkSet = evkSet
	vm.eval = ckks.NewEvaluator(vm.params, evkSet)

	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	encLevel := vm.params.MaxLevel()
	if lvl >= 0 {
		encLevel = lvl
	}
	ctA := encParts(t, vm, a, encLevel, scale)

	N := 1 << vm.logN
	L := ctA.Level() + 1
	if len(vm.params.P()) != 1 {
		t.Skipf("this probe assumes one special prime; got nP=%d", len(vm.params.P()))
	}

	// Drive the same traced automorphism captureRotateTrace drives, but through a
	// recording sink so the prover's evk bytes are available directly rather than
	// having to be dug back out of the packed trace buffer.
	g := layoutRelin(N, L)
	buf := make([]byte, g.relinBytes)
	rec := &evkRecorder{
		inner: &relinSink{buf: buf, base: 0, N: N, stages: g.stages, g: g},
		evk:   map[int][]uint64{},
	}
	out := ckks.NewCiphertext(vm.params, ctA.Degree(), ctA.Level())
	if err := vm.eval.AutomorphismTraced(ctA, galEl, out, rec); err != nil {
		t.Fatalf("AutomorphismTraced: %v", err)
	}
	if len(rec.evk) == 0 {
		t.Fatalf("the traced rotate emitted no evk polynomials — this probe is "+
			"pointed at the wrong path (captured regions: %d)", len(rec.evk))
	}

	// The CLIENT's side: exactly the lookup evk_expect.go performs for a rotate
	// crs_id whose variant token is "off<step>".
	gk, err := vm.evkSet.GetGaloisKey(vm.params.GaloisElementForRotation(step))
	if err != nil || gk == nil {
		t.Fatalf("client lookup: no Galois key for step %d: %v", step, err)
	}

	// Index formula from the emitter: (J*ctOut+k)*F+fi, with F factors (L Q limbs
	// then the single P at fi == L) and ctOut == 2 output components.
	const ctOut = 2
	F := L + 1

	mismatch, checked := 0, 0
	var firstJ, firstK, firstFi, firstX int
	var gotV, wantV uint64
	for J := 0; J < L; J++ {
		for k := 0; k < ctOut; k++ {
			for fi := 0; fi <= L; fi++ {
				got, ok := rec.evk[(J*ctOut+k)*F+fi]
				if !ok {
					continue // digit/factor this rotate did not emit
				}
				want := vm.evkSliceIMForm(gk.Value, J, k, fi, L)
				if want == nil {
					t.Errorf("client produced no slice for (J=%d,k=%d,fi=%d) but the "+
						"prover emitted one — the two disagree about the key's SHAPE",
						J, k, fi)
					continue
				}
				checked++
				if len(want) != len(got) {
					t.Fatalf("(J=%d,k=%d,fi=%d): client slice %d coeffs, prover %d",
						J, k, fi, len(want), len(got))
				}
				for x := range got {
					if got[x] != want[x] {
						if mismatch == 0 {
							firstJ, firstK, firstFi, firstX = J, k, fi, x
							gotV, wantV = got[x], want[x]
						}
						mismatch++
						break
					}
				}
			}
		}
	}

	t.Logf("compared %d evk slices (N=%d, L=%d, galEl=%d)", checked, N, L, galEl)
	if checked == 0 {
		t.Fatalf("no slice was compared — the index formula does not match the emitter")
	}
	if mismatch != 0 {
		t.Fatalf("ROTATE evk MISMATCH: %d/%d slices differ.\n"+
			"  first: J=%d k=%d fi=%d coeff=%d  prover=%d  client=%d\n"+
			"  Both sides ran in THIS process off the same MemEvaluationKeySet, so a "+
			"difference here is not provenance — it is the two derivations disagreeing "+
			"about which slice of the key the board consumes.",
			mismatch, checked, firstJ, firstK, firstFi, firstX, gotV, wantV)
	}
}
