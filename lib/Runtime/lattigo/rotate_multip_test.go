package main

import (
	"encoding/binary"
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// TestDumpRotateMultiP captures a SMALL-N multi-P rotate and writes the trace
// buffer + a metadata header to ROTATE_MULTIP_OUT for the standalone C++ prover
// (prove_relin_multip). Header (little-endian u64): N, L, nP, d, then the L Q
// primes, then the nP P primes (so the prover needn't reparse the buffer tail).
func TestDumpRotateMultiP(t *testing.T) {
	out := os.Getenv("ROTATE_MULTIP_OUT")
	if out == "" {
		t.Skip("set ROTATE_MULTIP_OUT=<file> to dump a small-N multi-P rotate trace")
	}
	logn := os.Getenv("DUMP_LOGN")
	if logn == "" {
		logn = "9"
	}
	t.Setenv("HECATE_LATTIGO_LOGN", logn)
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	step := 1
	vm, _ := rotVM(t, step)
	if len(vm.params.P()) < 2 {
		t.Skipf("need nP>=2, got %d", len(vm.params.P()))
	}
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	_, buf, L, nP, d, ok := vm.captureRotateMultiP(ctA, int16(step))
	if !ok {
		t.Fatalf("captureRotateMultiP ok=false")
	}
	vm.selfCheckRotateMultiP(buf, L, nP, d)
	if !vm.lastSelfCheckOK {
		t.Fatalf("self-check failed; refusing to dump")
	}
	N := 1 << vm.logN
	Q := vm.params.Q()
	P := vm.params.P()
	hdr := make([]byte, (4+L+nP)*8)
	put := func(i int, v uint64) { binary.LittleEndian.PutUint64(hdr[i*8:], v) }
	put(0, uint64(N))
	put(1, uint64(L))
	put(2, uint64(nP))
	put(3, uint64(d))
	for i := 0; i < L; i++ {
		put(4+i, Q[i])
	}
	for v := 0; v < nP; v++ {
		put(4+L+v, P[v])
	}
	if err := os.WriteFile(out, append(hdr, buf...), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("dumped N=%d L=%d nP=%d d=%d buf=%d bytes; Q=%v P=%v", N, L, nP, d, len(buf), Q, P)
}

// TestRotateMultiPSelfCheck validates the MULTI-special-prime (nP>=2) key-switch
// (rotate) trace capture + self-check on a real rotation — the model the bootstrap
// CoeffsToSlots giant-step key-switch needs (the single-P relin_trace.go path can't
// model the grouped RNS decomposition). PASS ⇒ the grouped-decomposition MAC +
// multi-P ÷P mod-down capture is faithful, de-risking the C++ multi-P prover.
func TestRotateMultiPSelfCheck(t *testing.T) {
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2") // 2 special primes ⇒ grouped decomposition
	step := 1
	vm, _ := rotVM(t, step)
	if len(vm.params.P()) < 2 {
		t.Skipf("need nP>=2 special primes, got %d", len(vm.params.P()))
	}
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)

	output, buf, L, nP, d, ok := vm.captureRotateMultiP(ctA, int16(step))
	if !ok {
		t.Fatalf("captureRotateMultiP ok=false")
	}
	t.Logf("multi-P rotate trace: %d bytes, L=%d nP=%d d=%d", len(buf), L, nP, d)

	vm.selfCheckRotateMultiP(buf, L, nP, d)
	if !vm.lastSelfCheckOK {
		t.Fatalf("multi-P rotate selfcheck FAILED")
	}

	// Fidelity: the traced multi-P rotate must be residue-EXACT vs the real engine
	// Rotate (the capture is only meaningful if it reproduces the real key-switch).
	N := 1 << vm.logN
	realOut := ckks.NewCiphertext(vm.params, 1, vm.params.MaxLevel())
	if err := vm.eval.Rotate(ctA, step, realOut); err != nil {
		t.Fatal(err)
	}
	Q := vm.params.Q()
	diff, diffModQ := 0, 0
	for k := 0; k < 2; k++ {
		for l := 0; l <= output.Level() && l <= realOut.Level(); l++ {
			ql := Q[l]
			for x := 0; x < N; x++ {
				o, r := output.Value[k].Coeffs[l][x], realOut.Value[k].Coeffs[l][x]
				if o != r {
					diff++
				}
				if o%ql != r%ql {
					diffModQ++
				}
			}
		}
	}
	t.Logf("traced vs real Rotate: %d raw mismatches, %d mismatches mod q", diff, diffModQ)
	diff = diffModQ
	if diff > 0 {
		t.Errorf("traced multi-P rotate diverges from real Rotate: %d coeff mismatches", diff)
	} else {
		t.Logf("traced multi-P rotate is residue-EXACT vs real Rotate")
	}
}
