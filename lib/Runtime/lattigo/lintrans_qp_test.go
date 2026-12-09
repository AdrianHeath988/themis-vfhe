package main

import (
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// TestLinTransQPSelfCheck drives the REAL bootstrap capture path
// (captureModUp → proveBootstrap) so the BSGS linear-transform inner-sum
// self-check runs over genuine CoeffsToSlots / SlotsToCoeffs data, now in BOTH
// the Q and P RNS bases (gadgetLinTrans checks lt*_in/_w/_out and lt*_inP/_wP/_outP).
// A PASS confirms the P-domain capture (which feeds the giant-step key-switch) is
// faithful. Heavy (LogN=15 bootstrap); skipped under -short.
func TestLinTransQPSelfCheck(t *testing.T) {
	if testing.Short() {
		t.Skip("real LogN=15 bootstrap is heavy; skipped under -short")
	}
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_Q0BITS", "60")
	t.Setenv("HECATE_LATTIGO_SCALE", "26")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	// RUN_LINTRANS_QP_SNARK=1 drives the real lattice-zkSNARK prover for the Q AND
	// P inner sums (heavy CRS; use HECATE_CRS_CACHE=1). Default: math self-check only.
	sink := "selfcheck"
	if os.Getenv("RUN_LINTRANS_QP_SNARK") == "1" {
		sink = "lattice"
		os.Setenv("HECATE_VFHE_ONLY", "lintrans")
		defer os.Unsetenv("HECATE_VFHE_ONLY")
	}
	os.Setenv("HECATE_VFHE_SINK", sink)
	defer os.Unsetenv("HECATE_VFHE_SINK")

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper: %v", err)
	}

	vals := []float64{0.1, 0.2, 0.3, 0.4}
	data := make([]float64, vm.slots)
	for i := range data {
		data[i] = vals[i%len(vals)]
	}
	pt := ckks.NewPlaintext(vm.params, 0)
	if err := vm.encoder.Encode(data, pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	if len(vm.ciphers) == 0 {
		vm.ciphers = make([]*rlwe.Ciphertext, 1)
	}
	vm.ciphers[0] = ct

	_, ms, levelQ, levelP, ok := vm.captureModUp(0)
	if !ok {
		t.Fatal("captureModUp failed")
	}
	vm.proveBootstrap(ms, levelQ, levelP)
	if !vm.lastSelfCheckOK {
		t.Error("bootstrap self-check failed (see Q+P LinTrans verdict above)")
	}
}
