package main

import (
	"encoding/json"
	"math"
	"math/big"
	"math/bits"
	"os"
	"path/filepath"
	"testing"

	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func adic(p uint64) int { return bits.TrailingZeros64(p - 1) }

func TestChainDump(t *testing.T) {
	if os.Getenv("RUN_CHAIN_DUMP") != "1" {
		t.Skip("set RUN_CHAIN_DUMP=1")
	}
	// catalog slot values, for the binding check
	type slot struct {
		ID       string `json:"id"`
		Role     string `json:"role"`
		BitWidth int    `json:"bit_width"`
		Value    string `json:"value"`
	}
	var cf struct {
		Slots []slot `json:"slots"`
	}
	raw, err := os.ReadFile(filepath.Join(os.Getenv("HECATE"), "include", "vfhe", "prime_catalog.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &cf); err != nil {
		t.Fatal(err)
	}
	known := map[uint64]string{}
	for _, s := range cf.Slots {
		v, ok := new(big.Int).SetString(s.Value, 10)
		if ok {
			known[v.Uint64()] = s.ID
		}
	}

	vm := newTestVM(t)
	bp, err := vm.bootstrapParams()
	if err != nil {
		t.Fatalf("bootstrapParams: %v", err)
	}
	p := bp.BootstrappingParameters
	unbound := 0
	dump := func(tag string, ps []uint64) {
		for i, q := range ps {
			id, ok := known[q]
			if !ok {
				id = "*** NOT IN CATALOG ***"
				unbound++
			}
			t.Logf("  %s[%2d] %20d  %2d bits  2adic=%2d  %s",
				tag, i, q, bits.Len64(q), adic(q), id)
		}
	}
	t.Logf("LogN=%d  #Q=%d  #P=%d", p.LogN(), len(p.Q()), len(p.P()))
	dump("Q", p.Q())
	dump("P", p.P())
	qb, pb := 0.0, 0.0
	for _, q := range p.Q() {
		qb += float64(bits.Len64(q))
	}
	for _, q := range p.P() {
		pb += float64(bits.Len64(q))
	}
	t.Logf("SUM: log2(Q)~%.0f  log2(P)~%.0f  log2(QP)~%.0f   UNBOUND=%d", qb, pb, qb+pb, unbound)
}

// TestBootstrapPrecision runs ONE real bootstrap at whatever chain the ambient
// environment selects (the same vm.bootstrapParams() path a benchmark run uses)
// and reports the error on the recovered plaintext. Gated on RUN_BTP_PREC=1.
//
// This is the check that separates "the keys will be expensive" from "the thing
// the keys prove computes nothing": a SNARK proves the circuit it was given, so a
// numerically dead bootstrap still yields verifying proofs.
func TestBootstrapPrecision(t *testing.T) {
	if os.Getenv("RUN_BTP_PREC") != "1" {
		t.Skip("set RUN_BTP_PREC=1")
	}
	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper: %v", err)
	}
	n := vm.slots
	want := make([]float64, n)
	for i := range want {
		want[i] = -1.0 + 2.0*float64(i%1000)/1000.0
	}
	// Encode DIRECTLY at level 0 with the default scale. Do NOT get here by
	// rescaling down from MaxLevel: each rescale divides the scale by a ~2^31
	// chain prime, so three of them land at scale 2^-65 and the bootstrap is
	// handed a ciphertext no real run would produce (measured: rms 1935 either
	// way, which says nothing about the parameters).
	pt := ckks.NewPlaintext(vm.params, 0)
	if err := vm.encoder.Encode(want, pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("pre-bootstrap: level=%d scale=2^%.1f", ct.Level(),
		math.Log2(ct.Scale.Float64()))

	out, err := vm.btpEval.Bootstrap(ct)
	if err != nil {
		t.Fatalf("Bootstrap: %v", err)
	}
	t.Logf("post-bootstrap: level=%d scale=2^%.1f", out.Level(),
		math.Log2(out.Scale.Float64()))

	got := make([]float64, n)
	if err := vm.encoder.Decode(vm.decryptor.DecryptNew(out), got); err != nil {
		t.Fatal(err)
	}
	var se, maxabs float64
	for i := range want {
		d := got[i] - want[i]
		se += d * d
		if math.Abs(d) > maxabs {
			maxabs = math.Abs(d)
		}
	}
	rms := math.Sqrt(se / float64(n))
	t.Logf("RESULT rms=%.6g  max_abs_err=%.6g  (precision ~%.1f bits)",
		rms, maxabs, -math.Log2(rms))
	t.Logf("sample want[0..4]=%.5f %.5f %.5f  got=%.5f %.5f %.5f",
		want[0], want[1], want[2], got[0], got[1], got[2])
}
