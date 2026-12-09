package main

// Standalone validation of the Lattigo backend's CKKS execution and add/mul trace
// extraction, without the full Hecate compiler. Run with:
//   HECATE=<repo> go test -run TestSmoke -v ./...

import (
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// catalogActiveN is the PROVER's ring degree: ActiveConfig::kPolyDegree on the C++
// side, `active.N_log2` in tools/prime_catalog.spec.yaml.
//
// The isolated prover tests build a trace buffer by hand and hand it to
// vfhe_prove_tool, which reads it at its COMPILE-TIME degree -- the circuit boards,
// their layout and their CRS are all sized by that constant, because a different
// degree is a different circuit and therefore a different key. A hardcoded N that
// drifts from the catalog therefore produces a buffer read at the wrong offsets,
// and that surfaces as "R1CS not satisfied", not as a size error. Every one of
// these tests hardcoded 1<<15 while the catalog moved to 1<<13; being opt-in, none
// of them noticed. Read the single source of truth instead.
func catalogActiveN(t *testing.T) int {
	t.Helper()
	// loadCatalog resolves prime_catalog.json through $HECATE. The isolated prover
	// tests do not go through newTestVM, so nothing has set it for this process --
	// only for the child they exec.
	t.Setenv("HECATE", repoRoot())
	cat, err := loadCatalog()
	if err != nil {
		t.Fatalf("loadCatalog: %v", err)
	}
	if cat.Active.NLog2 == 0 {
		t.Fatal("prime catalog declares no active N_log2")
	}
	return 1 << cat.Active.NLog2
}

// catalogSlotPrime is the FHE prime a catalog slot id ("Q14_28", "Q0_60", ...)
// names, from the catalog itself.
//
// The isolated prover tests build their data modulo a prime and then name a slot in
// the topology key; the prover picks its FIELD from that slot. Hardcoding the value
// makes the two independent, and they drift: Q14_28 moved to 1107296257 while these
// tests still used 167772161, so the prover initialised one field and the data was
// in another. That surfaces as "R1CS not satisfied" -- the arithmetic is fine, it is
// just being checked in the wrong field.
func catalogSlotPrime(t *testing.T, id string) uint64 {
	t.Helper()
	t.Setenv("HECATE", repoRoot())
	cat, err := loadCatalog()
	if err != nil {
		t.Fatalf("loadCatalog: %v", err)
	}
	for _, s := range cat.Slots {
		if s.ID != id {
			continue
		}
		v, e := strconv.ParseUint(s.Value, 10, 64)
		if e != nil {
			t.Fatalf("catalog slot %s has unparseable value %q", id, s.Value)
		}
		return v
	}
	t.Fatalf("catalog has no slot %s", id)
	return 0
}

func newTestVM(t *testing.T) *VM {
	t.Helper()
	t.Setenv("HECATE", repoRoot())
	dir := t.TempDir()
	if err := createContext(dir); err != nil {
		t.Fatalf("createContext: %v", err)
	}
	vm, err := newVM(dir, "full")
	if err != nil {
		t.Fatalf("newVM: %v", err)
	}
	// Build an evaluator (loadHEVM normally does this once rotations are known).
	evk := rlwe.NewMemEvaluationKeySet(vm.rlk)
	vm.eval = ckks.NewEvaluator(vm.params, evk)
	return vm
}

func repoRoot() string {
	if h := os.Getenv("HECATE"); h != "" {
		return h
	}
	return "../../.." // lib/Runtime/lattigo -> repo root
}

func encParts(t *testing.T, vm *VM, vals []float64, level int, scale uint64) *rlwe.Ciphertext {
	t.Helper()
	pt, err := vm.encode(vals, level, scale)
	if err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	return ct
}

func TestSmokeAdd(t *testing.T) {
	vm := newTestVM(t)
	top := vm.L - 1
	a := []float64{1.0, 2.0, 3.0, 4.0}
	b := []float64{0.5, 1.5, 2.5, 3.5}
	ca := encParts(t, vm, a, top, 25)
	cb := encParts(t, vm, b, top, 25)
	ca.Scale = cb.Scale
	cc, err := vm.eval.AddNew(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, vm.slots)
	pt := vm.decryptor.DecryptNew(cc)
	if err := vm.encoder.Decode(pt, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		want := a[i] + b[i]
		if math.Abs(out[i]-want) > 1e-3 {
			t.Errorf("slot %d: got %v want %v", i, out[i], want)
		}
	}
	t.Logf("add decrypt ok: %v ...", out[:4])

	// Extract the trace and self-check the buffer layout vs the limb primes.
	os.Setenv("HECATE_VFHE_SINK", "selfcheck")
	defer os.Unsetenv("HECATE_VFHE_SINK")
	vm.traceAdd(ca, cb, cc, []traceEntry{{OpKind: "add"}})
	if !vm.lastSelfCheckOK {
		t.Errorf("add trace self-check failed")
	}
}

// TestLargeNCustomPrimes proves the backend scales the way the paper requires
// (§4.1.1): increase the ring degree (LogN=15, N=32768) and the NUMBER of custom
// prover-bound catalog primes, while KEEPING each prime ~28 bits. The 128-bit
// zk-SNARK budget caps B_limb (B_limb + B_proof~60 + log2(n)~12 < 128 ⟹ ≲30b),
// so we never grow prime size — only N and prime count. Validates
// encrypt -> add -> mul -> rescale -> decrypt with a 12-prime 28-bit chain.
func TestLargeNCustomPrimes(t *testing.T) {
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "12") // catalog has 21 28-bit Q slots
	t.Setenv("HECATE_LATTIGO_QBITS", "28")  // SAME prime size, more of them
	t.Setenv("HECATE_LATTIGO_SCALE", "25")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "3") // §4.1.1: more small P for keyswitch noise
	vm := newTestVM(t)
	if got := 1 << vm.logN; got != 32768 {
		t.Fatalf("expected N=32768, got %d", got)
	}
	t.Logf("large-N context: N=%d, %d-prime 28-bit custom chain, MaxLevel=%d", 1<<vm.logN, vm.L, vm.params.MaxLevel())
	top := vm.L - 1
	a := []float64{1.0, 2.0, 3.0, 4.0}
	b := []float64{2.0, 2.0, 2.0, 2.0}
	ca := encParts(t, vm, a, top, 25)
	cb := encParts(t, vm, b, top, 25)
	ca.Scale = cb.Scale
	csum, err := vm.eval.AddNew(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	prod, err := vm.eval.MulRelinNew(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	rescaled := ckks.NewCiphertext(vm.params, prod.Degree(), prod.Level()-1)
	if err := vm.eval.Rescale(prod, rescaled); err != nil {
		t.Fatal(err)
	}
	// Tolerances reflect 28-bit-prime precision (the §4.1.1 tradeoff): the limb
	// size is capped by the 128-bit proof budget, so precision is modest. mul also
	// carries keyswitch noise. Real circuits do better with compiler-chosen scales
	// (ToyMul at N=4096/28-bit gives rms ~0.0016); this fixed-scale synthetic test
	// just confirms the large-N, many-28-bit-prime chain computes correctly.
	for _, tc := range []struct {
		name string
		ct   *rlwe.Ciphertext
		want func(i int) float64
		tol  float64
	}{
		{"add", csum, func(i int) float64 { return a[i] + b[i] }, 1e-2},
		{"mul", rescaled, func(i int) float64 { return a[i] * b[i] }, 5e-2},
	} {
		out := make([]float64, vm.slots)
		if err := vm.encoder.Decode(vm.decryptor.DecryptNew(tc.ct), out); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 4; i++ {
			if math.Abs(out[i]-tc.want(i)) > tc.tol {
				t.Errorf("%s slot %d: got %v want %v (tol %v)", tc.name, i, out[i], tc.want(i), tc.tol)
			}
		}
		t.Logf("%s ok: %v", tc.name, out[:4])
	}
}

// TestRealBootstrap28bitResidual runs a REAL Lattigo CKKS bootstrap on a MIXED
// chain: 28-bit custom prover-bound residual (the proven part) + Lattigo's
// default 60-bit bootstrap stages (unproven). Confirms a low-level ciphertext is
// refreshed back to a high level with its values intact — i.e. "60-bit for
// bootstrap, 28-bit for proofs". Heavy (LogN=15 keygen+eval); skipped under -short.
func TestRealBootstrap28bitResidual(t *testing.T) {
	if testing.Short() {
		t.Skip("real LogN=15 bootstrap is heavy; skipped under -short")
	}
	// DEFAULTS, not overrides. This test is also the capture that
	// bootstrap_verify_gate.sh drives in stages 5 and 6, and the gate's whole
	// premise is that the capture runs in the SAME regime as the setup probe of
	// stage 3 -- otherwise the plan it verifies against describes a different run,
	// and the failure surfaces at the end as missing keys and unpinnable endpoints
	// rather than as a configuration mistake. Pinning these with t.Setenv silently
	// won that argument against the gate's own exports. Setting them only when
	// unset keeps a bare `go test` byte-identical to before.
	setDefault := func(k, v string) {
		if os.Getenv(k) == "" {
			t.Setenv(k, v)
		}
	}
	setDefault("HECATE_LATTIGO_LOGN", "15")
	setDefault("HECATE_LATTIGO_QCOUNT", "4")  // 28-bit computation/proof primes
	setDefault("HECATE_LATTIGO_QBITS", "28")  // proofs: 28-bit
	setDefault("HECATE_LATTIGO_Q0BITS", "60") // bootstrap base q0: 60-bit (unproven)
	setDefault("HECATE_LATTIGO_SCALE", "26")
	setDefault("HECATE_LATTIGO_PCOUNT", "2")
	vm := newTestVM(t)

	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper (28-bit residual + 60-bit stages): %v", err)
	}

	// Encode at the LOWEST level with the params' DEFAULT scale (bootstrap input
	// requires scale == params.DefaultScale()).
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
	beforeLevel := ct.Level() // capture before: Bootstrap mutates ct internally
	t.Logf("before bootstrap: level=%d (residual MaxLevel=%d)", beforeLevel, vm.params.MaxLevel())

	out, err := vm.btpEval.Bootstrap(ct)
	if err != nil {
		t.Fatalf("Bootstrap: %v", err)
	}
	t.Logf("after bootstrap:  level=%d", out.Level())
	if out.Level() <= beforeLevel {
		t.Errorf("bootstrap did not raise the level (%d -> %d)", beforeLevel, out.Level())
	}
	res := make([]float64, vm.slots)
	if err := vm.encoder.Decode(vm.decryptor.DecryptNew(out), res); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		if math.Abs(res[i]-vals[i]) > 0.05 {
			t.Errorf("slot %d: got %v want %v", i, res[i], vals[i])
		}
	}
	t.Logf("bootstrap refresh ok: %v (want %v)", res[:4], vals)
}

func TestSmokeMul(t *testing.T) {
	vm := newTestVM(t)
	top := vm.L - 1
	a := []float64{1.0, 2.0, 3.0, 4.0}
	b := []float64{2.0, 2.0, 2.0, 2.0}
	ca := encParts(t, vm, a, top, 25)
	cb := encParts(t, vm, b, top, 25)
	prod, err := vm.eval.MulNew(ca, cb) // size-3, pre-relin
	if err != nil {
		t.Fatal(err)
	}
	if prod.Degree() != 2 {
		t.Fatalf("expected degree-2 product, got %d", prod.Degree())
	}

	os.Setenv("HECATE_VFHE_SINK", "selfcheck")
	defer os.Unsetenv("HECATE_VFHE_SINK")
	vm.traceMul(ca, cb, prod, []traceEntry{{OpKind: "mul"}})
	if !vm.lastSelfCheckOK {
		t.Errorf("mul trace self-check failed")
	}

	relin, err := vm.eval.RelinearizeNew(prod)
	if err != nil {
		t.Fatal(err)
	}
	rescaled := ckks.NewCiphertext(vm.params, relin.Degree(), relin.Level()-1)
	if err := vm.eval.Rescale(relin, rescaled); err != nil {
		t.Fatal(err)
	}
	out := make([]float64, vm.slots)
	pt := vm.decryptor.DecryptNew(rescaled)
	if err := vm.encoder.Decode(pt, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		want := a[i] * b[i]
		if math.Abs(out[i]-want) > 1e-2 {
			t.Errorf("slot %d: got %v want %v", i, out[i], want)
		}
	}
	t.Logf("mul decrypt ok: %v ...", out[:4])
}
