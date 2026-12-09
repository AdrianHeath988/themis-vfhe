package main

// Validates the Lattigo relin (key-switch) trace: a real mul→relin, then check
// that the captured combined [mul|relin] buffer's relin region re-derives
// Lattigo's relinearized output from c2 + the (de-Montgomerised) relin key,
// through the canonical MAC + mod-down — confirming evk extraction, the mod-up
// MAC, and the divide-by-P all match Lattigo.

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestRelinTraceSelfcheck(t *testing.T) {
	vm := newTestVM(t)
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.4 + float64(i%9)*0.013
		b[i] = -0.25 + float64(i%6)*0.017
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)

	prod, err := vm.eval.MulNew(ctA, ctB) // size-3, pre-relin
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	_, buf, modCount, pPrime, ok := vm.captureRelinTrace(prod)
	if !ok {
		t.Fatalf("captureRelinTrace ok=false")
	}
	t.Logf("relin trace: %d bytes, L=%d, P=%d", len(buf), modCount, pPrime)
	vm.selfCheckRelin(buf, int(modCount))
	if !vm.lastSelfCheckOK {
		t.Fatalf("relin selfcheck FAILED")
	}
}

// TestKeySwitchInstrumentedResultMatches is the faithfulness gate for the
// key-switch ops: the instrumented evaluator (RelinearizeTraced via
// captureRelinTrace; AutomorphismTraced via captureRotateTrace) must produce the
// SAME ciphertext as the untouched production RelinearizeNew / RotateNew. Together
// with the self-checks (which validate the captured internals are consistent),
// this confirms the instrumentation is a faithful, replay-free capture.
func TestKeySwitchInstrumentedResultMatches(t *testing.T) {
	// --- relin ---
	vm := newTestVM(t)
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	b := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.4 + float64(i%9)*0.013
		b[i] = -0.25 + float64(i%6)*0.017
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	prod, err := vm.eval.MulNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	want, err := vm.eval.RelinearizeNew(prod) // untouched production path
	if err != nil {
		t.Fatalf("relin: %v", err)
	}
	got, _, _, _, ok := vm.captureRelinTrace(prod) // instrumented path
	if !ok {
		t.Fatalf("captureRelinTrace ok=false")
	}
	for p := range want.Value {
		for l := range want.Value[p].Coeffs {
			for k := range want.Value[p].Coeffs[l] {
				if want.Value[p].Coeffs[l][k] != got.Value[p].Coeffs[l][k] {
					t.Fatalf("relin poly[%d] limb[%d] coeff[%d]: production=%d instrumented=%d",
						p, l, k, want.Value[p].Coeffs[l][k], got.Value[p].Coeffs[l][k])
				}
			}
		}
	}
	t.Logf("relin instrumented result == production")

	// --- rotate ---
	step := 1
	rvm, _ := rotVM(t, step)
	rscale := uint64(rvm.params.LogDefaultScale())
	r := make([]float64, rvm.slots)
	for i := range r {
		r[i] = 0.3 + float64(i%11)*0.01
	}
	ctR := encParts(t, rvm, r, rvm.params.MaxLevel(), rscale)
	wantR, err := rvm.eval.RotateNew(ctR, step) // untouched production path
	if err != nil {
		t.Fatalf("rotate: %v", err)
	}
	gotR, _, _, _, ok := rvm.captureRotateTrace(ctR, int16(step)) // instrumented path
	if !ok {
		t.Fatalf("captureRotateTrace ok=false")
	}
	for p := range wantR.Value {
		for l := range wantR.Value[p].Coeffs {
			for k := range wantR.Value[p].Coeffs[l] {
				if wantR.Value[p].Coeffs[l][k] != gotR.Value[p].Coeffs[l][k] {
					t.Fatalf("rotate poly[%d] limb[%d] coeff[%d]: production=%d instrumented=%d",
						p, l, k, wantR.Value[p].Coeffs[l][k], gotR.Value[p].Coeffs[l][k])
				}
			}
		}
	}
	t.Logf("rotate instrumented result == production")
}

// TestDumpRelinTrace writes a real relin trace to RELIN_TRACE_OUT for shell-driven
// proving. Guarded by that env var.
func TestDumpRelinTrace(t *testing.T) {
	outPath := os.Getenv("RELIN_TRACE_OUT")
	if outPath == "" {
		t.Skip("set RELIN_TRACE_OUT=<file> to dump a relin trace")
	}
	vm := newTestVM(t)
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.4 + float64(i%9)*0.013
		b[i] = -0.25 + float64(i%6)*0.017
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	prod, err := vm.eval.MulNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	_, buf, modCount, pPrime, ok := vm.captureRelinTrace(prod)
	if !ok {
		t.Fatalf("captureRelinTrace ok=false")
	}
	if err := os.WriteFile(outPath, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// Emit the exact tool args for a base-limb factor and the P factor.
	Q := vm.params.Q()
	t.Logf("DUMP bytes=%d L=%d P=%d limb0Prime=%d", len(buf), modCount, pPrime, Q[0])
}

// TestProveRelinBlueprintLowLevel validates the §3.2 BLUEPRINT: a LOW-level relin
// (level 1 → 2 decomposition digits) must satisfy the MAX-level (6-digit) key-switch
// R1CS after the prover zero-pads digits [2..6). is_satisfied is the soundness gate
// (a wrong zero-fill fails it); a valid CRS then makes the proof verify, so we stop
// at is_satisfied (HECATE_SATISFIED_ONLY) to avoid the ~452s CRS gen. Runs by default.
func TestProveRelinBlueprintLowLevel(t *testing.T) {
	// The CATALOG's active ring degree, not the bootstrap tests' 2^15. This test
	// runs the real prover, and its circuit boards are compiled for
	// ActiveConfig::kPolyDegree -- a different degree is a different circuit and a
	// different key, so only the bootstrap families read N from the trace. At 2^15
	// the prover read this trace at the wrong offsets and reported it as a psi
	// "convention error", which is the 2N-th root disagreeing about N. The blueprint
	// property under test (zero-padding digits [Lq..Lq_bp)) does not depend on N; the
	// Q count, which sets Lq_bp, does.
	t.Setenv("HECATE_LATTIGO_LOGN", "13")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "6") // MaxLevel=5 ⇒ blueprint Lq_bp=6
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "1")
	t.Setenv("HECATE_LATTIGO_SCALE", "25")
	os.Unsetenv("HECATE_LATTIGO_Q0BITS")
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	vm := newTestVM(t)
	const lvl = 1 // LOW level (2 limbs) — forces the blueprint to zero-pad 4 digits
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.4 + float64(i%9)*0.013
		b[i] = -0.25 + float64(i%6)*0.017
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, lvl, scale)
	ctB := encParts(t, vm, b, lvl, scale)
	prod, err := vm.eval.MulNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	_, buf, modCount, pPrime, ok := vm.captureRelinTrace(prod)
	if !ok {
		t.Fatalf("captureRelinTrace ok=false")
	}
	if modCount != uint32(lvl+1) {
		t.Fatalf("expected modCount=%d (low level), got %d", lvl+1, modCount)
	}
	t.Logf("low-level relin captured: L=%d (blueprint pads circuit to 6 digits), P=%d", modCount, pPrime)
	tf := filepath.Join(t.TempDir(), "relin_lo.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// base factor (limb 0 → Q14_28) + P factor (limb modCount → P0_28), both proved
	// by the shared prove_relin, which builds the max-level board and zero-pads.
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), strconv.Itoa(int(modCount)),
		strconv.FormatUint(pPrime, 10),
		"0", "RELIN_LIMB_0_Q14_28",
		"0", "RELIN_LIMB_" + strconv.Itoa(int(modCount)) + "_P0_28"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_SATISFIED_ONLY=1")
	out, err := cmd.CombinedOutput()
	t.Logf("prover output:\n%s", string(out))
	if strings.Contains(string(out), "R1CS not satisfied") {
		t.Fatalf("BLUEPRINT FAIL: low-level relin R1CS NOT satisfied by the max-level circuit (zero-pad bug)")
	}
	// Expect is_satisfied=1 for BOTH the base and P factors.
	if n := strings.Count(string(out), "is_satisfied=1"); n < 2 {
		t.Fatalf("expected is_satisfied=1 for base+P (2), got %d", n)
	}
	if err != nil {
		t.Fatalf("prover exited non-zero: %v", err)
	}
}

// TestProveRelinE2E drives vfhe_prove_tool on a captured relin trace. Heavy
// (key-switch CRS at N=32768); guarded by RUN_PROVE=1.
func TestProveRelinE2E(t *testing.T) {
	if os.Getenv("RUN_PROVE") != "1" {
		t.Skip("set RUN_PROVE=1 to run the heavy out-of-process SNARK prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	vm := newTestVM(t)
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.4 + float64(i%9)*0.013
		b[i] = -0.25 + float64(i%6)*0.017
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	prod, err := vm.eval.MulNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	_, buf, modCount, pPrime, ok := vm.captureRelinTrace(prod)
	if !ok {
		t.Fatalf("captureRelinTrace ok=false")
	}
	tf := filepath.Join(t.TempDir(), "relin.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// One base-limb factor (limb 0 → Q14_28) + the P factor (limb_index 0, P0_28).
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), strconv.Itoa(int(modCount)),
		strconv.FormatUint(pPrime, 10),
		"0", "RELIN_LIMB_0_Q14_28",
		"0", "RELIN_LIMB_" + strconv.Itoa(int(modCount)) + "_P0_28"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot())
	outBytes, err := cmd.CombinedOutput()
	t.Logf("prover output:\n%s", string(outBytes))
	if strings.Contains(string(outBytes), "R1CS not satisfied") {
		t.Fatalf("relin R1CS NOT satisfied by Lattigo trace")
	}
	if err != nil {
		t.Fatalf("prover exited non-zero: %v", err)
	}
}
