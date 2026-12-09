package main

// Validates that the canonical-residue forward/inverse NTT (ntt_trace.go)
// reproduces Lattigo's own NTT/INTT exactly — i.e. our re-derived schedule and
// de-Montgomerised roots match the library, so the dumped stages are a faithful
// (canonical) trace of what Lattigo computes.

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

func TestCanonicalNTTMatchesLattigo(t *testing.T) {
	vm := newTestVM(t)
	ringQ := vm.params.RingQ().AtLevel(0)
	sc := newSubringConst(ringQ.SubRings[0])
	n := sc.n
	q := sc.q

	// A deterministic, non-trivial coefficient vector.
	coeff := make([]uint64, n)
	for k := 0; k < n; k++ {
		coeff[k] = (uint64(k)*1234567 + 89) % q
	}

	// Lattigo forward NTT (standard residues).
	p1 := ringQ.NewPoly()
	p2 := ringQ.NewPoly()
	copy(p1.Coeffs[0], coeff)
	ringQ.NTT(p1, p2)

	stages := forwardNTTStages(coeff, sc)
	got := stages[len(stages)-1]
	for k := 0; k < n; k++ {
		if got[k] != p2.Coeffs[0][k] {
			t.Fatalf("forward NTT mismatch at %d: got %d want %d", k, got[k], p2.Coeffs[0][k])
		}
	}

	// Lattigo inverse NTT round-trips back to the coefficients.
	_, out := inverseNTTStages(p2.Coeffs[0], sc)
	for k := 0; k < n; k++ {
		if out[k] != coeff[k]%q {
			t.Fatalf("inverse NTT mismatch at %d: got %d want %d", k, out[k], coeff[k]%q)
		}
	}

	// And our own forward∘inverse is the identity.
	stages2 := forwardNTTStages(out, sc)
	rt := stages2[len(stages2)-1]
	for k := 0; k < n; k++ {
		if rt[k] != p2.Coeffs[0][k] {
			t.Fatalf("forward(inverse(x)) mismatch at %d", k)
		}
	}
}

// TestRescaleTraceSelfcheck runs a real mul -> rescale and validates that the
// captured RescaleTraceLayout buffer satisfies the rescale relations (and thus
// the byte layout the C++ prover reads).
func TestRescaleTraceSelfcheck(t *testing.T) {
	vm := newTestVM(t)
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.5 + float64(i%7)*0.01
		b[i] = -0.3 + float64(i%5)*0.02
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)

	prod, err := vm.eval.MulRelinNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	in := prod
	out := ckks.NewCiphertext(vm.params, in.Degree(), in.Level()-1)
	buf, modCount, qLast, ok := vm.captureRescale(in, out)
	if !ok {
		t.Fatalf("captureRescale returned ok=false")
	}
	if qLast == 0 {
		t.Fatalf("qLast == 0")
	}
	t.Logf("rescale trace: %d bytes, %d surviving limbs, qLast=%d", len(buf), modCount, qLast)
	vm.selfCheckRescale(buf, in.Level()+1)
	if !vm.lastSelfCheckOK {
		t.Fatalf("rescale selfcheck FAILED")
	}
}

// TestDumpRescaleTrace writes a real Lattigo rescale trace to RESCALE_TRACE_OUT
// (fast; no SNARK) so vfhe_prove_tool can be driven from the shell with
// live-streamed output. Guarded by that env var.
func TestDumpRescaleTrace(t *testing.T) {
	outPath := os.Getenv("RESCALE_TRACE_OUT")
	if outPath == "" {
		t.Skip("set RESCALE_TRACE_OUT=<file> to dump a rescale trace")
	}
	vm := newTestVM(t)
	slots := vm.slots
	a := make([]float64, slots)
	b := make([]float64, slots)
	for i := range a {
		a[i] = 0.5 + float64(i%7)*0.01
		b[i] = -0.3 + float64(i%5)*0.02
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	prod, err := vm.eval.MulRelinNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	in := prod
	out := ckks.NewCiphertext(vm.params, in.Degree(), in.Level()-1)
	buf, modCount, qLast, ok := vm.captureRescale(in, out)
	if !ok {
		t.Fatalf("captureRescale ok=false")
	}
	if err := os.WriteFile(outPath, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	Q := vm.params.Q()
	t.Logf("DUMP bytes=%d modCount=%d qLast=%d limb0Prime=%d", len(buf), modCount, qLast, Q[0])
}

// TestDumpAddTrace writes a minimal add trace (smallest circuit) to ADD_TRACE_OUT,
// for fast GPU-vs-CPU keygen validation via vfhe_prove_tool.
func TestDumpAddTrace(t *testing.T) {
	out := os.Getenv("ADD_TRACE_OUT")
	if out == "" {
		t.Skip("set ADD_TRACE_OUT=<file> to dump an add trace")
	}
	vm := newTestVM(t)
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	b := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.5 + float64(i%3)*0.1
		b[i] = -0.2 + float64(i%4)*0.05
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	ctA.Scale = ctB.Scale
	c, err := vm.eval.AddNew(ctA, ctB)
	if err != nil {
		t.Fatalf("add: %v", err)
	}
	N := 1 << vm.logN
	modCount := ctA.Level() + 1
	per := 2 * bytesPerPoly(N, modCount)
	total := 3 * per
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, ctA)
	vm.dumpCT(per, modCount, ctB)
	vm.dumpCT(2*per, modCount, c)
	if err := os.WriteFile(out, vm.traceBuf[:total], 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("ADD bytes=%d modCount=%d", total, modCount)
}

// TestProveRescaleE2E drives the real out-of-process prover (vfhe_prove_tool) on
// a captured Lattigo rescale trace. Guarded by RUN_PROVE=1 because it generates
// lattice-SNARK CRS at N=32768 (heavy). The key correctness gate is that the
// canonical Lattigo trace SATISFIES the shared rescale R1CS (printed before the
// expensive CRS step); a full pass additionally prints "proof=OK".
func TestProveRescaleE2E(t *testing.T) {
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
		a[i] = 0.5 + float64(i%7)*0.01
		b[i] = -0.3 + float64(i%5)*0.02
	}
	scale := uint64(vm.params.LogDefaultScale())
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	ctB := encParts(t, vm, b, vm.params.MaxLevel(), scale)
	prod, err := vm.eval.MulRelinNew(ctA, ctB)
	if err != nil {
		t.Fatalf("mul: %v", err)
	}
	in := prod
	out := ckks.NewCiphertext(vm.params, in.Degree(), in.Level()-1)
	buf, modCount, qLast, ok := vm.captureRescale(in, out)
	if !ok {
		t.Fatalf("captureRescale ok=false")
	}

	tf := filepath.Join(t.TempDir(), "rescale.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// Rescale topology key the C++ sink parses: RESCALE_LIMB_<n>_<slot>. The slot
	// id is the prover-bound surviving prime at limb 0 (Q14_28); the dropped
	// prime q_last (Q19_28) is passed as aux_prime.
	Q := vm.params.Q()
	t.Logf("limb0 prime=%d qLast=%d modCount=%d bytes=%d", Q[0], qLast, modCount, len(buf))
	key := "RESCALE_LIMB_0_Q14_28"
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), strconv.Itoa(int(modCount)),
		strconv.FormatUint(qLast, 10), "0", key}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot())
	outBytes, err := cmd.CombinedOutput()
	t.Logf("prover output:\n%s", string(outBytes))
	if strings.Contains(string(outBytes), "R1CS not satisfied") {
		t.Fatalf("rescale R1CS NOT satisfied by Lattigo trace")
	}
	if err != nil {
		t.Fatalf("prover exited non-zero: %v", err)
	}
}
