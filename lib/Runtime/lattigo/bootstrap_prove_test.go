package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// TestScaleDownSNARKIsolated validates the ScaleDown q0 SNARK path in isolation:
// it builds the exact layout_plainop buffer proveScaleDownSNARK produces (a q0
// public-scalar multiply expressed as PMUL with the scalar broadcast), and runs
// vfhe_prove_tool's prove_plainop on the big-int q0 field. This exercises the
// same prover path as a real captured ScaleDown trace, but as a small PMUL R1CS
// (no NTT stages) so it finishes in minutes rather than the hours a full-circuit
// big-int-q0 run costs. Guarded by RUN_SCALEDOWN_SNARK=1 (still heavy CRS).
func TestScaleDownSNARKIsolated(t *testing.T) {
	if os.Getenv("RUN_SCALEDOWN_SNARK") != "1" {
		t.Skip("set RUN_SCALEDOWN_SNARK=1 to run the (heavy) big-int q0 PMUL prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	N := catalogActiveN(t)
	q0 := catalogSlotPrime(t, "Q0_60")
	const ctSize = 2
	bpp := N * 8

	buf := make([]byte, (2*ctSize+1)*bpp)
	put := func(off int, v []uint64) {
		for j := 0; j < N; j++ {
			binary.LittleEndian.PutUint64(buf[off+j*8:], v[j])
		}
	}
	scalar := uint64(123456789012345678) % q0
	pt := make([]uint64, N)
	for j := range pt {
		pt[j] = scalar
	}
	for k := 0; k < ctSize; k++ {
		op := make([]uint64, N)
		res := make([]uint64, N)
		for j := 0; j < N; j++ {
			op[j] = (uint64(j)*987654321 + uint64(k)*7 + 1) % q0
			res[j] = mulModU(scalar, op[j], q0) // result = scalar * operand mod q0
		}
		put(k*bpp, op)             // operand region
		put((ctSize+1+k)*bpp, res) // result region
	}
	put(ctSize*bpp, pt) // plaintext = scalar broadcast

	tf := filepath.Join(t.TempDir(), "scaledown.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), "1", "0", "0", "PMUL_LIMB_0_Q0_60"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
	// Capture AND stream live (so phases are visible during a long CRS run).
	var buf2 bytes.Buffer
	cmd.Stdout = io.MultiWriter(os.Stderr, &buf2)
	cmd.Stderr = cmd.Stdout
	err := cmd.Run()
	out := buf2.String()
	if strings.Contains(out, "R1CS not satisfied") {
		t.Fatalf("ScaleDown q0 PMUL: R1CS NOT satisfied")
	}
	if !strings.Contains(out, "proof=OK") {
		t.Fatalf("ScaleDown q0 PMUL: no proof=OK (err=%v)", err)
	}
}

// TestSparseBootstrapExercisesDormantCaptures runs a SPARSELY packed bootstrap.
//
// The densely packed configuration every other test uses leaves several captured
// operations unexecuted, so they were wired and verified only by reading:
//
//   - Trace/SubSum      gap == 1 under dense packing, so the ladder is the identity
//   - repack Rotate     CoeffsToSlots repacks only when LogSlots < LogMaxSlots
//   - S2C recombination consumes ctReal directly when ctImag is nil
//
// Capture code fails in ways that reading does not catch -- a limb offset, a
// component count, a level taken from the wrong side of an in-place operation --
// so a path that has never run against real data is not a path that works. This
// asserts the ops actually execute AND that every self-check over them passes;
// the self-checks are what would catch such a mistake.
func TestSparseBootstrapExercisesDormantCaptures(t *testing.T) {
	if testing.Short() {
		t.Skip("real LogN=15 bootstrap is heavy; skipped under -short")
	}
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_Q0BITS", "60")
	t.Setenv("HECATE_LATTIGO_SCALE", "26")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	// LogMaxSlots is LogN-1 == 14; anything below it is sparse.
	t.Setenv("HECATE_LATTIGO_BTP_LOGSLOTS", "12")
	t.Setenv("HECATE_VFHE_SINK", "selfcheck")

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper (sparse packing): %v", err)
	}
	bp := vm.btpEval.BootstrappingParameters
	if got, max := vm.btpEval.C2SDFTMatrix.LogSlots, bp.LogMaxSlots(); got >= max {
		t.Fatalf("packing is not sparse: LogSlots=%d LogMaxSlots=%d", got, max)
	}
	t.Logf("sparse packing: LogSlots=%d LogMaxSlots=%d, dense->sparse evk=%v",
		vm.btpEval.C2SDFTMatrix.LogSlots, bp.LogMaxSlots(),
		vm.btpEval.EvkDenseToSparse != nil)

	// The ciphertext must be packed at the BOOTSTRAP's slot count, not the residual
	// params' maximum: a sparse bootstrap refuses an input with more slots than it
	// is configured for.
	logSlots := vm.btpEval.C2SDFTMatrix.LogSlots
	data := make([]float64, 1<<logSlots)
	for i := range data {
		data[i] = float64(i%7) * 0.1
	}
	// Encode ABOVE level 0 so ScaleDown's prime-drop loop has something to drop --
	// at level 0 it exits immediately and that capture never runs.
	pt := ckks.NewPlaintext(vm.params, vm.params.MaxLevel())
	pt.LogDimensions.Cols = logSlots
	if err := vm.encoder.Encode(data, pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}

	// captureModUp bootstraps vm.ciphers[src]; nothing loaded a program here, so
	// the register file has to be staged by hand.
	vm.ciphers = []*rlwe.Ciphertext{ct}
	beforeLevel := ct.Level() // Bootstrap mutates ct in place
	out, sink, _, _, ok := vm.captureModUp(0)
	if !ok {
		t.Fatal("captureModUp failed")
	}
	t.Logf("levels: %d -> %d", beforeLevel, out.Level())

	// Every self-check that ran must have passed. A count of zero means the path
	// still did not execute, which is a failure of this test's premise -- report it
	// as such rather than passing vacuously.
	type probe struct {
		name       string
		count      int
		pass, fail int
	}
	for _, p := range []probe{
		{"key-switch rotations", sink.ksCount, sink.ksPass, sink.ksFail},
		{"div-P mod-downs", sink.mdCount, sink.mdPass, sink.mdFail},
		{"EvalMod linear ops", sink.loCount, sink.loPass, sink.loFail},
		{"ModUp eval->coeff", sink.inttCount, sink.inttPass, sink.inttFail},
	} {
		if p.count == 0 {
			t.Errorf("%s: nothing captured", p.name)
			continue
		}
		if p.fail != 0 {
			t.Errorf("%s: %d/%d self-checks FAILED", p.name, p.fail, p.count)
		}
		t.Logf("%-22s %d captured, %d pass, %d fail", p.name, p.count, p.pass, p.fail)
	}
	t.Logf("%-22s %d captured, %d pass, %d fail", "ScaleDown prime drops",
		sink.msCount, sink.msPass, sink.msFail)
	if sink.msFail != 0 {
		t.Errorf("ScaleDown prime drops: %d self-checks FAILED", sink.msFail)
	}
	if sink.emEdgeBad != 0 || sink.emCoeffBad != 0 {
		t.Errorf("op-to-op binding broken: %d edges, %d coefficients",
			sink.emEdgeBad, sink.emCoeffBad)
	}
}

// TestPlanOnlyProbeYieldsExactPlan runs a bootstrap in PLAN-ONLY dump mode and
// reports the proof set it declares.
//
// This is where the CRS plan and the sidecar should come from. Enumerating the
// set analytically -- walking the parameters and writing down what ought to be
// proved -- risks being wrong in both directions, and the verifier rejects on
// either: a key planned but never proved is `missing`, one proved but never
// planned is `undeclared`. A probe run cannot drift from reality because it IS
// reality; plan-only mode just skips the buffers, which are the only expensive
// part.
func TestPlanOnlyProbeYieldsExactPlan(t *testing.T) {
	if testing.Short() {
		t.Skip("real LogN=15 bootstrap is heavy; skipped under -short")
	}
	dir := t.TempDir()
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_Q0BITS", "60")
	t.Setenv("HECATE_LATTIGO_SCALE", "26")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	t.Setenv("HECATE_VFHE_SINK", "selfcheck")
	t.Setenv("HECATE_CTOS_DUMP", dir)
	t.Setenv("HECATE_PLAN_ONLY", "1")

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper: %v", err)
	}
	pt := ckks.NewPlaintext(vm.params, 0)
	data := make([]float64, vm.slots)
	if err := vm.encoder.Encode(data, pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	vm.ciphers = []*rlwe.Ciphertext{ct}
	_, sink, levelQ, levelP, ok := vm.captureModUp(0)
	if !ok {
		t.Fatal("captureModUp failed")
	}
	// proveBootstrap is what dispatches the ModUp / lintrans / permaccum families;
	// captureModUp alone only drains the streamed ones. realBootstrap calls both,
	// so a probe that skips it under-declares the plan.
	vm.proveBootstrap(sink, levelQ, levelP)

	raw, err := os.ReadFile(filepath.Join(dir, "ctos_proofs.manifest"))
	if err != nil {
		t.Fatalf("no manifest: %v", err)
	}
	// Each line: <name> <bytes> <mod_count> <aux> [<limb> <topo>]...
	perFamily := map[string]int{}
	total := 0
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		for i := 4; i+1 < len(f); i += 2 {
			topo := f[i+1]
			fam := topo
			if j := strings.Index(fam, "_"); j > 0 {
				fam = fam[:j]
			}
			perFamily[fam]++
			total++
		}
	}
	if total == 0 {
		t.Fatal("plan-only probe produced no manifest entries")
	}
	// ScaleDown (PMUL over q0) and ModUp (PROD/CONS) must be IN the plan.
	//
	// Both were reachable only inline: proveScaleDownSNARK / proveModUpSNARK sat
	// behind `s.ksDir == ""`, so under a dump dir the probe walked straight past
	// them. The plan then declared 12 of the 14 families, and the two it omitted
	// were the ones carrying the bootstrap's actual arithmetic -- nothing rejected,
	// because an omission on BOTH sides (no plan entry, no artifact) is invisible to
	// a check that compares the two. Asserting their presence here is the only place
	// that omission shows up.
	for _, fam := range []string{"PMUL", "MODUP"} {
		if perFamily[fam] == 0 {
			t.Errorf("plan declares no %s proofs; families seen: %v", fam, perFamily)
		}
	}
	// The buffers must NOT have been written -- that is the whole point.
	ents, _ := os.ReadDir(dir)
	bufs := 0
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".bin") {
			bufs++
		}
	}
	if bufs != 0 {
		t.Errorf("plan-only wrote %d proof buffers; it should write none", bufs)
	}
	fams := make([]string, 0, len(perFamily))
	for f := range perFamily {
		fams = append(fams, f)
	}
	sort.Strings(fams)
	t.Logf("probe declares %d proofs across %d families (0 buffers written)",
		total, len(fams))
	for _, f := range fams {
		t.Logf("  %-10s %6d", f, perFamily[f])
	}
}
