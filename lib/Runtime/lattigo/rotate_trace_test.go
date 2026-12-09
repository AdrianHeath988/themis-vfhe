package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// rotVM builds a VM whose evaluator has the galois key for `step`, and returns the
// galois element used (for topology-key construction in the e2e test).
func rotVM(t *testing.T, step int) (*VM, uint64) {
	t.Helper()
	vm := newTestVM(t)
	galEl := vm.params.GaloisElementForRotation(step)
	kgen := rlwe.NewKeyGenerator(vm.params)
	gks := kgen.GenGaloisKeysNew([]uint64{galEl}, vm.sk)
	evk := rlwe.NewMemEvaluationKeySet(vm.rlk, gks...)
	vm.eval = ckks.NewEvaluator(vm.params, evk)
	return vm, galEl
}

func TestRotateTraceSelfcheck(t *testing.T) {
	step := 1
	vm, _ := rotVM(t, step)
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	_, modCount, P, buf, ok := vm.captureRotateTrace(ctA, int16(step))
	if !ok {
		t.Fatalf("captureRotateTrace ok=false")
	}
	t.Logf("rotate trace: %d bytes, L=%d, P=%d", len(buf), modCount, P)
	vm.selfCheckRotate(buf, int(modCount))
	if !vm.lastSelfCheckOK {
		t.Fatalf("rotate selfcheck FAILED")
	}
}

// TestDumpRotateTrace writes a rotate trace to ROTATE_TRACE_OUT for shell-driven
// proving. Logs the galois element so the topology key / args can be built.
func TestDumpRotateTrace(t *testing.T) {
	outPath := os.Getenv("ROTATE_TRACE_OUT")
	if outPath == "" {
		t.Skip("set ROTATE_TRACE_OUT=<file> to dump a rotate trace")
	}
	step := 1
	vm, galEl := rotVM(t, step)
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	_, modCount, P, buf, ok := vm.captureRotateTrace(ctA, int16(step))
	if !ok {
		t.Fatalf("captureRotateTrace ok=false")
	}
	if err := os.WriteFile(outPath, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("DUMP bytes=%d L=%d P=%d galEl=%d limb0Prime=%d", len(buf), modCount, P, galEl, vm.params.Q()[0])
}

// TestProveRotateE2E drives vfhe_prove_tool on a rotate trace (heavy CRS; RUN_PROVE=1).
func TestProveRotateE2E(t *testing.T) {
	if os.Getenv("RUN_PROVE") != "1" {
		t.Skip("set RUN_PROVE=1 to run the heavy out-of-process SNARK prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	step := 1
	vm, _ := rotVM(t, step)
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
	}
	ctA := encParts(t, vm, a, vm.params.MaxLevel(), scale)
	_, modCount, P, buf, ok := vm.captureRotateTrace(ctA, int16(step))
	if !ok {
		t.Fatalf("captureRotateTrace ok=false")
	}
	tf := filepath.Join(t.TempDir(), "rotate.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// One base-limb factor (limb 0 -> Q14_28) + the P factor.
	//
	// The key MUST carry the rotation OFFSET. A rotate's board bakes its output
	// automorphism, so the offset is a shape determinant: the prover rebuilds the
	// permutation from this token (vfhe::rotate_offset_from_topology_key) and folds
	// it into the crs_id. Emitting the bare "ROTATE_LIMB_..." form leaves the offset
	// at 0, so the prover builds the IDENTITY and rejects the trace with an
	// "automorphism index mismatch" -- which is the board disagreeing with the
	// capture about which rotation this is, exactly as intended.
	// vfhe::make_rotate_offset_token: a negative offset is spelled with a leading
	// 'm', since the token doubles as a filename stem.
	off := strconv.Itoa(step)
	if step < 0 {
		off = "m" + strconv.Itoa(-step)
	}
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), strconv.Itoa(int(modCount)),
		strconv.FormatUint(P, 10),
		"0", "ROTATE_OFF" + off + "_LIMB_0_Q14_28",
		"0", "ROTATE_OFF" + off + "_LIMB_" + strconv.Itoa(int(modCount)) + "_P0_28"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_CRS_GPU=1")
	outBytes, err := cmd.CombinedOutput()
	t.Logf("prover output:\n%s", string(outBytes))
	if strings.Contains(string(outBytes), "R1CS not satisfied") {
		t.Fatalf("rotate R1CS NOT satisfied")
	}
	if err != nil {
		t.Fatalf("prover exited non-zero: %v", err)
	}
}
