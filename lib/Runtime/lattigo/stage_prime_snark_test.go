package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestStagePrimeSNARK checks that a bootstrap STAGE prime (catalog
// Q1_60 = 1152921504577486849, one of the 8 logqi=60 EvalMod stage primes) is
// prover-bound (B60FpParamsBaseS12 / B60CbigS12) and proves through the SAME
// big-int path as q0. Mirrors TestScaleDownSNARKIsolated but on a stage prime
// and slot id, so it exercises the VFHE_BIND big-int dispatch + the
// root-of-unity branch. PMUL (no NTT) so it finishes in minutes. Guarded by
// RUN_STAGE_SNARK=1 (heavy CRS).
func TestStagePrimeSNARK(t *testing.T) {
	if os.Getenv("RUN_STAGE_SNARK") != "1" {
		t.Skip("set RUN_STAGE_SNARK=1 to run the (heavy) big-int 60-bit stage-prime prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	N := catalogActiveN(t)
	q := catalogSlotPrime(t, "Q1_60")
	const ctSize = 2
	bpp := N * 8

	buf := make([]byte, (2*ctSize+1)*bpp)
	put := func(off int, v []uint64) {
		for j := 0; j < N; j++ {
			binary.LittleEndian.PutUint64(buf[off+j*8:], v[j])
		}
	}
	scalar := uint64(123456789012345678) % q
	pt := make([]uint64, N)
	for j := range pt {
		pt[j] = scalar
	}
	for k := 0; k < ctSize; k++ {
		op := make([]uint64, N)
		res := make([]uint64, N)
		for j := 0; j < N; j++ {
			op[j] = (uint64(j)*987654321 + uint64(k)*7 + 1) % q
			res[j] = mulModU(scalar, op[j], q)
		}
		put(k*bpp, op)
		put((ctSize+1+k)*bpp, res)
	}
	put(ctSize*bpp, pt)

	tf := filepath.Join(t.TempDir(), "stage.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), "1", "0", "0", "PMUL_LIMB_0_Q1_60"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
	var out bytes.Buffer
	cmd.Stdout = io.MultiWriter(os.Stderr, &out)
	cmd.Stderr = cmd.Stdout
	err := cmd.Run()
	s := out.String()
	if strings.Contains(s, "not yet bound") || strings.Contains(s, "skipped=1") {
		t.Fatalf("Q1_60 stage prime NOT bound (A3 dispatch failed)")
	}
	if strings.Contains(s, "R1CS not satisfied") {
		t.Fatalf("Q1_60 PMUL: R1CS NOT satisfied (wrong root/field?)")
	}
	if !strings.Contains(s, "proof=OK") {
		t.Fatalf("Q1_60 PMUL: no proof=OK (err=%v)", err)
	}
}
