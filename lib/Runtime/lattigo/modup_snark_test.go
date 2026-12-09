package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestModUpSNARK is a fast smoke test of the ModUp PRODUCING proof (prove_modup
// in F_q0, binding the q0 coeff a to its bit-decomposition; no NTT). The
// CONSUMING side now also binds eval_i = NTT(lift_i) via CT_NTT, which needs the
// real per-stage forward-NTT trace (psi-convention specific) — that full path is
// validated end-to-end on a real bootstrap (`hc-test ToyMul LATTIGO CPU lattice`,
// HECATE_VFHE_BOOTSTRAP_ONLY=1 → "modup SNARK: N/N proofs verify=PASS"). Guarded
// by RUN_MODUP_SNARK=1 (heavy CRS).
func TestModUpSNARK(t *testing.T) {
	if os.Getenv("RUN_MODUP_SNARK") != "1" {
		t.Skip("set RUN_MODUP_SNARK=1 to run the (heavy) big-int modup producing prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	N := catalogActiveN(t)
	q0 := catalogSlotPrime(t, "Q0_60")
	stages := bits.TrailingZeros(uint(N))
	bpp := N * 8

	// layout_modup buffer {operand, lift, sign, ntt[stages]}; producing uses only
	// operand, so the rest stay zero.
	buf := make([]byte, (3+stages)*bpp)
	for j := 0; j < N; j++ {
		a := (uint64(j)*1000000007 + 12345) % q0
		binary.LittleEndian.PutUint64(buf[j*8:], a)
	}
	tf := filepath.Join(t.TempDir(), "modup.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), "1", "0", "0", "MODUP_LIMB_0_Q0_60"}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
	var out bytes.Buffer
	cmd.Stdout = io.MultiWriter(os.Stderr, &out)
	cmd.Stderr = cmd.Stdout
	_ = cmd.Run()
	if !strings.Contains(out.String(), "proof=OK") {
		t.Fatalf("modup producing(q0): no proof=OK")
	}
}
