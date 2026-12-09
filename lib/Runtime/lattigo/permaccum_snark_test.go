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

// TestPermAccumSNARK validates the PermuteAccumulate_gadget / prove_permaccum:
// the BSGS giant-step permuted accumulate out_c[m] = Σ_g in_g_c[idx_g[m]] (the
// outer glue that ties a CoeffsToSlots / SlotsToCoeffs DFT matrix's inner sums
// into its output). Synthetic data on a 28-bit prover-bound field (Q14_28, native
// path) — only ct_size·N linear constraints (~2^16 domain), so it finishes fast.
// A negtest corrupts the result. Guarded by RUN_PERMACCUM_SNARK=1.
func TestPermAccumSNARK(t *testing.T) {
	if os.Getenv("RUN_PERMACCUM_SNARK") != "1" {
		t.Skip("set RUN_PERMACCUM_SNARK=1 to run the permaccum prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	N := catalogActiveN(t)
	q := catalogSlotPrime(t, "Q14_28")
	const G = 4 // giant-steps
	const ctSize = 2
	bpp := N * 8

	// layout_permaccum: in[G*ctSize] | idx[G] | out[ctSize]
	inOff := 0
	idxOff := G * ctSize * bpp
	outOff := (G*ctSize + G) * bpp
	total := (G*ctSize + G + ctSize) * bpp

	// in[g*ctSize+c]; idx[g] = a fixed permutation (rotation by g*step) so each is
	// a genuine coefficient permutation, like an automorphism index map.
	in := make([][]uint64, G*ctSize)
	idx := make([][]uint64, G)
	for g := 0; g < G; g++ {
		idx[g] = make([]uint64, N)
		shift := uint64(g*12345 + 1)
		for m := 0; m < N; m++ {
			idx[g][m] = (uint64(m)*shift + uint64(g)*7) % uint64(N)
		}
		for c := 0; c < ctSize; c++ {
			v := make([]uint64, N)
			for m := 0; m < N; m++ {
				v[m] = (uint64(g)*2654435761 + uint64(c)*40503 + uint64(m)*99991 + 1) % q
			}
			in[g*ctSize+c] = v
		}
	}
	// out_c[m] = Σ_g in_g_c[idx_g[m]] mod q
	out := make([][]uint64, ctSize)
	for c := 0; c < ctSize; c++ {
		out[c] = make([]uint64, N)
		for m := 0; m < N; m++ {
			var acc uint64
			for g := 0; g < G; g++ {
				acc = (acc + in[g*ctSize+c][idx[g][m]]) % q
			}
			out[c][m] = acc
		}
	}

	writeBuf := func(bad bool) string {
		buf := make([]byte, total)
		put := func(off int, v []uint64) {
			for m := 0; m < N; m++ {
				binary.LittleEndian.PutUint64(buf[off+m*8:], v[m])
			}
		}
		for g := 0; g < G; g++ {
			for c := 0; c < ctSize; c++ {
				put(inOff+(g*ctSize+c)*bpp, in[g*ctSize+c])
			}
			put(idxOff+g*bpp, idx[g])
		}
		for c := 0; c < ctSize; c++ {
			o := append([]uint64{}, out[c]...)
			if bad && c == 0 {
				o[7] = (o[7] + 1) % q // corrupt one result coeff
			}
			put(outOff+c*bpp, o)
		}
		tf := filepath.Join(t.TempDir(), "permaccum.bin")
		if err := os.WriteFile(tf, buf, 0o644); err != nil {
			t.Fatal(err)
		}
		return tf
	}

	run := func(tf string) string {
		// aux_prime packs (step_key<<16 | G); step 0.
		aux := strconv.Itoa(G)
		args := []string{"lattigo", tf, strconv.Itoa(total), "1", aux, "0", "PERMACC_LIMB_0_Q14_28"}
		cmd := exec.Command(tool, args...)
		cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
		var o bytes.Buffer
		cmd.Stdout = io.MultiWriter(os.Stderr, &o)
		cmd.Stderr = cmd.Stdout
		_ = cmd.Run()
		return o.String()
	}

	if s := run(writeBuf(false)); !strings.Contains(s, "proof=OK") {
		t.Fatalf("permaccum: no proof=OK")
	}
	if s := run(writeBuf(true)); strings.Contains(s, "proof=OK") {
		t.Fatalf("permaccum negtest: corrupted result still produced a proof (the board does not pin it)")
	}
}
