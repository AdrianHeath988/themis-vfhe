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

// TestLinTransSNARK validates the LinearTransform_gadget / prove_lineartransform:
// the plaintext-weighted accumulate out_c[m] = Σ_k in_k_c[m]·w_k[m] (the inner
// arithmetic of a CoeffsToSlots / SlotsToCoeffs DFT matrix). Synthetic data on a
// 28-bit prover-bound field (Q14_28, native path) — only ct_size·N linear
// constraints (~2^16 domain), so it finishes fast. A negtest corrupts the result.
// Guarded by RUN_LINTRANS_SNARK=1.
func TestLinTransSNARK(t *testing.T) {
	if os.Getenv("RUN_LINTRANS_SNARK") != "1" {
		t.Skip("set RUN_LINTRANS_SNARK=1 to run the lineartransform prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	N := catalogActiveN(t)
	q := catalogSlotPrime(t, "Q14_28")
	const K = 4 // diagonals
	const ctSize = 2
	bpp := N * 8

	// layout_lineartransform: in[K*ctSize] | w[K] | out[ctSize]
	inOff := 0
	wOff := K * ctSize * bpp
	outOff := (K*ctSize + K) * bpp
	total := (K*ctSize + K + ctSize) * bpp

	in := make([][]uint64, K*ctSize) // [k*ctSize+c]
	w := make([][]uint64, K)
	for k := 0; k < K; k++ {
		w[k] = make([]uint64, N)
		for m := 0; m < N; m++ {
			w[k][m] = (uint64(k)*7919 + uint64(m)*104729 + 3) % q
		}
		for c := 0; c < ctSize; c++ {
			v := make([]uint64, N)
			for m := 0; m < N; m++ {
				v[m] = (uint64(k)*2654435761 + uint64(c)*40503 + uint64(m)*99991 + 1) % q
			}
			in[k*ctSize+c] = v
		}
	}
	// out_c[m] = Σ_k in_k_c[m]·w_k[m] mod q
	out := make([][]uint64, ctSize)
	for c := 0; c < ctSize; c++ {
		out[c] = make([]uint64, N)
		for m := 0; m < N; m++ {
			var acc uint64
			for k := 0; k < K; k++ {
				acc = (acc + mulModU(in[k*ctSize+c][m], w[k][m], q)) % q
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
		for k := 0; k < K; k++ {
			for c := 0; c < ctSize; c++ {
				put(inOff+(k*ctSize+c)*bpp, in[k*ctSize+c])
			}
			put(wOff+k*bpp, w[k])
		}
		for c := 0; c < ctSize; c++ {
			o := append([]uint64{}, out[c]...)
			if bad && c == 0 {
				o[7] = (o[7] + 1) % q // corrupt one result coeff
			}
			put(outOff+c*bpp, o)
		}
		tf := filepath.Join(t.TempDir(), "lintrans.bin")
		if err := os.WriteFile(tf, buf, 0o644); err != nil {
			t.Fatal(err)
		}
		return tf
	}

	run := func(tf string) string {
		// aux_prime packs (step_key<<16 | K); step 0.
		aux := strconv.Itoa(K)
		args := []string{"lattigo", tf, strconv.Itoa(total), "1", aux, "0", "LINTRANS_LIMB_0_Q14_28"}
		cmd := exec.Command(tool, args...)
		cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
		var o bytes.Buffer
		cmd.Stdout = io.MultiWriter(os.Stderr, &o)
		cmd.Stderr = cmd.Stdout
		_ = cmd.Run()
		return o.String()
	}

	if s := run(writeBuf(false)); !strings.Contains(s, "proof=OK") {
		t.Fatalf("lineartransform: no proof=OK")
	}
	if s := run(writeBuf(true)); strings.Contains(s, "proof=OK") {
		t.Fatalf("lineartransform negtest: corrupted result still produced a proof (the board does not pin it)")
	}
}
