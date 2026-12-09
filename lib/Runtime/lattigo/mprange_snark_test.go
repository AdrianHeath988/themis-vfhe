package main

// Isolated prover test for the BIG-FIELD RANGE CLOSERS (MPRANGEX / MPRANGED).
//
// These are the boards with no coverage at all: every other bootstrap family has an
// isolated prover test, and the closers had none -- while being the proofs that stop
// every base extension being vacuous. The per-factor proofs bind X mod q_i to a
// shared bit decomposition; only X < P forces those bits to describe ONE integer,
// and no FHE-prime field can range-check a ~nP*61-bit number, which is why these
// boards exist in the big field.
//
// WHAT THIS DOES AND DOES NOT ESTABLISH. It drives the real prover over the real
// dispatch, so it covers the pieces that were entirely unexercised: the MPRANGEX /
// MPRANGED topology-key families, their crs_id derivation (one key per board SHAPE
// -- the X<P closer and each digit differ in width), the board, and prove+verify.
//
// It does NOT cover the TIE, which is where the soundness actually lives: the bits
// must be the same ones the per-factor proofs publish, and that is a composition
// property no single-board test can see (it needs the verifier's Shared nets). Nor
// can it have a negative case: the prover derives X by Garner CRT over the nP P
// residues, which reconstructs into [0, prod P_v) = [0, P) by construction, so
// "X < P" is unfalsifiable from this side. Feeding out-of-range bits requires
// bypassing the reconstruction, which is exactly what the tie exists to prevent.

import (
	"encoding/binary"
	"io"
	"math/big"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// mprangeBuf builds the self-describing multi-P dump a range closer is dispatched
// over: header [N, L, nP, d, Q[L], P[nP]] then the layout_relin_multip buffer.
//
// Only two regions matter to the closers, and each is read by exactly one of them:
// md_advice (the nP P-residues of the mod-down's shared integer X) by MPRANGEX, and
// modup_coeff (the per-digit residues) by MPRANGED. The rest stay zero -- the
// closers never read them, and a zero digit is a legitimate value.
func mprangeBuf(t *testing.T, N, L, nP, d int, Q, P []uint64) []byte {
	t.Helper()
	g := layoutRelinMultiP(N, L, nP, d)
	hdr := (4 + L + nP) * 8
	buf := make([]byte, hdr+g.relinBytes)
	put64 := func(i int, v uint64) { binary.LittleEndian.PutUint64(buf[i*8:], v) }
	put64(0, uint64(N))
	put64(1, uint64(L))
	put64(2, uint64(nP))
	put64(3, uint64(d))
	for i := 0; i < L; i++ {
		put64(4+i, Q[i])
	}
	for v := 0; v < nP; v++ {
		put64(4+L+v, P[v])
	}
	poly := func(off, idx int, vals []uint64) {
		base := hdr + off + idx*N*8
		for m := 0; m < N; m++ {
			binary.LittleEndian.PutUint64(buf[base+m*8:], vals[m])
		}
	}

	// X<P advice. The prover recovers X by Garner CRT of (advice_v + PHalf) mod P_v,
	// so an advice of (X - PHalf) mod P_v reconstructs the X we intended -- which is
	// how the test controls a value it can only reach through the reconstruction.
	Pbig := big.NewInt(1)
	for v := 0; v < nP; v++ {
		Pbig.Mul(Pbig, new(big.Int).SetUint64(P[v]))
	}
	pHalf := new(big.Int).Rsh(Pbig, 1)
	for c := 0; c < 2; c++ {
		for v := 0; v < nP; v++ {
			row := make([]uint64, N)
			pv := new(big.Int).SetUint64(P[v])
			for m := 0; m < N; m++ {
				// A spread of magnitudes across [0,P): small, mid, and near the top,
				// so the bit decomposition is exercised at both ends of its width.
				x := new(big.Int).Rsh(Pbig, uint(1+(m+c)%17))
				x.Add(x, big.NewInt(int64(m*7919+c*104729)))
				x.Mod(x, Pbig)
				r := new(big.Int).Sub(x, pHalf)
				row[m] = new(big.Int).Mod(r, pv).Uint64()
			}
			poly(g.mdAdviceOff, c*nP+v, row)
		}
	}

	// Per-digit residues, same construction against each digit's group product.
	for i := 0; i < d; i++ {
		g0, gn := i*nP, i*nP+nP
		if gn > L {
			gn = L
		}
		grp := big.NewInt(1)
		for v := g0; v < gn; v++ {
			grp.Mul(grp, new(big.Int).SetUint64(Q[v]))
		}
		gHalf := new(big.Int).Rsh(grp, 1)
		for v := g0; v < gn; v++ {
			row := make([]uint64, N)
			qv := new(big.Int).SetUint64(Q[v])
			for m := 0; m < N; m++ {
				x := new(big.Int).Rsh(grp, uint(1+(m+v)%13))
				x.Add(x, big.NewInt(int64(m*40503+v*97)))
				x.Mod(x, grp)
				r := new(big.Int).Sub(x, gHalf)
				row[m] = new(big.Int).Mod(r, qv).Uint64()
			}
			poly(g.modupCoeffOff, v*d+i, row)
		}
	}
	return buf
}

// runRangeProver dispatches ONE range-closer topology key over `buf`.
func runRangeProver(t *testing.T, buf []byte, modCount int, topo string) string {
	t.Helper()
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	tf := filepath.Join(t.TempDir(), "mprange.bin")
	if err := os.WriteFile(tf, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"lattigo", tf, strconv.Itoa(len(buf)), strconv.Itoa(modCount),
		"0", "0", topo}
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
	var out strings.Builder
	cmd.Stdout = io.MultiWriter(os.Stderr, &out)
	cmd.Stderr = cmd.Stdout
	_ = cmd.Run()
	return out.String()
}

// TestMpRangeSNARK proves the X<P closer and one per-digit closer.
//
// HECATE_MPRANGE_NCK caps the coefficient count so the key stays small: the board is
// (n, bits(M)) and nothing else, so a prefix exercises the identical circuit shape
// at a fraction of the size. Guarded by RUN_MPRANGE_SNARK=1 (real CRS).
func TestMpRangeSNARK(t *testing.T) {
	if os.Getenv("RUN_MPRANGE_SNARK") != "1" {
		t.Skip("set RUN_MPRANGE_SNARK=1 to run the big-field range-closer prover")
	}
	N := catalogActiveN(t)
	// Two Q primes per digit and two special primes: the smallest shape that has a
	// real group product and a real P product, so both closers have a wide M.
	const L, nP, d = 4, 2, 2
	Q := []uint64{
		catalogSlotPrime(t, "Q14_28"), catalogSlotPrime(t, "Q15_28"),
		catalogSlotPrime(t, "Q16_28"), catalogSlotPrime(t, "Q17_28"),
	}
	P := []uint64{catalogSlotPrime(t, "Q0_60"), catalogSlotPrime(t, "Q1_60")}
	buf := mprangeBuf(t, N, L, nP, d, Q, P)
	t.Logf("multi-P dump: N=%d L=%d nP=%d d=%d, %d bytes (stages=%d)",
		N, L, nP, d, len(buf), bits.TrailingZeros(uint(N)))

	shape := "_L" + strconv.Itoa(L) + "_P" + strconv.Itoa(nP) + "_D" + strconv.Itoa(d)
	for _, tc := range []struct{ name, topo string }{
		{"X<P", "MPRANGEX" + shape + "_LIMB_0_Q0_60"},
		{"digit0", "MPRANGED" + shape + "_I0_LIMB_0_Q0_60"},
	} {
		out := runRangeProver(t, buf, L, tc.topo)
		if strings.Contains(out, "is_satisfied=0") {
			t.Errorf("%s (%s): R1CS NOT satisfied", tc.name, tc.topo)
			continue
		}
		if !strings.Contains(out, "proof=OK") {
			t.Errorf("%s (%s): no proof=OK", tc.name, tc.topo)
		}
	}
}
