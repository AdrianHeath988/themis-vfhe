package main

import (
	"encoding/binary"
	"testing"

	"github.com/tuneinsight/lattigo/v6/ring"
)

// A program relin under nP=2: the traced multi-P key-switch produces EXACTLY the
// engine's own relinearization, its buffer passes the split boards' consistency
// check, and the evaluation-key slices the client pins (from vm.rlk, never the
// trace) are the ones the digit boards read out of the buffer.
func TestProgramRelinMultiP(t *testing.T) {
	t.Setenv("HECATE_LATTIGO_LOGN", "9")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	vm := newTestVM(t)
	if len(vm.params.P()) < 2 {
		t.Skipf("need nP>=2, got %d", len(vm.params.P()))
	}
	scale := uint64(vm.params.LogDefaultScale())
	a := make([]float64, vm.slots)
	b := make([]float64, vm.slots)
	for i := range a {
		a[i] = 0.3 + float64(i%11)*0.01
		b[i] = 0.7 - float64(i%5)*0.02
	}
	// Below the top of the chain, so L < the key's own level and the digit groups
	// of the level-L decomposition are a prefix of the key's.
	lvl := vm.params.MaxLevel() - 1
	ca := encParts(t, vm, a, lvl, scale)
	cb := encParts(t, vm, b, lvl, scale)
	prod, err := vm.eval.MulNew(ca, cb)
	if err != nil {
		t.Fatal(err)
	}
	want, err := vm.eval.RelinearizeNew(prod)
	if err != nil {
		t.Fatal(err)
	}
	got, buf, L, nP, d, ok := vm.captureRelinMultiP(prod)
	if !ok {
		t.Fatal("captureRelinMultiP ok=false")
	}
	for k := 0; k < 2; k++ {
		for l := 0; l < L; l++ {
			for x := range want.Value[k].Coeffs[l] {
				if got.Value[k].Coeffs[l][x] != want.Value[k].Coeffs[l][x] {
					t.Fatalf("traced relin differs from the engine's at comp %d limb %d", k, l)
				}
			}
		}
	}
	F := L + nP
	hdrLen := (4 + F) * 8
	if int(binary.LittleEndian.Uint64(buf[8:])) != L || int(binary.LittleEndian.Uint64(buf[24:])) != d {
		t.Fatalf("header does not describe the shape")
	}
	vm.selfCheckRotateMultiPRC(buf[hdrLen:], L, nP, d, vm.relinConstsMultiP(L, nP))
	if !vm.lastSelfCheckOK {
		t.Fatal("multi-P relin self-check failed")
	}

	// The pinned slices == what the board reads (evk region, idx (i*2+k)*F+fi).
	N := 1 << vm.logN
	g := layoutRelinMultiP(N, L, nP, d)
	for di := 0; di < d; di++ {
		for k := 0; k < 2; k++ {
			for fi := 0; fi < F; fi++ {
				p := vm.rlk.Value[di][0][k]
				var src []uint64
				var q, mred uint64
				if fi < L {
					s := vm.params.RingQ().SubRings[fi]
					src, q, mred = p.Q.Coeffs[fi], s.Modulus, s.MRedConstant
				} else {
					s := vm.params.RingP().SubRings[fi-L]
					src, q, mred = p.P.Coeffs[fi-L], s.Modulus, s.MRedConstant
				}
				off := hdrLen + g.evkOff + ((di*2+k)*F+fi)*N*8
				for x := 0; x < N; x++ {
					if binary.LittleEndian.Uint64(buf[off+x*8:]) != ring.IMForm(src[x], q, mred) {
						t.Fatalf("evk digit %d comp %d factor %d: the client's slice is not "+
							"what the board reads", di, k, fi)
					}
				}
			}
		}
	}
	if mpTopoInt("MPKSD_L3_P2_D2_I1_T1_LIMB_4_Q17_28", 'I') != 1 ||
		mpTopoInt("MPKSC_L3_P2_D2_T1_K0_LIMB_0_Q0_60", 'K') != 0 ||
		mpTopoInt("MPKSC_L3_P2_D2_T1_K0_LIMB_0_Q0_60", 'I') != -1 {
		t.Fatal("topology token parse")
	}
}
