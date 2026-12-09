package main

// Isolates the ROTATE at the exact residual parameters the Hecate Lattigo backend
// runs, using the SAME key-generation code path vm.go uses (kgen.GenGaloisKeysNew
// over params.GaloisElementForRotation(step), wrapped in a MemEvaluationKeySet
// alongside the relin key). No HEVM, no bytecode, no bootstrap, no trace sink.
//
// Why: ToyRot (a + a.rotate(1)) scores rms ~5.6 with corr ~0.14 even with the
// bootstrap replaced by an exact decrypt/re-encrypt shim and with the plain
// vm.eval.RotateNew path. The residual `a` term is intact and rot(a) is garbage of
// std ~5 -- i.e. ~2^32 in ciphertext units, larger than the primes, so the rotated
// ciphertext is decrypting to uniform noise. Lattigo reports NO error, so the key is
// found; the question is whether it is the RIGHT key.
//
// Run:  RUN_ROT_ISO=1 go test -run TestRotateIsolation -v

import (
	"math"
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

func TestRotateIsolation(t *testing.T) {
	if os.Getenv("RUN_ROT_ISO") != "1" {
		t.Skip("set RUN_ROT_ISO=1")
	}

	// Sweep the special-prime count AND q0 width. The hybrid key-switch needs
	// P >= the largest RNS decomposition digit; a 60-bit q0 makes digit 0 huge
	// (q0*q1*q2 ~ 2^120 at levelP=2) while P is only ~2^94.
	for _, q0Bits := range []int{60, 28} {
		for _, pCount := range []int{1, 3} {
			name := "q0=" + itoa(q0Bits) + "/pCount=" + itoa(pCount)
			t.Run(name, func(t *testing.T) { rotIso(t, pCount, q0Bits) })
		}
	}
}

// TestRotateBigP — the hybrid key-switch needs P >= the largest decomposition
// digit, and a 60-bit q0 puts 2^60 in digit 0 while P0_28 is only 2^30.9. Adding
// more 28-bit P primes never converges (each extra P prime merges MORE Q primes
// into each digit, so digit_max grows as fast as P). This checks the other axis:
// ONE P prime that is actually larger than q0 (the catalog's 61-bit P1_61).
func TestRotateBigP(t *testing.T) {
	if os.Getenv("RUN_ROT_ISO") != "1" {
		t.Skip("set RUN_ROT_ISO=1")
	}
	cat, err := loadCatalog()
	if err != nil {
		t.Fatalf("loadCatalog: %v", err)
	}
	Q, _, err := provableChain(cat, 6, 28, 1, 60) // 60-bit q0 + 6x ~2^30-31
	if err != nil {
		t.Fatalf("provableChain: %v", err)
	}
	for _, tc := range []struct {
		name string
		P    []uint64
	}{
		{"P=P0_28 (2^30.9, current)", []uint64{2013265921}},
		{"P=P1_61 (2^61 > q0)", []uint64{2305843009146585089}},
		{"P=P1_61+P2_61 (2^122)", []uint64{2305843009146585089, 2305843007334645761}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
				LogN: 15, Q: Q, P: tc.P, LogDefaultScale: 30,
			})
			if err != nil {
				t.Fatalf("params: %v", err)
			}
			kgen := rlwe.NewKeyGenerator(params)
			sk := kgen.GenSecretKeyNew()
			rlk := kgen.GenRelinearizationKeyNew(sk)
			gks := kgen.GenGaloisKeysNew([]uint64{params.GaloisElementForRotation(1)}, sk)
			eval := ckks.NewEvaluator(params, rlwe.NewMemEvaluationKeySet(rlk, gks...))
			ecd := ckks.NewEncoder(params)
			enc := rlwe.NewEncryptor(params, sk)
			dec := rlwe.NewDecryptor(params, sk)

			vals := make([]float64, params.MaxSlots())
			for i := range vals {
				vals[i] = sampling.RandFloat64(-1, 1)
			}
			pt := ckks.NewPlaintext(params, params.MaxLevel())
			if err := ecd.Encode(vals, pt); err != nil {
				t.Fatalf("encode: %v", err)
			}
			ct, err := enc.EncryptNew(pt)
			if err != nil {
				t.Fatalf("encrypt: %v", err)
			}
			out, err := eval.RotateNew(ct, 1)
			if err != nil {
				t.Fatalf("RotateNew: %v", err)
			}
			got := make([]float64, params.MaxSlots())
			if err := ecd.Decode(dec.DecryptNew(out), got); err != nil {
				t.Fatalf("decode: %v", err)
			}
			n := len(vals)
			var se float64
			for i := 0; i < n; i++ {
				d := got[i] - vals[(i+1)%n]
				se += d * d
			}
			t.Logf("LogQP=%.1f  rotate rms=%.6g", params.LogQP(), math.Sqrt(se/float64(n)))
		})
	}
}

func itoa(v int) string {
	if v < 10 {
		return string(rune('0' + v))
	}
	return string(rune('0'+v/10)) + string(rune('0'+v%10))
}

func rotIso(t *testing.T, pCount, q0Bits int) {
	cat, err := loadCatalog()
	if err != nil {
		t.Fatalf("loadCatalog (need HECATE set): %v", err)
	}
	Q, P, err := provableChain(cat, 6, 28, pCount, q0Bits)
	if err != nil {
		t.Fatalf("provableChain: %v", err)
	}
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: 15, Q: Q, P: P, LogDefaultScale: 30,
	})
	if err != nil {
		t.Fatalf("params: %v", err)
	}
	t.Logf("LogN=%d slots=%d Delta=2^30 |Q|=%d |P|=%d LogQP=%.1f MaxLevel=%d P=%v",
		params.LogN(), params.MaxSlots(), len(Q), len(P), params.LogQP(), params.MaxLevel(), P)

	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	rlk := kgen.GenRelinearizationKeyNew(sk)

	// EXACTLY vm.go's galois-key construction.
	const step = 1
	galEl := params.GaloisElementForRotation(step)
	gks := kgen.GenGaloisKeysNew([]uint64{galEl}, sk)
	evk := rlwe.NewMemEvaluationKeySet(rlk, gks...)
	eval := ckks.NewEvaluator(params, evk)
	t.Logf("galEl for rotation(%d) = %d", step, galEl)

	ecd := ckks.NewEncoder(params)
	enc := rlwe.NewEncryptor(params, sk)
	dec := rlwe.NewDecryptor(params, sk)

	values := make([]float64, params.MaxSlots())
	for i := range values {
		values[i] = sampling.RandFloat64(-1, 1)
	}

	// CONTROL: relin (mulcc) is the OTHER key-switch, using rlk from the SAME kgen
	// and the SAME MemEvaluationKeySet. If this is accurate while rotate is noise,
	// the fault is galois-specific, not the key-switch machinery.
	{
		pt := ckks.NewPlaintext(params, params.MaxLevel())
		if err := ecd.Encode(values, pt); err != nil {
			t.Fatalf("encode: %v", err)
		}
		ct, err := enc.EncryptNew(pt)
		if err != nil {
			t.Fatalf("encrypt: %v", err)
		}
		sq, err := eval.MulRelinNew(ct, ct)
		if err != nil {
			t.Fatalf("MulRelinNew: %v", err)
		}
		if err := eval.Rescale(sq, sq); err != nil {
			t.Fatalf("Rescale: %v", err)
		}
		got := make([]float64, params.MaxSlots())
		if err := ecd.Decode(dec.DecryptNew(sq), got); err != nil {
			t.Fatalf("decode: %v", err)
		}
		var se float64
		for i := range values {
			d := got[i] - values[i]*values[i]
			se += d * d
		}
		t.Logf("CONTROL relin(mulcc a*a): rms=%.6g   <- uses rlk, same keyset",
			math.Sqrt(se/float64(len(values))))
	}

	// Rotate at a few levels: the VM rotates near the top of the chain.
	for _, lvl := range []int{params.MaxLevel(), 4, 1} {
		pt := ckks.NewPlaintext(params, lvl)
		if err := ecd.Encode(values, pt); err != nil {
			t.Fatalf("encode: %v", err)
		}
		ct, err := enc.EncryptNew(pt)
		if err != nil {
			t.Fatalf("encrypt: %v", err)
		}

		out, err := eval.RotateNew(ct, step)
		if err != nil {
			t.Fatalf("RotateNew(level %d): %v", lvl, err)
		}

		got := make([]float64, params.MaxSlots())
		if err := ecd.Decode(dec.DecryptNew(out), got); err != nil {
			t.Fatalf("decode: %v", err)
		}

		// hc rotate(1) == roll(-1): got[i] should equal values[i+1].
		n := len(values)
		var se float64
		for i := 0; i < n; i++ {
			d := got[i] - values[(i+1)%n]
			se += d * d
		}
		rms := math.Sqrt(se / float64(n))

		// Sanity: is it maybe rotating the OTHER way?
		var seAlt float64
		for i := 0; i < n; i++ {
			d := got[i] - values[(i-1+n)%n]
			seAlt += d * d
		}
		rmsAlt := math.Sqrt(seAlt / float64(n))

		var maxAbs float64
		for _, v := range got {
			if a := math.Abs(v); a > maxAbs {
				maxAbs = a
			}
		}

		t.Logf("level=%2d  rms(vs roll-1)=%-12.6g  rms(vs roll+1)=%-12.6g  max|out|=%.4g",
			lvl, rms, rmsAlt, maxAbs)
	}
}
