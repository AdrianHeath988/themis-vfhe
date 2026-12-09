package main

// Measures the Lattigo bootstrapping circuit's OWN precision at the exact residual
// parameters the Hecate Lattigo backend runs (LogN=15, q0=60-bit + 6x28-bit Q,
// P0_28, LogDefaultScale=25) — with no HEVM, no trace sink, no prover.
//
// Isolates "is the bootstrapping library accurate at these params" from "did our
// VM/instrumentation break it". ToyBoot end-to-end shows a flat ~0.75 absolute
// error that is INDEPENDENT of message amplitude; this test says whether the
// library reproduces that on its own.
//
// Variants separate the live hypotheses:
//   pinned-pool  = our exact config (StagePrimePool pinned to the catalog)
//   auto-pool    = let Lattigo pick its own stage primes  -> if this is accurate,
//                  the catalog-pinned pool is the defect
//   msgratio-fix = our config + Lattigo's own LogMessageRatio += 16 - LogN
//
// Run:  RUN_STOCK_BTP=1 go test -run TestStockBootstrapPrecision -v -timeout 60m

import (
	"math"
	"os"
	"testing"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
)

func TestStockBootstrapPrecision(t *testing.T) {
	if os.Getenv("RUN_STOCK_BTP") != "1" {
		t.Skip("set RUN_STOCK_BTP=1 (heavy: bootstrapping keygen at LogN=15)")
	}

	const (
		logN   = 15
		qCount = 6
		qBits  = 28
		pCount = 1
		q0Bits = 60
		scale  = 25
	)

	cases := []struct {
		name        string
		pinPool     bool
		msgRatioFix bool
	}{
		{"pinned-pool (our exact config)", true, false},
		{"auto-pool (Lattigo picks stage primes)", false, false},
		{"pinned-pool + LogMessageRatio+=16-LogN", true, true},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			cat, err := loadCatalog()
			if err != nil {
				t.Fatalf("loadCatalog (need HECATE set): %v", err)
			}
			Q, P, err := provableChain(cat, qCount, qBits, pCount, q0Bits)
			if err != nil {
				t.Fatalf("provableChain: %v", err)
			}
			params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
				LogN:            logN,
				Q:               Q,
				P:               P,
				LogDefaultScale: scale,
			})
			if err != nil {
				t.Fatalf("ckks params: %v", err)
			}
			t.Logf("residual: LogN=%d LogQP=%.1f slots=%d Delta=2^%d q0=%d (%d-bit)",
				params.LogN(), params.LogQP(), params.MaxSlots(), scale, Q[0], 60)

			btpLit := bootstrapping.ParametersLiteral{LogN: utils.Pointy(logN)}
			if tc.pinPool {
				pool, err := stagePrimePool(cat)
				if err != nil {
					t.Fatalf("stagePrimePool: %v", err)
				}
				btpLit.StagePrimePool = pool
			}
			btpParams, err := bootstrapping.NewParametersFromLiteral(params, btpLit)
			if err != nil {
				t.Fatalf("bootstrapping params: %v", err)
			}
			if tc.msgRatioFix {
				btpParams.Mod1ParametersLiteral.LogMessageRatio += 16 - params.LogN()
			}
			t.Logf("btp: LogMessageRatio=%d  bootstrap-chain L=%d nP=%d  depth=%d",
				btpParams.Mod1ParametersLiteral.LogMessageRatio,
				len(btpParams.BootstrappingParameters.Q()),
				len(btpParams.BootstrappingParameters.P()),
				btpParams.BootstrappingParameters.MaxLevel())

			sk := rlwe.NewKeyGenerator(btpParams.BootstrappingParameters).GenSecretKeyNew()
			btpKeys, _, err := btpParams.GenEvaluationKeys(sk)
			if err != nil {
				t.Fatalf("GenEvaluationKeys: %v", err)
			}
			eval, err := bootstrapping.NewEvaluator(btpParams, btpKeys)
			if err != nil {
				t.Fatalf("NewEvaluator: %v", err)
			}

			ecd := ckks.NewEncoder(params)
			enc := rlwe.NewEncryptor(params, sk)
			dec := rlwe.NewDecryptor(params, sk)

			// Real-valued inputs in [-1,1], matching how the Hecate runtime encodes.
			values := make([]float64, params.MaxSlots())
			for i := range values {
				values[i] = sampling.RandFloat64(-1, 1)
			}

			pt := ckks.NewPlaintext(params, 0)
			if err := ecd.Encode(values, pt); err != nil {
				t.Fatalf("encode: %v", err)
			}
			ct, err := enc.EncryptNew(pt)
			if err != nil {
				t.Fatalf("encrypt: %v", err)
			}
			if ct.Level() != 0 {
				t.Fatalf("expected level 0 input, got %d", ct.Level())
			}

			ctOut, err := eval.Bootstrap(ct)
			if err != nil {
				t.Fatalf("Bootstrap: %v", err)
			}

			out := make([]float64, params.MaxSlots())
			if err := ecd.Decode(dec.DecryptNew(ctOut), out); err != nil {
				t.Fatalf("decode: %v", err)
			}

			var se, maxAbs float64
			for i := range values {
				d := out[i] - values[i]
				se += d * d
				if a := math.Abs(d); a > maxAbs {
					maxAbs = a
				}
			}
			rms := math.Sqrt(se / float64(len(values)))
			bits := math.Inf(1)
			if rms > 0 {
				bits = -math.Log2(rms)
			}
			t.Logf("RESULT  rms=%.6g  max|err|=%.6g  precision=%.1f bits  (outLevel=%d)",
				rms, maxAbs, bits, ctOut.Level())
		})
	}
}
