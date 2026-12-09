package main

import (
	"fmt"
	"os"
)

// Runtime side of the BSGS linear-transform inner-sum capture (the fork emits via
// ring/lintrans_traced.go emitLinTransInner). Mirrors that file's index packing
// and self-checks the captured relation out_c[m] = Σ_di w_di[m]·in_di_c[m] (mod
// q_limb) — the plaintext-weighted accumulate the C++ LinearTransform_gadget
// proves. Checks BOTH the Q domain (regions lt*_in/_w/_out, primes Q) and the P
// domain (regions lt*_inP/_wP/_outP, primes P; i==0 operand is zero there). A PASS
// confirms the de-Montgomery'd / reduced capture is faithful over the full QP
// basis (catches Montgomery / indexing bugs without the heavy SNARK).

const (
	rtLtMaxGS   = 256
	rtLtMaxDiag = 64
	rtLtMaxLimb = 64
)

func rtLtOutBase(step, gs, comp int) int { return (step*rtLtMaxGS+gs)*2 + comp }
func rtLtWBase(step, gs, di int) int     { return (step*rtLtMaxGS+gs)*rtLtMaxDiag + di }
func rtLtInBase(step, gs, di, comp int) int {
	return ((step*rtLtMaxGS+gs)*rtLtMaxDiag+di)*2 + comp
}
func rtLtMetaIdx(step, gs int) int { return step*rtLtMaxGS + gs }

// rtBabyKey mirrors the fork's babyKey: packs (prefix c2s/s2c, matrix step, baby
// rotation index i) into one bm_result region index. The prefix flag MUST be folded
// in (c2s/s2c reuse step numbers and share baby indices, so they'd otherwise
// collide). Stride 2^20 / bias 2^19 — must match the fork exactly.
func rtBabyKey(pfxFlag, step, i int) int { return (pfxFlag*4096+step)*(1<<20) + i + (1 << 19) }

func (vm *VM) gadgetLinTrans(s *modupSink, pfx string) bootGadget {
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	N := 1 << vm.logN
	sample := 64 // coeffs checked per (step,gs,comp,limb); systematic bugs hit all
	if sample > N {
		sample = N
	}
	bad, steps, checks := 0, 0, 0
	edgeBad, edgeChecks := 0, 0

	// checkDomain verifies out_c = Σ_di w_di·in_di for one RNS basis. suffix ""
	// selects the Q regions/primes, "P" the P regions/primes; nLimb is the limb
	// count for that basis (level+1).
	checkDomain := func(step, gs, ctSize, numDiags, nLimb int, suffix string, primes []uint64) {
		for l := 0; l < nLimb && l < len(primes); l++ {
			q := primes[l]
			ws := make([][]uint64, numDiags)
			ok := true
			for di := 0; di < numDiags; di++ {
				ws[di] = s.m[msKey("lt"+pfx+"_w"+suffix, rtLtWBase(step, gs, di)*rtLtMaxLimb+l)]
				if ws[di] == nil {
					ok = false
				}
			}
			for comp := 0; comp < ctSize; comp++ {
				out := s.m[msKey("lt"+pfx+"_out"+suffix, rtLtOutBase(step, gs, comp)*rtLtMaxLimb+l)]
				ins := make([][]uint64, numDiags)
				for di := 0; di < numDiags; di++ {
					ins[di] = s.m[msKey("lt"+pfx+"_in"+suffix, rtLtInBase(step, gs, di, comp)*rtLtMaxLimb+l)]
					if ins[di] == nil {
						ok = false
					}
				}
				if !ok || out == nil {
					bad++
					continue
				}
				for m := 0; m < sample; m++ {
					var acc uint64
					for di := 0; di < numDiags; di++ {
						acc = (acc + mulModU(ws[di][m], ins[di][m], q)) % q
					}
					if acc != out[m] {
						bad++
					}
				}
				checks++
			}
		}
	}

	for step := 0; s.m[msKey("lt"+pfx+"_meta", rtLtMetaIdx(step, 0))] != nil; step++ {
		steps++
		for gs := 0; ; gs++ {
			meta := s.m[msKey("lt"+pfx+"_meta", rtLtMetaIdx(step, gs))]
			if meta == nil {
				break
			}
			level, ctSize, numDiags := int(meta[0]), int(meta[1]), int(meta[2])
			levelP := -1
			if len(meta) >= 5 {
				levelP = int(meta[4])
			}
			checkDomain(step, gs, ctSize, numDiags, level+1, "", Q)
			if levelP >= 0 {
				checkDomain(step, gs, ctSize, numDiags, levelP+1, "P", P)
			}

			// OP-TO-OP (baby-rot → inner-sum), FAITHFUL: each rotated operand in_di
			// equals the production baby rotation's output ctPreRot[diags[di]].Q,
			// captured directly (bm_result) right after AutomorphismHoistedLazy. This
			// binds the inner-sum proof's operand to the baby-rotation proof's output
			// region — confirming the di-th diagonal really consumes baby rotation i
			// (the composition wiring). Both sides are ctPreRot[i].Q; a mismatch means a
			// mislabeled diagonal (diagidx) or a mutated pre-rotation.
			pfxFlag := 0
			if pfx == "s2c" {
				pfxFlag = 1
			}
			diagidx := s.m[msKey("lt"+pfx+"_diagidx", rtLtMetaIdx(step, gs))]
			for di := 0; di < numDiags && di < len(diagidx); di++ {
				i := int(int64(diagidx[di]))
				if i == 0 {
					continue // i==0 operand is P·operand, not a baby rotation
				}
				bk := rtBabyKey(pfxFlag, step, i)
				for comp := 0; comp < ctSize; comp++ {
					for l := 0; l <= level && l < len(Q); l++ {
						q := Q[l]
						in := s.m[msKey("lt"+pfx+"_in", rtLtInBase(step, gs, di, comp)*rtLtMaxLimb+l)]
						res := s.m[msKey("bm_result", (bk*2+comp)*64+l)]
						if in == nil || res == nil {
							continue
						}
						edgeChecks++
						for m := 0; m < sample; m++ {
							if in[m]%q != res[m]%q {
								edgeBad++
							}
						}
					}
				}
			}
		}
	}
	if edgeChecks > 0 {
		if edgeBad == 0 {
			s.opMatch++
		} else {
			s.opMism++
			fmt.Fprintf(os.Stderr, "[ctos-trace] OP-TO-OP MISMATCH: inner-sum in_di != baby-rot output (%s, %d bad)\n", pfx, edgeBad)
		}
	}
	return bootGadget{"LinTrans(" + pfx + ")", bad == 0, "math",
		fmt.Sprintf("%d matrices, %d inner-sum limb-checks (Q+P)", steps, checks)}
}
