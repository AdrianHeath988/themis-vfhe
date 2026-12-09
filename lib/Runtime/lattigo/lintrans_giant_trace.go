package main

import (
	"fmt"
	"os"
)

// Runtime self-check for the BSGS giant-step accumulate (the outer loop that ties
// the proven inner sums into the matrix-step output). The fork (lintrans_traced.go
// emitLinTransGiant / emitLinTransGiantOut) captures, per matrix step:
//   - cqp_gs[comp]  : each giant-step's rotate input  KS(tmp1_gs)+tmp0_gs
//   - idx_gs        : its automorphism index (identity for the j==0 step)
//   - cout[comp]    : the accumulated output BEFORE the final ÷P mod-down
// and we verify the permutation+accumulate relation (eval/NTT domain, mod q_limb)
//
//   cout[comp][m] = Σ_gs cqp_gs[comp][ idx_gs[m] ]        (out[m]=in[idx[m]]).
//
// A PASS confirms the giant-step glue is captured faithfully. The key-switch
// KS(tmp1_gs) producing each cqp is proved separately by the rotate/relin gadget;
// here cqp is treated as a captured intermediate so the outer structure is pinned.

func rtLtgCqpBase(step, gs, comp int) int { return (step*rtLtMaxGS+gs)*2 + comp }
func rtLtgCoutBase(step, comp int) int    { return step*2 + comp }

func (vm *VM) gadgetLinTransGiant(s *modupSink, pfx string) bootGadget {
	Q := vm.btpEval.BootstrappingParameters.Q()
	N := 1 << vm.logN
	sample := 64
	if sample > N {
		sample = N
	}
	bad, steps, checks := 0, 0, 0
	edgeBad, edgeChecks := 0, 0
	for step := 0; s.m[msKey("ltg"+pfx+"_gmeta", step)] != nil; step++ {
		steps++
		gmeta := s.m[msKey("ltg"+pfx+"_gmeta", step)]
		nGS, level := int(gmeta[0]), int(gmeta[1])
		// Preload all giant-step automorphism indices for this step.
		idx := make([][]uint64, nGS)
		for gs := 0; gs < nGS; gs++ {
			idx[gs] = s.m[msKey("ltg"+pfx+"_idx", step*rtLtMaxGS+gs)]
		}
		for comp := 0; comp < 2; comp++ {
			for l := 0; l <= level && l < len(Q); l++ {
				q := Q[l]
				cout := s.m[msKey("ltg"+pfx+"_cout", rtLtgCoutBase(step, comp)*rtLtMaxLimb+l)]
				cqp := make([][]uint64, nGS)
				ok := cout != nil
				for gs := 0; gs < nGS; gs++ {
					cqp[gs] = s.m[msKey("ltg"+pfx+"_cqp", rtLtgCqpBase(step, gs, comp)*rtLtMaxLimb+l)]
					if cqp[gs] == nil || idx[gs] == nil {
						ok = false
					}
				}
				if !ok {
					bad++
					continue
				}
				for m := 0; m < sample; m++ {
					var acc uint64
					for gs := 0; gs < nGS; gs++ {
						src := idx[gs][m]
						acc = (acc + cqp[gs][src]) % q
					}
					if acc != cout[m] {
						bad++
					}
				}
				checks++

				// OP-TO-OP (KS → accumulate): this ltg cqp (the accumulate's PUBLIC
				// input) must equal the giant key-switch's stashed lazy-QP output
				// (cqp:pfx:step:gs = ks_prod + c_in). PUBLIC on both sides.
				for gs := 0; gs < nGS; gs++ {
					src := s.edge[fmt.Sprintf("cqp:%s:%d:%d", pfx, step, gs)]
					if src == nil {
						continue
					}
					Lk := len(src) / (2 * N)
					if (comp*Lk+l+1)*N > len(src) {
						continue
					}
					edgeChecks++
					for m := 0; m < sample; m++ {
						if cqp[gs][m]%q != src[(comp*Lk+l)*N+m]%q {
							edgeBad++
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
			fmt.Fprintf(os.Stderr, "[ctos-trace] OP-TO-OP MISMATCH: accumulate input != KS output (%s, %d bad)\n", pfx, edgeBad)
		}
	}
	if steps == 0 {
		return bootGadget{"LinTransGiant(" + pfx + ")", false, "io", "no giant-steps captured"}
	}
	return bootGadget{"LinTransGiant(" + pfx + ")", bad == 0, "math",
		fmt.Sprintf("%d matrices, %d perm-accumulate limb-checks", steps, checks)}
}
