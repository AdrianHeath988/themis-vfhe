package main

// Streaming assembler for the CoeffsToSlots / SlotsToCoeffs key-switches (baby-step
// + giant-step rotations) captured from the REAL bootstrap. The fork emits each
// rotation's full multi-P key-switch (GadgetProductMultiPTraced + ÷P mod-down +
// output automorphism) into the shared sink under "ks_*" regions, ending in
// "ks_meta". flushKS drains ONE rotation's regions into a layout_relin_multip
// buffer — the same normal rotation format prove_relin_multip (MPKS) consumes —
// self-checks it against the bootstrap chain, optionally dumps it for offline SNARK
// proving, and clears the keys so the next rotation reuses the memory.

import (
	"encoding/binary"
	"fmt"
	"math/big"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// assembleKSBuffer gathers the current rotation's "ks_*" regions from the sink map
// into a layout_relin_multip buffer (+ bootstrap Q/P primes + automorphism idx
// tail), self-describing for the C++ prover.
// assembleKSBuffer packs a captured multi-P key-switch (regions under `prefix`,
// e.g. "ks_" for a rotation, "rl_" for a relinearization) into a layout_relin_multip
// buffer. The trailing automorphism-index region is filled from "<prefix>idx" when
// present (rotation's real permutation) and falls back to the IDENTITY index (relin
// has no output permutation ⇒ result = c_in + ks).
func (vm *VM) assembleKSBuffer(s *modupSink, prefix string, N, L, nP, d int) []byte {
	F := L + nP
	g := layoutRelinMultiP(N, L, nP, d)
	// A GIANT-step BSGS rotation also carries c_in's P half (the accumulate operand
	// is KS_lazy(tmp1) + tmp0 over QP, and tmp0.P is not zero), appended after the
	// automorphism-index trailer so every earlier offset is unchanged:
	//   [relin_multip][F primes][N idx][nP*N c_inP]
	// prove_baby_combine's giant form reads it there.
	withCinP := s.m[msKey(prefix+"c_inP", 0)] != nil
	size := g.relinBytes + F*8 + N*8
	if withCinP {
		size += nP * N * 8
	}
	buf := make([]byte, size)
	sink := &relinMultiPSink{buf: buf, base: 0, N: N, stages: g.stages, g: g}

	cp := func(region string, idx int) {
		if v := s.m[msKey(prefix+region, idx)]; v != nil {
			sink.Poly(region, idx, v)
		}
	}
	cpStage := func(region string, idx int) {
		for st := 0; st < g.stages; st++ {
			if v := s.m[stageKey(prefix+region, idx, st)]; v != nil {
				sink.Stage(region, idx, st, v)
			}
		}
	}
	for fi := 0; fi < F; fi++ {
		for i := 0; i < d; i++ {
			cp("modup_coeff", fi*d+i)
			cpStage("modup_ntt", fi*d+i)
		}
	}
	for i := 0; i < d; i++ {
		for k := 0; k < 2; k++ {
			for fi := 0; fi < F; fi++ {
				cp("evk", (i*2+k)*F+fi)
			}
		}
	}
	for k := 0; k < 2; k++ {
		for fi := 0; fi < F; fi++ {
			cp("prod", k*F+fi)
		}
		for v := 0; v < nP; v++ {
			cp("md_advice", k*nP+v)
		}
		for i := 0; i < L; i++ {
			cp("md_divround", k*L+i)
			cpStage("md_ntt", k*L+i)
			cp("ks", k*L+i)
			cp("c_in", k*L+i)
			cp("result", k*L+i)
		}
	}
	bp := vm.btpEval.BootstrappingParameters
	Q, P := bp.Q(), bp.P()
	for i := 0; i < L; i++ {
		binary.LittleEndian.PutUint64(buf[g.relinBytes+i*8:], Q[i])
	}
	for v := 0; v < nP; v++ {
		binary.LittleEndian.PutUint64(buf[g.relinBytes+(L+v)*8:], P[v])
	}
	idx := s.m[msKey(prefix+"idx", 0)]
	for j := 0; j < N; j++ {
		v := uint64(j) // identity (relin: no permutation)
		if idx != nil && j < len(idx) {
			v = idx[j]
		}
		binary.LittleEndian.PutUint64(buf[g.relinBytes+F*8+j*8:], v)
	}
	if withCinP {
		base := g.relinBytes + F*8 + N*8
		for v := 0; v < nP; v++ {
			if cp := s.m[msKey(prefix+"c_inP", v)]; cp != nil {
				for j := 0; j < N && j < len(cp); j++ {
					binary.LittleEndian.PutUint64(buf[base+(v*N+j)*8:], cp[j])
				}
			}
		}
	}
	return buf
}

// withTopoToken inserts `tok` into every topology key of a (limb, topo) pair list,
// just before its _LIMB_ -- where the shape tokens live, so every slot parser is
// unaffected.
func withTopoToken(pairs []string, tok string) []string {
	out := make([]string, len(pairs))
	for j := range pairs {
		out[j] = pairs[j]
		if j%2 == 1 {
			if i := strings.Index(pairs[j], "_LIMB_"); i >= 0 {
				out[j] = pairs[j][:i] + tok + pairs[j][i:]
			}
		}
	}
	return out
}

// clearPrefix drops every sink key with the given prefix (frees the rotation's
// regions after it is drained).
func (s *modupSink) clearPrefix(prefix string) {
	for k := range s.m {
		if strings.HasPrefix(k, prefix) {
			delete(s.m, k)
		}
	}
}

// appendCtosManifest writes ONE line to <ksDir>/ctos_proofs.manifest fully
// specifying a vfhe_prove_tool invocation for this op (consumed + GPU-balanced by
// vfhe_prove_all): "<name> <bytes> <mod_count> <aux> <limb0> <topo0> [<limb1>
// <topo1> ...]" — the same flat format dumpOfflineProof uses for inner-sum/accumulate.
func (s *modupSink) appendCtosManifest(name string, nbytes, modCount int, aux uint64, pairs []string) {
	if s.ksDir == "" {
		return
	}
	// A buffer with no limb/topology pair carries no crs_id, so it can never be
	// dispatched -- but its caller has usually already declared the edges it
	// produces, which then read as bound with no board behind them. Dropping the
	// line quietly makes that invisible in both the manifest and the coverage
	// report, so say so instead.
	if len(pairs) == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] WARNING %s: none of its per-digit "+
			"primes are in the prime catalog, so no topology key could be derived "+
			"and this buffer will NOT be proved (its declared edges are unbacked)\n",
			name)
		return
	}
	s.noteSubOp(name)
	mf, err := os.OpenFile(filepath.Join(s.ksDir, "ctos_proofs.manifest"),
		os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	fmt.Fprintf(mf, "%s %d %d %d %s\n", name, nbytes, modCount, aux, strings.Join(pairs, " "))
	mf.Close()
}

// bootstrapSubOp mirrors vfhe::bootstrap_sub_op (include/vfhe/CrsPlan.h): the
// synthetic program op index of one bootstrap sub-proof, drawn from a band above
// anything the compiler emits.
//
// A bootstrap is ONE ckks.bootstrapc to the compiler, so every board in the family
// would otherwise dispatch under that one index -- and any two publishing the same
// port role at the same limb would land on one chaining net, which an honest run
// then reports as a conflict.
//
// THE UNIT IS THE BUFFER, NOT THE LINE. One logical op writes SEVERAL manifest
// lines: a split key-switch emits d digit lines, ctOut combine lines and a range
// line, all naming the same dump buffer. Those boards are meant to chain to each
// other -- the digit board publishes its partial as `t.<di>.<k>` and the combine
// board consumes `t.<i>.<comp>` -- and ChainVerifier keys a `t` net on the OWNER
// op. Numbering per line gave them different owners, so every partial net fell
// apart into single-member endpoints that nothing could pin. Numbering per buffer
// puts one rotation's boards on one index, which is exactly the scope those
// intra-op nets are defined over, while different rotations stay separate.
//
// It is the buffer's POSITION in the manifest, because that is the only identity
// the plan probe and a real run can agree on -- both walk the same deterministic
// bootstrap through this same writer -- whereas a hash of the shape would collide
// whenever two proofs share a topology key and a limb (the same rotation at the
// same prime, on different data). vfhe_prove_all recovers the identical number by
// counting distinct buffer names as it replays the manifest.
const bootstrapSubOpBase = 1 << 24

func bootstrapSubOp(bufferIndex int) int { return bootstrapSubOpBase + bufferIndex }

// noteSubOp assigns this buffer its sub-op index the first time a line names it.
func (s *modupSink) noteSubOp(name string) int {
	if s.subOpOf == nil {
		s.subOpOf = map[string]int{}
	}
	if i, ok := s.subOpOf[name]; ok {
		return i
	}
	i := len(s.subOpOf)
	s.subOpOf[name] = i
	return i
}

// mpShape are the shape determinants of a multi-P op's R1CS. They travel in the
// topology_key so the C++ prover can size the board with NO trace: L/nP set the
// P-integer bit-width and the per-digit group products, k the digit count (D, for a
// key-switch) or component count (C, mod-down), and galEl the output automorphism.
// The same tokens address the public-constants manifest entry that the trace-free
// (crs_only) path loads the RNS header + idx from — so the CRS it generates is for
// byte-identical constraints to the ones the prove path later builds. Mirrors the
// LINTRANS/PERMACC "STEP<n>_N<k>" tokens.
type mpShape struct {
	L, nP, k int
	kChar    byte // 'D' = grouped digits (key-switch), 'C' = components (mod-down)
	galEl    uint64
	hasGal   bool
	// DIGIT INDEX, on a split key-switch's digit lines only.
	//
	// It belongs in the key because the digit BOARD depends on it. Digit di
	// decomposes over the Q primes [di*nP, min((di+1)*nP, L)), and Bd -- the number
	// of bits per coefficient, hence the board's constraint count and statement
	// size -- is the bit length of that group's product. The groups cover different
	// primes and the last one is short, so Bd genuinely differs per digit (measured:
	// 60 / 90 / 120 on one shape).
	//
	// Without it, d different R1CS collapsed onto one crs_id: the first digit
	// generated a key and every later one hit ensure_crs's constraint-system FNV
	// check as a hard abort. It travelled only in the manifest's `aux` field, which
	// the topology key -- and therefore the key identity -- never sees.
	digit    int
	hasDigit bool
	// DIGIT BOUND, on the ModUp key-switch's digit lines only.
	//
	// A real key-switch decomposes, so digit di is bounded by its group's prime
	// product and the board sizes its range proof from that. The bootstrap ModUp
	// switch does NOT decompose -- every digit is the same centered q0 lift times
	// a scalar (see the evaluator's ks_digit_bound) -- so that assumption is
	// simply false for it, and where the true bound exceeds the group product the
	// board has to be built from the bound instead. That is a different R1CS, so
	// it must be a different key; carrying the bound in the token is what makes
	// the crs id say so. Set ONLY on the digits whose group cannot hold it, so
	// every digit whose group is already wider keeps the key it always had.
	digitBound uint64
	hasBound   bool
}

// groupHoldsBound reports whether digit di's prime group is wide enough to
// represent a centered value of magnitude `bound` -- i.e. grp/2 >= bound. The
// group product runs to hundreds of bits, hence big.Int.
func groupHoldsBound(Q []uint64, di, nP, L int, bound uint64) bool {
	g0, ghi := di*nP, (di+1)*nP
	if ghi > L {
		ghi = L
	}
	grp := big.NewInt(1)
	for i := g0; i < ghi && i < len(Q); i++ {
		grp.Mul(grp, new(big.Int).SetUint64(Q[i]))
	}
	twice := new(big.Int).Lsh(new(big.Int).SetUint64(bound), 1)
	return grp.Cmp(twice) >= 0
}

// token renders "_L8_P4_D2" (+ "_G<galEl>" when the key-switch permutes its output).
// It is placed between the kind prefix and "_LIMB_", where the C++ parser reads it —
// never after, so the trailing catalog slot ("..._LIMB_8_P0_28") can't be mistaken
// for a shape token.
func (s mpShape) token() string {
	t := fmt.Sprintf("_L%d_P%d_%c%d", s.L, s.nP, s.kChar, s.k)
	if s.hasDigit {
		t += fmt.Sprintf("_I%d", s.digit)
	}
	if s.hasBound {
		t += fmt.Sprintf("_W%d", s.digitBound)
	}
	if s.hasGal {
		t += fmt.Sprintf("_G%d", s.galEl)
	}
	return t
}

// multiPFactorPairs builds the per-factor proof (limb, topo) tokens for a self-
// describing multi-P op buffer [N,L,nP,...,Q,P]: factor fi < L is Q-limb Q[fi], fi
// in [L,nFactors) is special prime P[fi-L]. `kind` is the topo prefix (MPKS for the
// key-switch over the full QP basis ⇒ nFactors=L+nP; MDP for the ÷P mod-down whose
// output is Q-only ⇒ nFactors=L). Factors whose prime is not catalog-bound are
// skipped (unprovable). If rangeKind!="" a big-field range closer over the bottom
// (60-bit q0) slot is appended (MDRANGE — forces the shared CRT integer X unique,
// routed to the big-int field via the q0 slot). The key-switch's range closers are
// NOT emitted here: it has d+1 of them at d+1 different widths, so they get one
// line each via appendRangeLines.
func (vm *VM) multiPFactorPairs(Q, P []uint64, nFactors, L int, kind, rangeKind string, sh mpShape) []string {
	vm.ensurePrimeToSlot()
	tok := sh.token()
	var pairs []string
	for fi := 0; fi < nFactors; fi++ {
		var prime uint64
		if fi < L && fi < len(Q) {
			prime = Q[fi]
		} else if fi-L < len(P) {
			prime = P[fi-L]
		} else {
			continue
		}
		slot, ok := vm.primeToSlot[prime]
		if !ok {
			continue
		}
		pairs = append(pairs, fmt.Sprintf("%d", fi), fmt.Sprintf("%s%s_LIMB_%d_%s", kind, tok, fi, slot))
	}
	if rangeKind != "" {
		if slot, ok := vm.primeToSlot[Q[0]]; ok {
			pairs = append(pairs, "0", fmt.Sprintf("%s%s_LIMB_0_%s", rangeKind, tok, slot))
		}
	}
	return pairs
}

// ksFactorPairs builds the (limb, topo) pairs for ONE split sub-shape line (kind =
// MPKSD digit / MPKSC combine): every factor fi gets one pair
// "<fi> <kind><shape>_LIMB_<fi>_<slot>" (slot = catalog slot of Q[fi]/P[fi-L]); the
// line's shared aux carries the digit/component index. Factors whose prime is not
// catalog-bound are skipped (unprovable).
func (vm *VM) ksFactorPairs(Q, P []uint64, F, L int, kind string, sh mpShape) []string {
	vm.ensurePrimeToSlot()
	tok := sh.token()
	var pairs []string
	for fi := 0; fi < F; fi++ {
		var prime uint64
		if fi < L && fi < len(Q) {
			prime = Q[fi]
		} else if fi-L < len(P) {
			prime = P[fi-L]
		} else {
			continue
		}
		if slot, ok := vm.primeToSlot[prime]; ok {
			pairs = append(pairs, fmt.Sprintf("%d", fi), fmt.Sprintf("%s%s_LIMB_%d_%s", kind, tok, fi, slot))
		}
	}
	return pairs
}

// appendRangeLines writes the key-switch's big-field range-closer manifest lines:
// ONE line per range BOARD, not one line for the family.
//
// A key-switch runs d+1 range boards and they are d+1 different constraint
// systems: the X<P closer is bits(P) wide, digit i's is bits(∏ its group's Q
// primes) wide, and the groups differ (the last one is short). All of them used to
// go out under a single "MPRANGE" topology key, hence a single crs_id, so under
// crs-plan addressing the first minted the key and every later one aborted on
// ensure_crs's fnv assertion. Splitting the KEY -- MPRANGEX for the X<P closer,
// MPRANGED with the existing "_I<digit>" token per digit -- gives each its own
// identity through the derivation the plan and the prover already share, instead
// of an expansion table only one of them would know about.
//
// The shape deliberately drops the Galois element (`sh` carries one for a
// rotation): gen_board_wide_range bakes only (n, B) and M−1, so keying it by the
// automorphism minted one identical big-field key per rotation.
func (vm *VM) appendRangeLines(s *modupSink, name string, nbytes, modCount, L, nP, d int,
	Q []uint64, digitBound uint64, withX bool) {
	slot, ok := vm.primeToSlot[Q[0]]
	if !ok {
		return
	}
	sh := mpShape{L: L, nP: nP, k: d, kChar: 'D'}
	// The X<P closer bounds the mod-down's CRT integer, whose bits only the split
	// COMBINE boards carry. A BSGS rotation proves no combine (its consumed value is
	// the lazy QP one, before any mod-down), so it has no X to bound.
	if withX {
		s.appendCtosManifest(name, nbytes, modCount, 0,
			[]string{"0", fmt.Sprintf("MPRANGEX%s_LIMB_0_%s", sh.token(), slot)})
	}
	for di := 0; di < d; di++ {
		shd := sh
		shd.digit, shd.hasDigit = di, true
		// This board ranges the digit the MPKSD board binds, at the same Bd, so
		// the same bound governs it.
		if digitBound > 0 && !groupHoldsBound(Q, di, nP, L, digitBound) {
			shd.digitBound, shd.hasBound = digitBound, true
		}
		s.appendCtosManifest(name, nbytes, modCount, uint64(di),
			[]string{"0", fmt.Sprintf("MPRANGED%s_LIMB_0_%s", shd.token(), slot)})
	}
}

// flushKS is invoked (from modupSink.Poly) when a rotation's "ks_meta" arrives —
// all of that rotation's "ks_*" regions are now present. meta = [N,L,nP,d,galEl].
// It assembles, self-checks against the bootstrap rings, optionally dumps, then
// clears the "ks_*" keys.
func (vm *VM) flushKS(s *modupSink, meta []uint64) {
	if len(meta) < 4 {
		s.clearPrefix("ks_")
		return
	}
	if s.ksMax > 0 && s.ksCount >= s.ksMax {
		s.clearPrefix("ks_")
		return // capped (validation runs); still drain memory
	}
	N, L, nP, d := int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
	buf := vm.assembleKSBuffer(s, "ks_", N, L, nP, d)
	// Before anything clears the "ks_" regions: the facts the multi-P port map
	// needs and cannot infer (ks_portmap_probe.go). Diagnostic only.
	vm.ksPortMapProbe(s, "ks_", meta, N, L, nP, d)

	bp := vm.btpEval.BootstrappingParameters
	rc := vm.relinConstsMultiPRings(bp.RingQ(), bp.RingP(), L, nP)
	saved := vm.lastSelfCheckOK
	vm.selfCheckRotateMultiPRC(buf, L, nP, d, rc)
	ok := vm.lastSelfCheckOK
	vm.lastSelfCheckOK = saved
	if ok {
		s.ksPass++
	} else {
		s.ksFail++
		fmt.Fprintf(os.Stderr, "[ctos-trace] rotation %d self-check FAILED (L=%d nP=%d d=%d)\n",
			s.ksCount, L, nP, d)
	}

	// OP-TO-OP (transform-mediated): bind the giant key-switch's INPUT to the ÷P
	// mod-down that produced it. The KS decomposes its input, so the input isn't a
	// direct region — but for each in-group Q factor fi the last NTT stage of its
	// modup_ntt equals the input in NTT (= tmp1_Q). Compare that to the stashed
	// mod-down output (kind 0, "tmp1:pfx:step:gs"). PUBLIC on both sides.
	if len(meta) >= 8 {
		step, gs, pfxFlag := int(meta[5]), int(int64(meta[6])), int(meta[7])
		pfx := "c2s"
		if pfxFlag == 1 {
			pfx = "s2c"
		}
		if src := s.edge[fmt.Sprintf("tmp1:%s:%d:%d", pfx, step, gs)]; src != nil {
			Q := bp.Q()
			bad, edges := 0, 0
			last := bits.TrailingZeros(uint(N)) - 1
			for fi := 0; fi < L && fi < len(Q); fi++ {
				ntt := s.m[stageKey("ks_modup_ntt", fi*d+fi/nP, last)]
				if ntt == nil {
					continue
				}
				edges++
				for x := 0; x < N; x++ {
					if ntt[x]%Q[fi] != src[fi*N+x]%Q[fi] {
						bad++
					}
				}
			}
			if edges > 0 {
				if bad == 0 {
					s.opMatch++
				} else {
					s.opMism++
					fmt.Fprintf(os.Stderr,
						"[ctos-trace] OP-TO-OP MISMATCH: KS input != ÷P output (step=%d gs=%d, %d bad)\n",
						step, gs, bad)
				}
			}
		}

		// Stash this giant key-switch's OUTPUT for the giant-ACCUMULATE to chain to.
		// The accumulate consumes cqp = MAC(tmp1)+tmp0 (lazy QP, pre-rotation); the
		// KS's captured lazy-QP MAC `ks_prod` PLUS its c_in (tmp0) equal it per Q
		// factor: cqp[0]=prod[0]+c_in[0], cqp[1]=prod[1]. Checked post-hoc in
		// gadgetLinTransGiant against the persistent ltg cqp. Giant steps only (gs>=0).
		if gs >= 0 {
			Q := bp.Q()
			flat := make([]uint64, 2*L*N)
			for k := 0; k < 2; k++ {
				for fi := 0; fi < L && fi < len(Q); fi++ {
					prod := s.m[msKey("ks_prod", k*(L+nP)+fi)]
					if prod == nil {
						continue
					}
					var cin []uint64
					if k == 0 {
						cin = s.m[msKey("ks_c_in", fi)] // comp0 = tmp0 (comp*L+fi, comp=0)
					}
					for x := 0; x < N; x++ {
						v := prod[x] % Q[fi]
						if cin != nil {
							v = (v + cin[x]) % Q[fi]
						}
						flat[(k*L+fi)*N+x] = v
					}
				}
			}
			s.edge[fmt.Sprintf("cqp:%s:%d:%d", pfx, step, gs)] = flat
		}

		// OP-TO-OP (prev-op → next-matrix): a baby rotation's c_in (= this matrix's
		// input ctIn.c0) must equal the PREVIOUS op's output — the rescale of the
		// prior level ("rescaled:pfx:step-1") or, within a level, the prior matrix's
		// ÷P output ("mout:pfx:step-1"). Closes rescale→next-matrix.
		if gs < 0 {
			Q := bp.Q()
			src := s.edge[fmt.Sprintf("rescaled:%s:%d", pfx, step-1)]
			if src == nil {
				src = s.edge[fmt.Sprintf("mout:%s:%d", pfx, step-1)]
			}
			if src != nil {
				Lk := len(src) / (2 * N)
				bad, edges := 0, 0
				for l := 0; l < L && l < Lk && l < len(Q); l++ {
					cin := s.m[msKey("ks_c_in", l)] // comp 0 (c_in[0*L+l])
					if cin == nil {
						continue
					}
					edges++
					for x := 0; x < N; x++ {
						if cin[x]%Q[l] != src[l*N+x]%Q[l] {
							bad++
						}
					}
				}
				if edges > 0 {
					if bad == 0 {
						s.opMatch++
					} else {
						s.opMism++
						fmt.Fprintf(os.Stderr,
							"[ctos-trace] OP-TO-OP MISMATCH: baby-rot c_in != prev output (step=%d, %d bad)\n",
							step, bad)
					}
				}
			}

			// Stash this baby rotation's OUTPUT (ctPreRot[babyIdx] = γ(MAC+c_in),
			// the lazy-QP rotated operand the inner sum consumes as in_di) under
			// "babyrot:pfx:step:babyIdx". γ via the captured automorphism index.
			if len(meta) >= 9 {
				babyIdx := int(int64(meta[8]))
				idx := s.m[msKey("ks_idx", 0)]
				if babyIdx >= 0 && idx != nil {
					Q, P := bp.Q(), bp.P()
					F := L + nP
					flat := make([]uint64, 2*L*N)
					for k := 0; k < 2; k++ {
						for fi := 0; fi < L && fi < len(Q); fi++ {
							prod := s.m[msKey("ks_prod", k*F+fi)]
							if prod == nil {
								continue
							}
							// ctPreRot[i].Q[0] = γ(MAC[0] + P·c0); MAC[1] only for k==1.
							// c_in = ctIn.c0 must be scaled by P=∏Pv (mod q_fi).
							var cin []uint64
							var pmod uint64 = 1
							if k == 0 {
								cin = s.m[msKey("ks_c_in", fi)]
								for v := 0; v < nP && v < len(P); v++ {
									pmod = (pmod * (P[v] % Q[fi])) % Q[fi]
								}
							}
							base := make([]uint64, N)
							for x := 0; x < N; x++ {
								v := prod[x] % Q[fi]
								if cin != nil {
									v = (v + mulModU(pmod, cin[x]%Q[fi], Q[fi])) % Q[fi]
								}
								base[x] = v
							}
							for m := 0; m < N; m++ { // γ: out[m] = base[idx[m]]
								flat[(k*L+fi)*N+m] = base[idx[m]]
							}
						}
					}
					s.edge[fmt.Sprintf("babyrot:%s:%d:%d", pfx, step, babyIdx)] = flat
				}
			}
		}
	}

	if s.ksDir != "" {
		hdr := make([]byte, (4+L+nP)*8)
		put := func(i int, v uint64) { binary.LittleEndian.PutUint64(hdr[i*8:], v) }
		put(0, uint64(N))
		put(1, uint64(L))
		put(2, uint64(nP))
		put(3, uint64(d))
		Q, P := bp.Q(), bp.P()
		for i := 0; i < L; i++ {
			put(4+i, Q[i])
		}
		for v := 0; v < nP; v++ {
			put(4+L+v, P[v])
		}
		name := fmt.Sprintf("ctos_ks_%05d.bin", s.ksCount)
		s.writeDump(name, append(hdr, buf...))
		// Setup constants for crs_only keygen (see setupPubConst): the shape header,
		// the rotation's automorphism (every rotation carries its Galois element), and
		// the identity for a switch that does not rotate (ModUp's sparse->dense
		// switch). The giant-step lazy combine reads no automorphism at all.
		{
			hw := []uint64{uint64(N), uint64(L), uint64(nP), uint64(d)}
			hw = append(hw, Q[:L]...)
			hw = append(hw, P[:nP]...)
			s.setupMpShape("mpks", hw)
			if len(meta) >= 5 {
				s.setupMpRotIdx(L, nP, d, N, meta[4], true, s.m[msKey("ks_idx", 0)])
			}
			if len(meta) < 5 {
				s.setupMpRotIdx(L, nP, d, N, 0, false, nil)
			}
		}
		// Manifest — SPLIT key-switch (Option A): the monolith MPKS factor is 2^27
		// domain (needs field 2-adicity s>=27; 28-bit primes have s=25), so split the
		// MAC's d independent digit terms into d DIGIT sub-proofs (aux=di) + ctOut=2
		// per-component COMBINE sub-proofs (aux=k), each ~1 NTT → 2^25 (fits s=25 on the
		// native GPU path). Each line proves ALL F factors of that sub-shape in one
		// process (shared CRS). partial[i][k] is derived in-prover, so NO buffer change.
		// + the big-field X<P/digit range (unchanged, big-field s=40).
		nbytes := len(hdr) + len(buf)
		F := L + nP
		const ctOut = 2
		// A rotation PERMUTES its output, so its shape carries the Galois element
		// (ks_meta[4]) — the public determinant of the automorphism the combine board
		// bakes in, and what keys its entry in the public-constants manifest.
		sh := mpShape{L: L, nP: nP, k: d, kChar: 'D'}
		if len(meta) >= 5 {
			sh.galEl, sh.hasGal = meta[4], true
		}
		// ModUp emits its true digit bound: it does NOT decompose, so its digits
		// are not bounded by the digit groups. Absent for every real key-switch,
		// whose digits are group-bounded and whose keys therefore do not change.
		var digitBound uint64
		if b := s.m[msKey("ks_digit_bound", 0)]; len(b) > 0 {
			digitBound = b[0]
		}
		for di := 0; di < d; di++ {
			shd := sh
			shd.digit, shd.hasDigit = di, true // the digit board's Bd depends on it
			if digitBound > 0 && !groupHoldsBound(Q, di, nP, L, digitBound) {
				shd.digitBound, shd.hasBound = digitBound, true
			}
			dp := vm.ksFactorPairs(Q, P, F, L, "MPKSD", shd)
			s.appendCtosManifest(name, nbytes, F, uint64(di), dp)
			// Pin this digit's evaluation-key slices. Keyed by the topology key, so
			// every rotation sharing this Galois element and shape lands on the same
			// net and the record is written once however many proofs read it.
			s.expectEvk("ks_", dp, di, ctOut, F, N)
		}
		// A BSGS rotation (baby or giant: meta carries the step / giant step / baby
		// index) hands its consumer the LAZY QP value -- BABYC below proves exactly
		// that -- and never uses the Q-basis result after the ÷P mod-down. Proving
		// the split combine for it anyway published that unused result as an `out`
		// no proof consumes: an endpoint the client can never pin, at every factor of
		// every rotation. Only the key-switches whose Q-basis result IS consumed (the
		// real/imag conjugation, ModUp's sparse->dense switch) keep the combine.
		bsgs := len(meta) >= 9
		if !bsgs {
			for k := 0; k < ctOut; k++ {
				// _K<k>: the component, which is the artifact's `part` -- the two
				// combine boards share one crs_id and were otherwise one file.
				s.appendCtosManifest(name, nbytes, F, uint64(k),
					withTopoToken(vm.ksFactorPairs(Q, P, F, L, "MPKSC", sh),
						fmt.Sprintf("_K%d", k)))
			}
		}
		vm.appendRangeLines(s, name, nbytes, F, L, nP, d, Q, digitBound, !bsgs)
		// EVERY BSGS ROTATION -- baby (meta[6] == -1) and giant alike -- also proves
		// its QP-BASIS result, which is what the BSGS actually consumes.
		//
		// The existing MPKS lines already prove this key-switch -- but they publish
		// the value AFTER the ÷P mod-down and in the Q basis, while a hoisted baby
		// rotation hands the inner sum gamma(KS_lazy(c1) + P*c0) in QP, before any
		// mod-down. Same computation, different published quantity, which is why
		// ~3438 inner-sum operands resolved to no producing proof even though their
		// producer was proved. BABYC publishes the quantity that is consumed: sum the
		// digit partials this buffer already carries, add P*c0 on component 0, and
		// let the automorphism ride on the out port.
		if len(meta) >= 7 {
			giant := len(meta) >= 9 && int(int64(meta[6])) >= 0
			for k := 0; k < ctOut; k++ {
				shb := sh
				shb.kChar, shb.k = 'D', d
				// BABY: out = gamma(SUM partial + P*c0), published through the rotation,
				// so the key names its Galois element for the verifier (_G, not a key
				// determinant). GIANT: out = SUM partial + tmp0 over QP, UNROTATED (the
				// accumulate applies the rotation), component 0 with a unit c_in on every
				// factor (_A1) -- a different R1CS from the baby form.
				var tok string
				switch {
				case giant && k == 0:
					tok = "_A1"
				case !giant && len(meta) >= 5:
					tok = fmt.Sprintf("_G%d", meta[4])
				}
				var bp []string
				for fi := 0; fi < F; fi++ {
					var prime uint64
					if fi < L && fi < len(Q) {
						prime = Q[fi]
					} else if fi-L < len(P) {
						prime = P[fi-L]
					} else {
						continue
					}
					if slot, ok := vm.primeToSlot[prime]; ok {
						bp = append(bp, fmt.Sprintf("%d", fi),
							fmt.Sprintf("BABYC_L%d_P%d_D%d_C%d%s_LIMB_%d_%s", L, nP, d, k, tok, fi, slot))
					}
				}
				s.appendCtosManifest(name, nbytes, F, uint64(k), bp)
			}
			// BABYC's OUTPUT is the QP-basis rotated value the BSGS reads. WHERE that
			// value is captured differs by rotation kind, and neither is available at
			// this point in the walk, so both are recorded and registered afterwards:
			//
			//   baby  (gs == -1)  bm_result, written by captureBabyResult AFTER this
			//                     key-switch capture. Kept, not streamed, for exactly
			//                     this post-hoc pass.
			//   giant (gs >= 0)   ltg<pfx>_cqp, the accumulate's operand -- captured
			//                     only there, which is why 264 of them resolved to no
			//                     producing proof despite the rotation being proved.
			if len(meta) >= 9 {
				sub := s.noteSubOp(name)
				pfxFlag, step, gs := int(meta[7]), int(meta[5]), int(int64(meta[6]))
				if gs < 0 {
					if s.babySubOp == nil {
						s.babySubOp = map[int]int{}
					}
					s.babySubOp[rtBabyKey(pfxFlag, step, int(int64(meta[8])))] = sub
				} else {
					if s.giantSubOp == nil {
						s.giantSubOp = map[[3]int]int{}
					}
					s.giantSubOp[[3]int{pfxFlag, step, gs}] = sub
				}
			}
		}
		// This rotation's RESULT, and the ciphertext it consumed.
		sub := s.noteSubOp(name)
		regAsk("key-switch operand (ks_c_in)", s.m[msKey("ks_c_in", 0)], "ks_c_in")
		if bsgs {
			// The only c_in reader left is the BABYC component-0 board: the baby form
			// reads c0 over the Q factors, the giant form tmp0 over every factor (its
			// P half from the c_inP trailer). The result is registered on the `qp`
			// family by registerBabyProducers once the BSGS has been captured.
			cinLimbs := L
			if len(meta) >= 9 && int(int64(meta[6])) >= 0 {
				cinLimbs = L + nP
			}
			s.edgeConsumeComps(Q[0], sub, 0, cinLimbs, "ks_c_in", []int{0}, "ks_c_in", L, nil)
		} else {
			// The Q-basis result the combine publishes is what the conjugation's add
			// and ModUp's fold-back read.
			s.edgeProduce(Q[0], sub, edgeRef{region: "ks_result", ctSize: 2, stride: L})
			// Per component: c_in is (c0, 0) for a rotation and all-zero for ModUp's
			// hoisted switch; a zero component is pinned as the structural constant it
			// is (flushZeroPins), a nonzero one binds to its producer.
			s.edgeConsume(Q[0], sub, 0, L, edgeRef{region: "ks_c_in", ctSize: 2, stride: L})
		}
		// ...and the polynomial this key-switch DECOMPOSES, which c_in is not. Without
		// it the digits are bound only to their own bits and to each other.
		s.edgeConsumeSwitched("ks_", sub, N, L, nP, d, Q[0])
	}
	s.ksCount++
	s.clearPrefix("ks_")
}

// flushKS1 drains the SINGLE-special-prime key-switch ("ks1_*") — ModUp's
// dense->sparse encapsulation switch — into a vfhe::layout_relin buffer,
// self-checks it, dumps it and declares its edges.
//
// WHY IT EXISTS. The encapsulation key is generated at one Q prime and one P prime
// (bootstrapping/keys.go), so the multi-P traced gadget product rejected it and the
// switch fell back to the untraced production call: it changed the ciphertext with
// no board and no trace, and ModUp's INTT operand became a value nothing produced.
// This is the same key-switch shape the circuit's own relins use, so it needs no
// new gadget -- only the map->buffer assembly the streaming capture has to do for
// every family (relinSink does it inline for the vm.go-driven captures; the sink
// here collects into a map, so the same mapping is applied on the flush).
//
// The board is a RELIN, not a ROTATE: an ApplyEvaluationKey does not permute, so
// the output automorphism is the identity and no Galois element enters the key.
// meta = [N, L].
func (vm *VM) flushKS1(s *modupSink, meta []uint64) {
	if len(meta) < 2 {
		s.clearPrefix("ks1_")
		return
	}
	N, L := int(meta[0]), int(meta[1])
	bp := vm.btpEval.BootstrappingParameters
	Q, P := bp.Q(), bp.P()
	if L < 1 || L > len(Q) || len(P) < 1 {
		s.clearPrefix("ks1_")
		return
	}
	g := layoutRelin(N, L)
	rc := vm.relinConstsMultiPRings(bp.RingQ().AtLevel(L-1), bp.RingP(), L, 1)

	// SELF-DESCRIBING relin layout: the standard bootstrap header
	// [N, L, nP, d, Q[L], P[nP]], then the relin regions, then the per-digit primes
	// the prover binds the centered mod-up against. No automorphism index -- that
	// trailer belongs to the rotate form, and this board does not permute.
	//
	// The header is what makes this board provable AT ALL. The circuit families size
	// their board from the catalog's compiled ring degree; a bootstrap runs at the FHE
	// parameters' N (2^15 against a 2^13 catalog, here). Dumped headerless under a
	// "RELIN_*" key, this buffer was read at the wrong offsets with the wrong twiddle
	// -- an unsatisfiable R1CS, not a near miss. The digit-prime trailer is kept
	// alongside the header's Q[] because prove_relin reads the centering wrap from
	// there for every key-switch, single-P or not.
	const nP, d = 1, 1 // one special prime, one decomposition group
	hdrBytes := (4 + L + nP) * 8
	buf := make([]byte, hdrBytes+g.relinBytes+L*8)
	hw := []uint64{uint64(N), uint64(L), nP, d}
	hw = append(hw, Q[:L]...)
	hw = append(hw, P[0])
	for i, v := range hw {
		binary.LittleEndian.PutUint64(buf[i*8:], v)
	}
	for J := 0; J < L; J++ {
		binary.LittleEndian.PutUint64(buf[hdrBytes+g.relinBytes+J*8:], Q[J])
	}
	// Region offsets are layout-relative; the header sits in front of all of them.
	put := func(off int, v []uint64) {
		if v == nil {
			return
		}
		for k := 0; k < N && k < len(v); k++ {
			binary.LittleEndian.PutUint64(buf[hdrBytes+off+k*8:], v[k])
		}
	}
	// The same region -> offset mapping relinSink applies as the regions arrive;
	// here they are read back out of the sink's map instead.
	cp := func(region string, off, n int) {
		for i := 0; i < n; i++ {
			put(off+i*N*8, s.m[msKey("ks1_"+region, i)])
		}
	}
	cpStage := func(region string, off, n int) {
		for i := 0; i < n; i++ {
			for st := 0; st < g.stages; st++ {
				put(off+(i*g.stages+st)*N*8, s.m[stageKey("ks1_"+region, i, st)])
			}
		}
	}
	cp("target", g.targetOff, L)
	cp("c_in", g.cInOff, g.ctOut*L)
	cp("modup_coeff", g.modupCoeffOff, g.F*L)
	cpStage("modup_ntt", g.modupNttOff, g.F*L)
	cp("evk", g.evkOff, L*g.ctOut*g.F)
	cp("prod", g.prodOff, g.ctOut*g.F)
	cpStage("md_intt", g.mdInttOff, g.ctOut*g.S)
	cp("md_advice", g.mdAdviceOff, g.ctOut*g.S)
	cp("md_divround", g.mdDivroundOff, g.ctOut*L)
	cpStage("md_ntt", g.mdNttOff, g.ctOut*L)
	cp("ks", g.ksOff, g.ctOut*L)
	cp("result", g.resultOff, g.ctOut*L)

	// The self-check is the real test of the assembly above: it recomputes the MAC,
	// the c_P roundtrip and the mod-down FROM THE BUFFER, so a wrong offset shows up
	// here rather than as an unsatisfied R1CS much later.
	vm.selfCheckRelinAt(buf, L, rc, hdrBytes)
	s.ks1Count++

	if s.ksDir != "" {
		name := fmt.Sprintf("btp_ks1_%05d.bin", s.ks1Count)
		s.writeDump(name, buf)
		s.setupMpShape("ks1", hw)
		// This flush runs at ModUp's head, BEFORE any rotation, so nothing else has
		// forced the catalog map yet -- reading it raw here found a nil map, every
		// prime missed, and the manifest line was dropped while the edges below were
		// still declared: a hand-off reported bound with no board behind it.
		vm.ensurePrimeToSlot()
		var pairs []string
		for fi := 0; fi < g.F; fi++ {
			prime := P[0]
			if fi < L {
				prime = Q[fi]
			}
			if slot, ok := vm.primeToSlot[prime]; ok {
				// KS1, not RELIN: same circuit, but N is part of this board's identity
				// (psi is the 2N-th root), so it must be part of the crs_id or one key
				// would be minted for two different constraint systems.
				pairs = append(pairs, fmt.Sprintf("%d", fi),
					fmt.Sprintf("KS1_L%d_P%d_D%d_N%d_LIMB_%d_%s",
						L, nP, d, N, fi, slot))
			}
		}
		// mod_count is the FACTOR count (L Q-primes + the special prime), not the
		// Q-limb count: the dispatch drops any line whose limb_index >= mod_count, so
		// passing L silently discarded the P factor -- half the key-switch, reported as
		// a skip rather than a gap. The Q-limb count the board needs comes from the
		// header, exactly as it does for the multi-P key-switch.
		s.appendCtosManifest(name, len(buf), g.F, 0, pairs)
		sub := s.noteSubOp(name)
		// The board's operand in0 is the WHOLE ciphertext entering the switch: in0.0
		// is c0 (the additive input, ks1_c_in comp 0) and in0.1 is c1, the polynomial
		// it switches (ks1_target) -- both ScaleDown's output. Its c_in comp 1 is a
		// structural zero too, but that one is an ADVICE wire the board constrains to
		// zero itself (cin.1 == 0 in the relin board's permutation block), not a port.
		s.edgeConsumeOne(Q[0], sub, 0, 0, L, "ks1_c_in", 0, "ks1_c_in", L, nil)
		s.edgeConsumeOne(Q[0], sub, 0, 1, L, "ks1_target", 0, "ks1_c_in", L, nil)
		s.edgeProduce(Q[0], sub, edgeRef{region: "ks1_result", ctSize: 2, stride: L})
		// THE ENCAPSULATION KEY. KS1 reads EvkDenseToSparse out of its statement
		// (PortClass::Global `evk[<crs_id>].<J>.<k>`), and nothing pinned it: a server
		// could switch to a sparse key of its choosing. Pinned here from the probe's
		// capture, which runs under the client's PUBLISHED bootstrapping keys.
		s.expectKS1Evk(pairs, L, g.F, g.ctOut, N)
	}
	s.clearPrefix("ks1_")
}

// flushRelinMultiP drains a double-angle (EvalMod) relinearization's "rl_*" regions
// — the SAME multi-P key-switch shape as a rotation, but with an identity output
// permutation — into a layout_relin_multip buffer, self-checks it against the
// bootstrap rings (selfCheckRotateMultiPRC with the identity index ⇒ result==c_in+ks),
// optionally dumps it (+ MPKS manifest lines for offline prove_relin_multip), then
// clears the "rl_*" keys. meta = [N,L,nP,d].
func (vm *VM) flushRelinMultiP(s *modupSink, meta []uint64) {
	if len(meta) < 4 {
		s.clearPrefix("rl_")
		return
	}
	if s.ksMax > 0 && s.rlCount >= s.ksMax {
		s.clearPrefix("rl_")
		return
	}
	N, L, nP, d := int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
	buf := vm.assembleKSBuffer(s, "rl_", N, L, nP, d)
	// The relin flavour of the same measurement: same board, no Galois element, so
	// this is the run that says whether the decomposed component index differs.
	vm.ksPortMapProbe(s, "rl_", meta, N, L, nP, d)

	bp := vm.btpEval.BootstrappingParameters
	rc := vm.relinConstsMultiPRings(bp.RingQ(), bp.RingP(), L, nP)
	saved := vm.lastSelfCheckOK
	vm.selfCheckRotateMultiPRC(buf, L, nP, d, rc) // identity index ⇒ result==c_in+ks
	ok := vm.lastSelfCheckOK
	vm.lastSelfCheckOK = saved
	if ok {
		s.rlPass++
	} else {
		s.rlFail++
		fmt.Fprintf(os.Stderr, "[evalmod-trace] relin %d self-check FAILED (L=%d nP=%d d=%d)\n",
			s.rlCount, L, nP, d)
	}

	// op-to-op binding: the relin's output is the square's size-2 logical result (e.g.
	// double-angle stA / a poly-eval power X^n) — store it so consumers bind to it.
	opid := s.emOpId
	s.emOpId++
	s.edgeStore(bp.Q()[0], opid, edgeRef{"rl_result", 2, L})

	if s.ksDir != "" {
		hdr := make([]byte, (4+L+nP)*8)
		put := func(i int, v uint64) { binary.LittleEndian.PutUint64(hdr[i*8:], v) }
		put(0, uint64(N))
		put(1, uint64(L))
		put(2, uint64(nP))
		put(3, uint64(d))
		Q, P := bp.Q(), bp.P()
		for i := 0; i < L; i++ {
			put(4+i, Q[i])
		}
		for v := 0; v < nP; v++ {
			put(4+L+v, P[v])
		}
		name := fmt.Sprintf("evalmod_rl_%05d.bin", s.rlCount)
		s.writeDump(name, append(hdr, buf...))
		{
			hw := []uint64{uint64(N), uint64(L), uint64(nP), uint64(d)}
			hw = append(hw, Q[:L]...)
			hw = append(hw, P[:nP]...)
			s.setupMpShape("mpks", hw)
			s.setupMpRotIdx(L, nP, d, N, 0, false, nil) // a relin does not permute
		}
		// Manifest — same split key-switch as flushKS (MPKSD digit / MPKSC combine /
		// the MPRANGEX+MPRANGED closers), proved by prove_relin_multip over the
		// identity-permuted buffer.
		// No Galois element: a relin does NOT permute, so its shape omits the _G
		// token and its idx manifest entry is the identity — distinct from any
		// rotation's entry of the same (L, nP, d).
		nbytes := len(hdr) + len(buf)
		F := L + nP
		const ctOut = 2
		sh := mpShape{L: L, nP: nP, k: d, kChar: 'D'}
		for di := 0; di < d; di++ {
			shd := sh
			shd.digit, shd.hasDigit = di, true // the digit board's Bd depends on it
			dp := vm.ksFactorPairs(Q, P, F, L, "MPKSD", shd)
			s.appendCtosManifest(name, nbytes, F, uint64(di), dp)
			// The relinearization key's slices, pinned exactly as a rotation's.
			s.expectEvk("rl_", dp, di, ctOut, F, N)
		}
		// The polynomial this relin decomposes (c2), declared as its operand for the
		// same reason a rotation's is: the digits are otherwise pinned only to their
		// own shared bits.
		s.edgeConsumeSwitched("rl_", s.noteSubOp(name), N, L, nP, d, Q[0])
		// The relin's RESULT. It is what the EvalMod double-angle and poly-eval read
		// next -- 36 linear-op operands and 6 rescale operands resolve to it -- and it
		// was the one key-switch output never registered, so all of those looked like
		// values no proof produced.
		{
			sub := s.noteSubOp(name)
			s.edgeProduce(Q[0], sub, edgeRef{region: "rl_result", ctSize: 2, stride: L})
			s.edgeConsume(Q[0], sub, 0, L, edgeRef{region: "rl_c_in", ctSize: 2, stride: L})
		}
		for k := 0; k < ctOut; k++ {
			s.appendCtosManifest(name, nbytes, F, uint64(k),
				withTopoToken(vm.ksFactorPairs(Q, P, F, L, "MPKSC", sh),
					fmt.Sprintf("_K%d", k)))
		}
		vm.appendRangeLines(s, name, nbytes, F, L, nP, d, Q, 0, true)
	}
	s.rlCount++
	s.clearPrefix("rl_")
}

// ---- ÷P mod-down (inner-sum / accumulate base reduction) ----

type modDownLayout struct {
	prodOff, adviceOff, divroundOff, nttOff, ksOff, prodPOff, total, stages int
}

// layoutModDownP lays out one standalone multi-P ÷P mod-down (nComp components):
//
//	prod [comp][limb]   advice [comp][Pv]   divround [comp][limb]
//	ntt  [comp][limb][stage]                ks (output) [comp][limb]
//	prodP [comp][Pv]    (the P-basis half of the input, NTT form; appended so every
//	                    earlier offset is unchanged -- mirrors TraceLayout.h)
func layoutModDownP(N, L, nP, nComp int) modDownLayout {
	bpl := N * 8
	stages := bits.TrailingZeros(uint(N))
	var g modDownLayout
	g.stages = stages
	off := 0
	g.prodOff = off
	off += nComp * L * bpl
	g.adviceOff = off
	off += nComp * nP * bpl
	g.divroundOff = off
	off += nComp * L * bpl
	g.nttOff = off
	off += nComp * L * stages * bpl
	g.ksOff = off
	off += nComp * L * bpl
	g.prodPOff = off
	off += nComp * nP * bpl
	g.total = off
	return g
}

// flushModDown drains a ÷P mod-down ("mdp_*" regions, meta = [N,L,nP,nComp]) into a
// modDownLayout buffer, self-checks the mod-down relation against the bootstrap
// chain, and dumps it. These are the inner-sum tmp1 ÷P and the final accumulate ÷P
// that bridge the BSGS QP-domain proofs to the Q-domain ones.
func (vm *VM) flushModDown(s *modupSink, meta []uint64) {
	if len(meta) < 4 {
		s.clearPrefix("mdp_")
		return
	}
	if s.ksMax > 0 && s.mdCount >= s.ksMax {
		s.clearPrefix("mdp_")
		return
	}
	N, L, nP, nComp := int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3])
	g := layoutModDownP(N, L, nP, nComp)
	buf := make([]byte, g.total)
	put := func(off int, v []uint64) {
		for k := 0; k < N && k < len(v); k++ {
			binary.LittleEndian.PutUint64(buf[off+k*8:], v[k])
		}
	}
	for comp := 0; comp < nComp; comp++ {
		for i := 0; i < L; i++ {
			if v := s.m[msKey("mdp_prod", comp*L+i)]; v != nil {
				put(g.prodOff+(comp*L+i)*N*8, v)
			}
			if v := s.m[msKey("mdp_md_divround", comp*L+i)]; v != nil {
				put(g.divroundOff+(comp*L+i)*N*8, v)
			}
			if v := s.m[msKey("mdp_ks", comp*L+i)]; v != nil {
				put(g.ksOff+(comp*L+i)*N*8, v)
			}
			for st := 0; st < g.stages; st++ {
				if v := s.m[stageKey("mdp_md_ntt", comp*L+i, st)]; v != nil {
					put(g.nttOff+((comp*L+i)*g.stages+st)*N*8, v)
				}
			}
		}
		for v := 0; v < nP; v++ {
			if x := s.m[msKey("mdp_md_advice", comp*nP+v)]; x != nil {
				put(g.adviceOff+(comp*nP+v)*N*8, x)
			}
			// Canonical: the engine may hand the P-basis accumulator over lazily
			// reduced, and the producer's proof publishes canonical residues.
			if x := s.m[msKey("mdp_prodP", comp*nP+v)]; x != nil {
				Pv := vm.btpEval.BootstrappingParameters.P()[v]
				c := make([]uint64, len(x))
				for k := range x {
					c[k] = x[k] % Pv
				}
				put(g.prodPOff+(comp*nP+v)*N*8, c)
			}
		}
	}

	bp := vm.btpEval.BootstrappingParameters
	rc := vm.relinConstsMultiPRings(bp.RingQ(), bp.RingP(), L, nP)
	if vm.selfCheckModDownP(buf, g, N, L, nP, nComp, rc) {
		s.mdPass++
	} else {
		s.mdFail++
		fmt.Fprintf(os.Stderr, "[ctos-trace] mod-down %d self-check FAILED (L=%d nP=%d nComp=%d)\n",
			s.mdCount, L, nP, nComp)
	}

	// OP-TO-OP CHAINING: bind this ÷P mod-down's PUBLIC input (prod) to the PUBLIC
	// output of the op that produced it — the lineartransform inner sum (kind 0,
	// per giant-step) or the giant-accumulate (kind 1). Both are the proofs' public
	// inputs, so matching their canonical residues binds the in-process inner-sum /
	// accumulate proofs to the dump-based mod-down proof (the op-to-op edge).
	if len(meta) >= 8 {
		kind, step, gs, pfxFlag := int(meta[4]), int(meta[5]), int(meta[6]), int(meta[7])
		pfx := "c2s"
		if pfxFlag == 1 {
			pfx = "s2c"
		}
		Q := bp.Q()
		prod := func(comp, i int) []uint64 {
			v := make([]uint64, N)
			o := g.prodOff + (comp*L+i)*N*8
			for k := 0; k < N; k++ {
				v[k] = binary.LittleEndian.Uint64(buf[o+k*8:])
			}
			return v
		}
		// producer region: inner-sum out_c1 (kind 0) or accumulate cout_comp (kind 1).
		producer := func(comp, i int) []uint64 {
			if kind == 0 {
				return s.m[msKey("lt"+pfx+"_out", rtLtOutBase(step, gs, 1)*rtLtMaxLimb+i)]
			}
			return s.m[msKey("ltg"+pfx+"_cout", rtLtgCoutBase(step, comp)*rtLtMaxLimb+i)]
		}
		bad, edges := 0, 0
		for comp := 0; comp < nComp; comp++ {
			for i := 0; i < L && i < len(Q); i++ {
				p := prod(comp, i)
				src := producer(comp, i)
				if src == nil {
					continue // producer op not captured (e.g. selfcheck scope) — skip
				}
				edges++
				for x := 0; x < N; x++ {
					if p[x]%Q[i] != src[x]%Q[i] { // canonical residues (prod may be lazy)
						bad++
					}
				}
			}
		}
		if edges > 0 {
			if bad == 0 {
				s.opMatch++
			} else {
				s.opMism++
				fmt.Fprintf(os.Stderr,
					"[ctos-trace] OP-TO-OP MISMATCH: mod-down %d input != producer output (kind=%d step=%d gs=%d, %d bad)\n",
					s.mdCount, kind, step, gs, bad)
			}
		}

		// Stash this ÷P's OUTPUT (the mod-down ks = matrix output / tmp1_Q in NTT,
		// canonical) for the CONSUMER op to chain to: kind 0 → the giant key-switch
		// (its in-group modup_ntt); kind 1 → the per-step rescale (its operand).
		ks := func(comp, i int) []uint64 {
			v := make([]uint64, N)
			o := g.ksOff + (comp*L+i)*N*8
			for k := 0; k < N; k++ {
				v[k] = binary.LittleEndian.Uint64(buf[o+k*8:]) % Q[i]
			}
			return v
		}
		if kind == 0 { // → giant KS input: one component (tmp1.c1), per limb.
			flat := make([]uint64, L*N)
			for i := 0; i < L && i < len(Q); i++ {
				copy(flat[i*N:(i+1)*N], ks(0, i))
			}
			s.edge[fmt.Sprintf("tmp1:%s:%d:%d", pfx, step, gs)] = flat
		} else { // → rescale operand: both components, per limb.
			flat := make([]uint64, nComp*L*N)
			for comp := 0; comp < nComp; comp++ {
				for i := 0; i < L && i < len(Q); i++ {
					copy(flat[(comp*L+i)*N:(comp*L+i+1)*N], ks(comp, i))
				}
			}
			s.edge[fmt.Sprintf("mout:%s:%d", pfx, step)] = flat
		}
	}

	if s.ksDir != "" {
		hdr := make([]byte, (4+L+nP)*8)
		ph := func(i int, v uint64) { binary.LittleEndian.PutUint64(hdr[i*8:], v) }
		ph(0, uint64(N))
		ph(1, uint64(L))
		ph(2, uint64(nP))
		ph(3, uint64(nComp))
		Q, P := bp.Q(), bp.P()
		for i := 0; i < L; i++ {
			ph(4+i, Q[i])
		}
		for v := 0; v < nP; v++ {
			ph(4+L+v, P[v])
		}
		name := fmt.Sprintf("ctos_md_%05d.bin", s.mdCount)
		s.writeDump(name, append(hdr, buf...))
		{
			hw := []uint64{uint64(N), uint64(L), uint64(nP), uint64(nComp)}
			hw = append(hw, Q[:L]...)
			hw = append(hw, P[:nP]...)
			s.setupMpShape("moddown", hw)
		}
		// Manifest: EVERY factor -- L Q factors AND the nP P factors -- plus the
		// big-field range. The ÷P output is Q-only, which is why this used to list
		// the Q factors alone; but the P factors are what tie X (the integer every Q
		// factor divides out) to the input: each proves advice = iNTT(prodP) with
		// prodP a boundary operand. With them missing, X was any number below P that
		// the range closer accepted. mod_count is the factor count, as for the
		// key-switch lines, so the prover does not skip limbs >= L. A mod-down has no
		// digits and no automorphism -- its shape count is the component count
		// (kChar 'C').
		sh := mpShape{L: L, nP: nP, k: nComp, kChar: 'C'}
		pairs := vm.multiPFactorPairs(Q, P, L+nP, L, "MDP", "MDRANGE", sh)
		s.appendCtosManifest(name, len(hdr)+len(buf), L+nP, 0, pairs)
		// DECLARED EDGES: the operand is whatever inner sum or accumulate produced
		// this product, and the result is what the giant key-switch or the rescale
		// reads next. Both regions are boundary ports of the mod-down board, so the
		// hand-off is expressible as a net -- unlike the hoisted key-switch's
		// QP-basis intermediate, which is nobody's port.
		{
			sub := s.noteSubOp(name)
			regAsk("mod-down operand (mdp_prod)", s.m[msKey("mdp_prod", 0)], "mdp_prod")
			// The operand over EVERY factor: the Q factors read mdp_prod, the P
			// factors its P half (in0.<c> at limb L+v), and the producing inner sum /
			// accumulate is one multi-limb board publishing both halves -- so one
			// edge of L+nP limbs binds it (component 1 of the inner sum for kind 0,
			// found by the per-component match).
			s.edgeConsumeComps(Q[0], sub, 0, L+nP, "mdp_prod", func() []int {
				idx := make([]int, nComp)
				for c := range idx {
					idx[c] = c * L
				}
				return idx
			}(), "mdp_prod", L, nil)
			s.edgeProduce(Q[0], sub, edgeRef{region: "mdp_ks", ctSize: nComp, stride: L})
		}
	}
	s.mdCount++
	s.clearPrefix("mdp_")
}

// selfCheckModDownP verifies the ÷P mod-down relation per component/limb:
//
//	ks_i == (prod_i − NTT(divround_i)) · P^-1 (mod q_i),  P = ∏ Pv.
//
// (The divround = centered CRT(advice) binding is the C++ prover's job; here the
// captured advice/divround/ks are checked self-consistent — the faithful capture.)
func (vm *VM) selfCheckModDownP(buf []byte, g modDownLayout, N, L, nP, nComp int, rc relinConsts) bool {
	get := func(off, idx int) []uint64 {
		v := make([]uint64, N)
		o := off + idx*N*8
		for k := 0; k < N; k++ {
			v[k] = binary.LittleEndian.Uint64(buf[o+k*8:])
		}
		return v
	}
	bad := 0
	for comp := 0; comp < nComp; comp++ {
		for i := 0; i < L; i++ {
			qi := rc.sub[i].q
			pmod := uint64(1)
			for v := 0; v < nP; v++ {
				pmod = mulModU(pmod, rc.sub[L+v].q%qi, qi)
			}
			invP := modInverse(pmod, qi)
			prod := get(g.prodOff, comp*L+i)
			divr := get(g.divroundOff, comp*L+i)
			ks := get(g.ksOff, comp*L+i)
			st := forwardNTTStages(divr, rc.sub[i])
			D := st[len(st)-1]
			for x := 0; x < N; x++ {
				if mulModU(subModU(prod[x], D[x], qi), invP, qi) != ks[x] {
					bad++
				}
			}
		}
	}
	return bad == 0
}

// flushRescale drains a per-step rescale ("rs_*" regions, meta = [N,inLimbs]) into
// a layout_rescale dump (the existing rescaleSink format) and clears the keys.
func (vm *VM) flushRescale(s *modupSink, meta []uint64) {
	if len(meta) < 2 {
		s.clearPrefix("rs_")
		return
	}
	if s.ksMax > 0 && s.rsCount >= s.ksMax {
		s.clearPrefix("rs_")
		return
	}
	N, inLimbs := int(meta[0]), int(meta[1])

	// ORIGIN TAG (ring.RsOrigin*): which of the four rescale sites this is. -1 for a
	// trace that predates the tag, where the old shape-based test stands in.
	origin := -1
	if len(meta) >= 5 {
		origin = int(meta[4])
	}
	// Gate the DFT-only binding on the ORIGIN, not on the meta length. Every site now
	// emits a 5-element meta, so `len(meta) >= 4` had stopped meaning "this is a DFT
	// step rescale" -- an EvalMod rescale would have taken this path with step 0 and
	// bound itself to the c2s matrix-0 output, which is a different value.
	isDFTStep := origin == rsOriginDFTStep || (origin < 0 && len(meta) >= 4)

	// OP-TO-OP (direct): bind the per-step rescale's INPUT (operand) to the final
	// accumulate ÷P that produced this matrix's output ("mout:pfx:step"). Both are
	// the matrix output in NTT — PUBLIC inputs of the rescale + mod-down proofs.
	if isDFTStep && len(meta) >= 4 {
		step, pfxFlag := int(meta[2]), int(meta[3])
		pfx := "c2s"
		if pfxFlag == 1 {
			pfx = "s2c"
		}
		if src := s.edge[fmt.Sprintf("mout:%s:%d", pfx, step)]; src != nil {
			Q := vm.btpEval.BootstrappingParameters.Q()
			L := inLimbs
			bad, edges := 0, 0
			for comp := 0; comp < 2; comp++ {
				for il := 0; il < inLimbs && il < len(Q); il++ {
					op := s.m[msKey("rs_operand", comp*inLimbs+il)]
					if op == nil || (comp*L+il+1)*N > len(src) {
						continue
					}
					edges++
					for x := 0; x < N; x++ {
						if op[x]%Q[il] != src[(comp*L+il)*N+x]%Q[il] {
							bad++
						}
					}
				}
			}
			if edges > 0 {
				if bad == 0 {
					s.opMatch++
				} else {
					s.opMism++
					fmt.Fprintf(os.Stderr,
						"[ctos-trace] OP-TO-OP MISMATCH: rescale operand != ÷P output (step=%d, %d bad)\n",
						step, bad)
				}
			}
		}
		// Stash the rescale OUTPUT (canonical) for the NEXT level's first matrix's
		// baby-rot / inner-sum to chain to ("rescaled:pfx:step").
		{
			step, pfxFlag := int(meta[2]), int(meta[3])
			pfx := "c2s"
			if pfxFlag == 1 {
				pfx = "s2c"
			}
			Q := vm.btpEval.BootstrappingParameters.Q()
			outLimbs := inLimbs - 1
			flat := make([]uint64, 2*outLimbs*N)
			for comp := 0; comp < 2; comp++ {
				for ol := 0; ol < outLimbs && ol < len(Q); ol++ {
					r := s.m[msKey("rs_result", comp*outLimbs+ol)]
					if r == nil {
						continue
					}
					for x := 0; x < N; x++ {
						flat[(comp*outLimbs+ol)*N+x] = r[x] % Q[ol]
					}
				}
			}
			s.edge[fmt.Sprintf("rescaled:%s:%d", pfx, step)] = flat
		}
	}

	if s.ksDir != "" {
		const ctSize = 2
		outLimbs := inLimbs - 1
		stages := bits.TrailingZeros(uint(N))
		g := layoutRescale(N, inLimbs, ctSize)
		buf := make([]byte, g.total)
		rs := &rescaleSink{buf: buf, N: N, stages: stages, L: g}
		cp := func(region string, idx int) {
			if v := s.m[msKey("rs_"+region, idx)]; v != nil {
				rs.Poly(region, idx, v)
			}
		}
		cpStage := func(region string, idx int) {
			for st := 0; st < stages; st++ {
				if v := s.m[stageKey("rs_"+region, idx, st)]; v != nil {
					rs.Stage(region, idx, st, v)
				}
			}
		}
		for comp := 0; comp < ctSize; comp++ {
			for il := 0; il < inLimbs; il++ {
				cp("operand", comp*inLimbs+il)
			}
			cpStage("intt", comp)
			cp("advice", comp)
			for ol := 0; ol < outLimbs; ol++ {
				cp("divround", comp*outLimbs+ol)
				cpStage("ntt", comp*outLimbs+ol)
				cp("result", comp*outLimbs+ol)
			}
		}
		name := fmt.Sprintf("ctos_rs_%05d.bin", s.rsCount)
		s.writeDump(name, buf)
		// Manifest: canonical rescale (NOT multi-P). Per OUTPUT limb (0..inLimbs-2,
		// the top prime is dropped); aux = the dropped prime Q[inLimbs-1].
		vm.ensurePrimeToSlot()
		Q := vm.btpEval.BootstrappingParameters.Q()
		var aux uint64
		if inLimbs-1 < len(Q) {
			aux = Q[inLimbs-1]
		}
		// The rescale board's RnsDigitBinding is exactly as wide as the DROPPED
		// prime (aux): it recomposes that prime's residue from u_bits bits, and
		// its wrap is a free Boolean, so the width alone bounds the integer
		// recomposed there. A key baked at the wrong width either cannot hold the
		// honest value (unsatisfiable -- what broke every ctos_rs_* on the
		// bootstrap chain, whose drops are 39/56/60-bit while the blueprint fixed
		// 32) or, if widened to cover the worst case, loosens that bound on every
		// narrower drop. So the width is part of the board's identity and rides in
		// the topology key; CrsPlan's crs_bootstrap_variant turns it into the
		// "_U<bits>" crs-id variant. It goes BEFORE _LIMB_ so every existing
		// slot parser (crs_field_slot_from_topology_key, slot_of_topology_key)
		// is unaffected.
		ub := 1
		if aux > 1 {
			ub = bits.Len64(aux - 1)
		}
		// _D<slot>: the dropped prime itself (CrsPlan.h rescale_drop_token). The
		// board now bakes q_last as its centering threshold and range bound, so two
		// drops of one width are different R1CS, and the token is the only
		// trace-free source of q_last for crs_only keygen.
		dtok := ""
		if dslot, ok := vm.primeToSlot[aux]; ok {
			dtok = "_D" + strings.ReplaceAll(dslot, "_", "x")
		}
		var pairs []string
		for li := 0; li < inLimbs-1 && li < len(Q); li++ {
			if slot, ok := vm.primeToSlot[Q[li]]; ok {
				pairs = append(pairs, fmt.Sprintf("%d", li),
					fmt.Sprintf("RESCALE_U%d%s_LIMB_%d_%s", ub, dtok, li, slot))
			}
		}
		s.appendCtosManifest(name, len(buf), inLimbs-1, aux, pairs)
		// DECLARED EDGES: the rescale consumes the mod-down's output and produces
		// the next level's operand. Both are boundary ports, so the hand-off is a
		// net. Note the OUTPUT commitment is taken over the surviving limbs -- a
		// rescale changes the value, so producer and consumer agree on the result,
		// not on the operand.
		{
			sub := s.noteSubOp(name)
			regAsk("rescale operand (rs_operand)", s.m[msKey("rs_operand", 0)], "rs_operand")
			s.edgeConsume(Q[0], sub, 0, inLimbs, edgeRef{region: "rs_operand", ctSize: ctSize, stride: inLimbs})
			// Remember WHERE this rescale came from, keyed by the operand's own
			// commitment, so an operand that resolves to no producing proof can name
			// its stage instead of being an anonymous "rescale somewhere".
			if fp, ok := s.c0Commit(edgeRef{region: "rs_operand", ctSize: ctSize, stride: inLimbs}, Q[0]); ok {
				if s.rsOrigin == nil {
					s.rsOrigin = map[uint64]int{}
				}
				s.rsOrigin[fp] = origin
			}
			s.edgeProduce(Q[0], sub, edgeRef{region: "rs_result", ctSize: ctSize, stride: outLimbs})
		}
	}
	// op-to-op binding for EvalMod rescales (meta len 2; CtS DFT rescales have len>=4 and
	// chain via the dedicated rescaled:/mout: edges above): operand binds to the const-add
	// / poly-eval output that produced it; the rescaled result feeds the next op.
	if len(meta) < 4 {
		q0 := vm.btpEval.BootstrappingParameters.Q()[0]
		opid := s.emOpId
		s.emOpId++
		s.edgeCheck(q0, edgeRef{"rs_operand", 2, inLimbs})
		s.edgeStore(q0, opid, edgeRef{"rs_result", 2, inLimbs - 1})
	}
	s.rsCount++
	s.clearPrefix("rs_")
}

// expectKS1Evk pins the `evk` Global ports of the KS1 boards (the relin-shaped
// single-special-prime key-switch at ModUp's head), one digest per (digit,
// component, factor), under the name ChainVerifier renders:
//
//	"g:" + evk_pad_split("evk[<crs_id>].<J>.<k>", mod_count) + "@" + <factor>
//
// The board is built to the maintenance blueprint's digit count (prove_relin pads
// Lq up to maintenance_cap_for(L)), so digits at and above L are zero padding and
// are pinned to the digest of the zero stream, exactly as the program's own
// key-switch evk expectations are (expectKeySwitchEvk). mod_count is the line's
// factor count F: evk_pad_split renames digits >= F to `evkpad`.
func (s *modupSink) expectKS1Evk(pairs []string, L, F, ctOut, N int) {
	if !s.wantExpect() || s.vm == nil {
		return
	}
	lqBp := int(maintenanceCapFor(uint32(L), s.vm.maintenanceCaps()))
	if lqBp < L {
		lqBp = L
	}
	zero := digestOf(pairsOf(nil, N))
	for j := 0; j+1 < len(pairs); j += 2 {
		fi, err := strconv.Atoi(pairs[j])
		if err != nil {
			continue
		}
		topo := pairs[j+1]
		slot := slotIdOf(topo)
		// crs_bootstrap_variant for KS1: "L<L>n<N>p<nP>".
		t := mpShapeTokensOf(topo)
		crsID := fmt.Sprintf("ks1__%s__L%dn%dp%d__g%d", slot, t.L, t.N, t.nP, crsGadgetVersion)
		for J := 0; J < lqBp; J++ {
			for k := 0; k < ctOut; k++ {
				net := evkNetName(crsID, J, k, fi, F)
				if J >= L {
					s.addExpect(net, zero)
					continue
				}
				v := s.m[msKey("ks1_evk", (J*ctOut+k)*F+fi)]
				if v == nil {
					fmt.Fprintf(os.Stderr, "[expect] KS1 %s: no key slice for digit %d "+
						"component %d at factor %d\n", topo, J, k, fi)
					continue
				}
				s.addExpect(net, digestOf(pairsOf(v, N)))
			}
		}
	}
}

// ks1Tokens are the shape tokens of a KS1 topology key ("KS1_L<L>_P<nP>_D<d>_N<N>").
type ks1Tokens struct{ L, nP, N int }

func mpShapeTokensOf(topo string) ks1Tokens {
	var t ks1Tokens
	head := topo
	if i := strings.Index(topo, "_LIMB_"); i >= 0 {
		head = topo[:i]
	}
	for _, f := range strings.Split(head, "_") {
		if len(f) < 2 {
			continue
		}
		v, err := strconv.Atoi(f[1:])
		if err != nil {
			continue
		}
		switch f[0] {
		case 'L':
			t.L = v
		case 'P':
			t.nP = v
		case 'N':
			t.N = v
		}
	}
	return t
}

// ---------------------------------------------------------------------------
// The multi-P shape constants, written by the SETUP probe
// ---------------------------------------------------------------------------
//
// crs_only keygen for the multi-P families builds each board from the topology
// key's shape tokens plus two public-constants entries it cannot derive from the
// key alone: the shape header (MpHeader: N, L, nP, k, Q[L], P[nP] -- the primes the
// board is built over) and, for a combine, the output automorphism (MpRotIdx, keyed
// by the Galois element; the identity for a relin-shaped switch and for a giant-step
// BSGS combine, which is published unrotated). Both are pure functions of the
// parameters and the schedule.
//
// They used to be written only from the PROVER's trace path, gated on
// HECATE_PUBCONST_WRITE being set on the capture -- a proving run choosing the
// constants its own keys are then built from. The plan probe is setup: it walks the
// same deterministic schedule from the parameters and the published keys, so it
// writes them here (into HECATE_PUBCONST_WRITE, which EmitBootstrapPlan points at
// the store), write-once, and the capture writes none.
func (s *modupSink) setupPubConst(key string, kind uint32, n int, data []uint64) {
	if !s.planOnly {
		return
	}
	wd := os.Getenv("HECATE_PUBCONST_WRITE")
	if wd == "" {
		return
	}
	if err := pubConstWriteOnce(wd, key, kind, 1, n, data); err != nil {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan] FATAL %v\n", err)
		s.pubconstBad = true
	}
}

// setupMpShape writes the MpHeader entry for (op, L, nP, k) from a header already
// laid out as [N, L, nP, k, Q[L], P[nP]].
func (s *modupSink) setupMpShape(op string, hdr []uint64) {
	if len(hdr) < 4 {
		return
	}
	L, nP, k := int(hdr[1]), int(hdr[2]), int(hdr[3])
	if len(hdr) < 4+L+nP {
		return
	}
	s.setupPubConst(pubConstShapeKey(op, L, nP, k, ""), pcMpHeader, 4+L+nP, hdr[:4+L+nP])
}

// setupMpRotIdx writes the MpRotIdx entry of a combine shape: `idx` (nil = the
// identity) under variant "g<gal>" (hasGal) or none.
func (s *modupSink) setupMpRotIdx(L, nP, k, N int, gal uint64, hasGal bool, idx []uint64) {
	data := make([]uint64, N)
	for j := range data {
		data[j] = uint64(j)
		if idx != nil && j < len(idx) {
			data[j] = idx[j] % uint64(N)
		}
	}
	variant := ""
	if hasGal {
		variant = fmt.Sprintf("g%d", gal)
	}
	s.setupPubConst(pubConstShapeKey("mpksidx", L, nP, k, variant), pcMpRotIdx, N, data)
}
