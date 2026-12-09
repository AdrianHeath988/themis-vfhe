package main

// Bootstrap proof gadgets + orchestrator.
//
// Five gadgets, one per bootstrap stage, each verifying that stage's CAPTURED
// trace (from the real engine) against its relation; proveBootstrap invokes all
// five over one captured trace and reports a whole-bootstrap verdict.
//
// Verification depth per stage matches the capture granularity:
//   - ScaleDown, ModUp : MATH-verified — the captured trace contains the full
//     per-coefficient relation (public-scalar multiply / centered CRT lift), so
//     the gadget checks the exact arithmetic over each prime.
//   - CoeffsToSlots, EvalMod, SlotsToCoeffs : IO-verified — the capture records
//     each step's operand/result ciphertexts (the fused lintrans-BSGS / poly-eval
//     internals are black-boxed), so the gadget checks every step's limbs are
//     present and consecutive same-level steps chain (operand[s+1]==result[s]).
//     A future deepening captures the internal op stream for full math proof.

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
)

// submitBootstrapProof writes one bootstrap proof buffer to a temp file and
// DISPATCHES it (async) to the shared per-GPU op-proof pool, instead of running
// vfhe_prove_tool synchronously inline on a single GPU. The pool load-balances the
// proof onto a free GPU, removes the temp file after proving, and tallies the
// verdict; the aggregate is reported when vm.opPool drains at end of run
// (vm.go: vm.opPool.wait()). This turns the previously-serial bootstrap proof set
// (one blocking exec at a time) into per-proof processes overlapped across all
// GPUs and with the rest of the bootstrap + FHE execution. submit() applies
// backpressure (the channel is one slot per GPU), so capture paces with proving and
// on-disk temp traces stay bounded. Returns false only if the buffer could not be
// staged (the proof is then skipped); a true return means "dispatched", not
// "verified" — the PASS/FAIL verdict arrives at the pool drain.
func (vm *VM) submitBootstrapProof(buf []byte, modCount int, auxStr string,
	limb int, topo, kind, namePat string) bool {
	tf, err := os.CreateTemp("", namePat)
	if err != nil {
		return false
	}
	if _, err := tf.Write(buf); err != nil {
		tf.Close()
		os.Remove(tf.Name())
		return false
	}
	tf.Close()
	// vfhe_prove_tool lattigo <trace> <bytes> <mod_count> <aux_prime> <limb> <topo> --op <n>
	//
	// --op is what places the proof in the PROGRAM. The prover is handed a trace
	// file, a limb and a topology key -- never an op index -- so without it
	// observe_ports drops every observation (a net keyed on the wrong owner is
	// worse than none) and the artifact is written unattributable. Every bootstrap
	// proof went out that way, which meant the whole composition check, the
	// cross-prime Shared nets and the endpoint pinning saw nothing at all from the
	// bootstrap. vm.opIndex is the bootstrap op currently executing.
	args := []string{"lattigo", tf.Name(), strconv.Itoa(len(buf)),
		strconv.Itoa(modCount), auxStr, strconv.Itoa(limb), topo,
		"--op", strconv.FormatUint(uint64(vm.opIndex), 10)}
	vm.ensureOpPool().submit(opJob{file: tf.Name(), args: args, kind: kind, op: limb})
	return true
}

// proveOrDump routes ONE bootstrap sub-proof through the SINGLE choke point every
// other family already uses: with a dump dir it becomes a manifest line (and a
// buffer, unless plan-only), otherwise it goes straight to the op pool.
//
// ScaleDown and ModUp used to call submitBootstrapProof directly, which is what
// made them the two exceptions, and the exception cost two things:
//
//   - A PLAN-ONLY probe was not plan-only for them. `planOnly` is honoured inside
//     writeDump, and these two never reached it, so a probe that exists to decide
//     what WILL be proved spawned L+1 real prover processes deciding it.
//   - They never appeared in the manifest, so the plan never declared them, and
//     `verify` -- which checks the artifact set against the plan in BOTH
//     directions -- reported their artifacts as `undeclared` and rejected an
//     otherwise honest run.
//
// Routing them here also gets them sub-op indices for free (bootstrapSubOp, keyed
// on the manifest line), which they had no way to obtain before: dispatched under
// the bootstrap's own op index, ScaleDown's per-limb proofs all published "out.0"
// at the same limb and collided on one chaining net.
func (vm *VM) proveOrDump(s *modupSink, name string, buf []byte, modCount int,
	aux uint64, limb int, topo, kind, namePat string) bool {
	if s.ksDir != "" {
		vm.dumpOfflineProof(s, name, buf, modCount, aux, limb, topo)
		return true
	}
	return vm.submitBootstrapProof(buf, modCount, strconv.FormatUint(aux, 10),
		limb, topo, kind, namePat)
}

// proveScaleDownSNARK routes the captured ScaleDown scale-up -- a multiply of the
// bootstrap's input by a PUBLIC integer, per limb -- through the plainop board, the
// scalar broadcast as its plaintext.
//
// ONE BUFFER, EVERY LIMB. It used to dump one single-limb buffer per limb, each its
// own sub-op dispatched at its own limb with mod_count 1, and to declare edges and
// pin nothing except for limb 0: every other limb's operand and result were
// endpoints nobody could pin (server-side intermediates), and its plaintext -- the
// scale-up itself -- was a public input no record fixed, so a server could scale by
// anything on every limb but q0. Now it is the ordinary multi-limb plainop layout
// (operand[ct][L] | pt[L] | result[ct][L], mod_count = L) with one line per limb, the
// same shape every EvalMod PMUL has; the edges are declared once for the whole
// ciphertext, and the plaintext is pinned from the SETUP probe's own scale-up, which
// runs at the program's bootstrap-input level and scale (EmitBootstrapPlan).
func (vm *VM) proveScaleDownSNARK(s *modupSink) {
	meta := s.m[msKey("scaledown_meta", 0)]
	scalar := s.m[msKey("scaledown_scalar", 0)]
	if meta == nil || scalar == nil {
		return
	}
	sdLevel, ctSize := int(meta[0]), int(meta[1])
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	N := 1 << vm.logN
	L := sdLevel + 1
	if L > len(Q) || L > len(scalar) {
		fmt.Fprintf(os.Stderr, "[bootstrap-prove] scaledown: %d limbs but %d primes / %d scalars; skipped\n",
			L, len(Q), len(scalar))
		return
	}
	bpp := N * 8
	buf := make([]byte, (2*ctSize+1)*L*bpp)
	put := func(poly int, v []uint64) {
		for k := 0; k < N && k < len(v); k++ {
			binary.LittleEndian.PutUint64(buf[poly*bpp+k*8:], v[k])
		}
	}
	pt := make([][]uint64, L)
	var pairs []string
	var limbs []int
	for l := 0; l < L; l++ {
		okData := true
		for k := 0; k < ctSize; k++ {
			op := s.m[msKey("scaledown_operand", k*L+l)]
			res := s.m[msKey("scaledown_result", k*L+l)]
			if op == nil || res == nil {
				okData = false
				break
			}
			put(k*L+l, op)
			put((ctSize+1)*L+k*L+l, res)
		}
		row := make([]uint64, N)
		for j := range row {
			row[j] = scalar[l] % Q[l]
		}
		pt[l] = row
		put(ctSize*L+l, row)
		slot, ok := vm.primeToSlot[Q[l]]
		if !ok || !okData {
			continue
		}
		pairs = append(pairs, fmt.Sprintf("%d", l), fmt.Sprintf("PMUL_LIMB_%d_%s", l, slot))
		limbs = append(limbs, l)
	}
	if len(pairs) == 0 {
		return
	}
	sdName := fmt.Sprintf("ctos_sd_%05d.bin", s.pfCount)
	n := vm.dumpOrSubmitLines(s, sdName, buf, L, 0, pairs, "scaledown", "vfhe_scaledown_*.bin")
	if s.ksDir != "" {
		sub := s.noteSubOp(sdName)
		// The scale-up's plaintext: a public constant of the bootstrap, pinned from
		// the setup probe's own walk.
		s.expectPlaintext(sub, limbs, pt, N)
		// Operand in, scaled result out, every limb. The operand is the bootstrap's
		// INPUT (the boundary's entry); the result is what the prime drops read.
		s.edgeConsume(Q[0], sub, 0, L,
			edgeRef{region: "scaledown_operand", ctSize: ctSize, stride: L})
		s.edgeProduce(Q[0], sub,
			edgeRef{region: "scaledown_result", ctSize: ctSize, stride: L})
	}
	fmt.Fprintf(os.Stderr,
		"[bootstrap-prove] scaledown SNARK: %d/%d limbs dispatched (one buffer %s)\n",
		n, L, sdName)
}

// limbSectionsMagic must match vfhe::kLimbSectionsMagic (TraceLayout.h).
const limbSectionsMagic = uint64(0x534345534232494C)

// writeLimbSections packs one op's per-limb board inputs into ONE buffer:
//
//	[magic][n_sections][section_bytes] then section(limb) at 24 + limb*section_bytes
//
// so every limb's board reads its own section and the op is ONE sub-op whose boards
// sit at their real factor limbs (see kLimbSectionsMagic). A nil section (a limb the
// op does not reach) is left zero-filled so the addressing stays one multiply.
func writeLimbSections(secs [][]byte, secBytes int) []byte {
	buf := make([]byte, 24+len(secs)*secBytes)
	binary.LittleEndian.PutUint64(buf[0:], limbSectionsMagic)
	binary.LittleEndian.PutUint64(buf[8:], uint64(len(secs)))
	binary.LittleEndian.PutUint64(buf[16:], uint64(secBytes))
	for i, sec := range secs {
		if sec != nil {
			copy(buf[24+i*secBytes:], sec)
		}
	}
	return buf
}

// dumpOrSubmitLines is dumpOfflineProof for a buffer that carries SEVERAL boards,
// one per (limb, topology) pair: under a dump dir it writes the buffer once and ONE
// manifest line naming every pair (so the buffer is one sub-op), and dispatches each
// pair unless plan-only; otherwise it submits each pair to the op pool inline.
// Returns the number of boards dispatched or planned.
func (vm *VM) dumpOrSubmitLines(s *modupSink, name string, buf []byte, modCount int,
	aux uint64, pairs []string, kind, namePat string) int {
	n := len(pairs) / 2
	if s.ksDir == "" {
		for j := 0; j+1 < len(pairs); j += 2 {
			limb, _ := strconv.Atoi(pairs[j])
			vm.submitBootstrapProof(buf, modCount, strconv.FormatUint(aux, 10), limb,
				pairs[j+1], kind, namePat)
		}
		return n
	}
	if !s.writeDump(name, buf) {
		return 0
	}
	s.appendCtosManifest(name, len(buf), modCount, aux, pairs)
	subOp := bootstrapSubOp(s.noteSubOp(name))
	s.pfCount++
	if s.planOnly {
		return n
	}
	fname := filepath.Join(s.ksDir, name)
	for j := 0; j+1 < len(pairs); j += 2 {
		limb, _ := strconv.Atoi(pairs[j])
		topo := pairs[j+1]
		if s.sched != nil {
			s.sched.submitBootstrap(fname, len(buf), modCount, aux, limb, subOp, topo)
		} else if s.pool != nil {
			s.pool.submit(proveJob{
				file: fname,
				name: name,
				args: []string{strconv.Itoa(len(buf)), strconv.Itoa(modCount),
					strconv.FormatUint(aux, 10), strconv.Itoa(limb), topo,
					"--op", strconv.Itoa(subOp)},
			})
		}
	}
	return n
}

// proofCap reads a per-family coverage cap. UNSET or 0 means NO cap.
//
// These used to default to 1: one ModUp lift, one inner sum, one accumulate, so a
// run finished quickly and proved a representative sample. That was the right
// default while the question was "does the prover work at all". It is the wrong
// one now that the verifier enforces the plan -- a planned key with no artifact
// counts as `missing` and REJECTs, so a capped run cannot produce an acceptable
// proof set no matter how honest it is. Defaulting to full coverage means the
// default run is the one that can pass; the env vars remain for quick checks,
// and a capped run is now visibly a partial run rather than a silently partial
// one.
func proofCap(name string) int {
	if v := envInt(name, 0); v > 0 {
		return v
	}
	return 1 << 30
}

// capNote describes a family's cap for the run log, so a partial run says so.
func capNote(name string) string {
	if v := envInt(name, 0); v > 0 {
		return fmt.Sprintf("CAPPED at %d/component-role by %s", v, name)
	}
	return "full coverage"
}

// proveModUpSNARK routes the captured ModUp centered-CRT-lift through the real
// lattice-zkSNARK prover (prove_modup), covering BOTH components and the full
// Q+P chain — the complete ModUp base extension:
//   - V[0] (comp 0): lift the q0 coeff a → each surviving Q prime q_i.
//   - V[1] (comp 1, the sparse-path operand feeding the hoisted key-switch):
//     lift → each Q prime AND each P prime.
//
// Per (component): one PRODUCING proof in F_q0 binds a to its bit-decomposition;
// one CONSUMING proof per target prime binds lift = centered(a) mod prime to the
// SAME shared bits, with the wrap = the captured centering sign (exact Lattigo
// >= / > threshold). Each proof is a ~2^21-domain big-int CRS (~6 min, no disk
// cache), so HECATE_MODUP_MAX caps consuming proofs per (component, role)
// (default 1 for a quick real-data check; set to levelQ for full coverage).
func (vm *VM) proveModUpSNARK(s *modupSink, levelQ, levelP int) {
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	q0 := Q[0]
	N := 1 << vm.logN
	bpp := N * 8
	q0slot, ok := vm.primeToSlot[q0]
	if !ok {
		fmt.Fprintf(os.Stderr, "[bootstrap-prove] modup SNARK: q0 not in catalog; skip\n")
		return
	}
	maxP := proofCap("HECATE_MODUP_MAX")
	stages := bits.TrailingZeros(uint(N)) // log2(N) NTT butterfly stages

	// fetchNTT pulls the per-stage forward-NTT snapshots (NTTLiftTraced) for one
	// lift (region "modup_ntt"/"modup_nttP" at index idx), in stage order.
	fetchNTT := func(region string, idx int) [][]uint64 {
		st := make([][]uint64, stages)
		for stg := 0; stg < stages; stg++ {
			st[stg] = s.m[stageKey(region, idx, stg)]
		}
		return st
	}

	// ONE BUFFER, ONE SUB-OP, FOR THE WHOLE MODUP.
	//
	// Every proof of one ModUp -- both components' producing boards in F_q0 and
	// every consuming board in F_{q_i} / F_{P_v} -- restates the same shared bits
	// of the lifted coefficient. A Shared net is "s<owner>:<port>", owned by the
	// sub-op, and the sub-op is keyed on the dump BUFFER. So when each proof was
	// its own buffer, every bits net had exactly one member: the cross-prime tie
	// that makes the lift a base extension at all was never checked, and relaxing
	// the check would accept any lift. Now the buffer is shared and each proof is
	// its own manifest LINE against it (lines run in parallel; the prover reads
	// the section its (component, limb) names):
	//
	//	[magic][nLimb] then 2*nLimb sections of layout_modup, comp-major:
	//	section(comp, limb) at 16 + (comp*nLimb + limb)*secBytes
	//
	// limb is the FACTOR index the lift lands in (Q: i, P: levelQ+1+v), which is
	// also the limb every proof now records -- so the consuming boards' `out.<comp>`
	// ports are the lifted ciphertext's limbs, and this sub-op is the PRODUCER the
	// key-switches that read the lifted ciphertext bind to. The producing boards sit
	// at limb 0 and publish NTT(a) there, which is the lifted ciphertext's limb 0.
	nLimb := (levelQ + 1) + (levelP + 1)
	secBytes := (3 + stages) * bpp
	const modupMagic = uint64(0x32505544_4F4D) // must match kModUpMultiMagic (TraceLayout.h)
	buf := make([]byte, 16+2*nLimb*secBytes)
	binary.LittleEndian.PutUint64(buf[0:], modupMagic)
	binary.LittleEndian.PutUint64(buf[8:], uint64(nLimb))
	muName := fmt.Sprintf("ctos_mu_%05d.bin", s.pfCount)
	type muLine struct {
		limb int
		aux  uint64
		topo string
	}
	var lines []muLine

	// place one {operand a, lift, sign, ntt[stages]} section (layout_modup). For
	// the producing proof, lift/sign/ntt are nil.
	place := func(comp, limb int, operand, lift, sign []uint64, ntt [][]uint64) {
		base := 16 + (comp*nLimb+limb)*secBytes
		for k := 0; k < N; k++ {
			binary.LittleEndian.PutUint64(buf[base+k*8:], operand[k])
			var lv, sv uint64
			if lift != nil {
				lv = lift[k]
			}
			if sign != nil {
				sv = sign[k]
			}
			binary.LittleEndian.PutUint64(buf[base+bpp+k*8:], lv)
			binary.LittleEndian.PutUint64(buf[base+2*bpp+k*8:], sv)
		}
		for stg := 0; stg < stages; stg++ {
			if ntt == nil || ntt[stg] == nil {
				continue
			}
			for k := 0; k < N; k++ {
				binary.LittleEndian.PutUint64(buf[base+(3+stg)*bpp+k*8:], ntt[stg][k])
			}
		}
	}

	total, passed := 0, 0
	tally := func(ok bool) {
		total++
		if ok {
			passed++
		}
	}

	// proveComp places one ModUp component's producing section + capped consuming
	// sections over the given (prime,slot,lift) targets. The component is part of
	// the topology key ("MODUP_C<comp>_..."): the prover CONSTRAINS the centering
	// decision, and V[0] (`a >= q0>>1`) and V[1] (strict `a > q0>>1`) bake different
	// comparison constants -- different R1CS, so they must not share a CRS key.
	proveComp := func(comp int, op, sign []uint64, qLiftIdx func(i int) int) {
		if op == nil {
			return
		}
		// PROD/CONS is explicit: the producing board (wrap 0) and the consuming
		// board (wrap q0 + the baked centering comparison) are different constraint
		// systems and therefore different CRS keys, and V[1] lifts into q0's own
		// field too -- so the side cannot be inferred from the prime.
		topo := func(side string, limb int, slot string) string {
			return fmt.Sprintf("MODUP_C%d_%s_LIMB_%d_%s", comp, side, limb, slot)
		}
		place(comp, 0, op, nil, nil, nil)
		lines = append(lines, muLine{0, q0, topo("PROD", 0, q0slot)})
		tally(true)
		// Q-chain consuming (lift + NTT-tie via modup_ntt stages)
		n := 0
		for i := 1; i <= levelQ && n < maxP; i++ {
			lift := s.m[msKey("modup_lift", qLiftIdx(i))]
			slot, ok := vm.primeToSlot[Q[i]]
			if lift == nil || !ok {
				continue
			}
			place(comp, i, op, lift, sign, fetchNTT("modup_ntt", qLiftIdx(i)))
			lines = append(lines, muLine{i, q0, topo("CONS", i, slot)})
			tally(true)
			n++
		}
		// P-chain consuming (V[1] only), at factor index levelQ+1+i.
		if comp == 1 {
			n = 0
			for i := 0; i <= levelP && n < maxP; i++ {
				lift := s.m[msKey("modup_liftP", i)]
				slot, ok := vm.primeToSlot[P[i]]
				if lift == nil || !ok {
					continue
				}
				li := levelQ + 1 + i
				place(comp, li, op, lift, sign, fetchNTT("modup_nttP", i))
				lines = append(lines, muLine{li, q0, topo("CONS", li, slot)})
				tally(true)
				n++
			}
		}
	}

	// V[0]: comp 0, Q lift index = i. V[1]: comp 1, Q lift index = (levelQ+1)+i.
	proveComp(0, s.m[msKey("modup_operand", 0)], s.m[msKey("modup_sign", 0)],
		func(i int) int { return i })
	proveComp(1, s.m[msKey("modup_operand", 1)], s.m[msKey("modup_sign", 1)],
		func(i int) int { return (levelQ + 1) + i })
	if len(lines) == 0 {
		return
	}

	if s.ksDir != "" {
		if !s.writeDump(muName, buf) {
			return
		}
		mf, err := os.OpenFile(filepath.Join(s.ksDir, "ctos_proofs.manifest"),
			os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err == nil {
			// mod_count = nLimb, as for the multi-factor key-switch lines: the
			// prover skips any limb >= mod_count, and these boards sit at their
			// factor limb (up to levelQ+1+levelP). It is not a shape determinant for
			// ModUp (crs_shape_depends_on_mod_count), so no key changes with it.
			for _, ln := range lines {
				fmt.Fprintf(mf, "%s %d %d %d %d %s\n", muName, len(buf), nLimb, ln.aux, ln.limb, ln.topo)
			}
			mf.Close()
		}
		sub := s.noteSubOp(muName)
		s.pfCount++
		// DECLARED EDGES.
		// Operand: the INTT's coefficient result, BOTH components -- the producing
		// boards publish in0.0 (a0) and in0.1 (a1). The commitment is component 0's
		// (c0Commit), which is what the INTT registered; each producing board's port
		// names its own component, so V[1]'s a1 lands on the INTT's out.1 net. (Each
		// V[1] proof used to fingerprint msKey(region, 0) -- component 0 -- as if it
		// were its own operand, and so bound to the wrong polynomial.)
		s.edgeConsume(q0, sub, 0, 1, edgeRef{region: "modup_operand", ctSize: 2, stride: 1})
		// Result: the lifted ciphertext, registered at the seq the INTT reserved for
		// it (see reserveModUpProducer), so the key-switches of CoeffsToSlots -- which
		// were flushed while the bootstrap streamed, long before this dump -- still
		// find it as the latest producer before them.
		s.claimModUpProducer(sub)
		if !s.planOnly {
			for _, ln := range lines {
				subOp := bootstrapSubOp(sub)
				fname := filepath.Join(s.ksDir, muName)
				if s.sched != nil {
					s.sched.submitBootstrap(fname, len(buf), nLimb, ln.aux, ln.limb, subOp, ln.topo)
				} else {
					s.pool.submit(proveJob{
						file: fname,
						name: muName,
						args: []string{strconv.Itoa(len(buf)), strconv.Itoa(nLimb),
							strconv.FormatUint(ln.aux, 10), strconv.Itoa(ln.limb), ln.topo,
							"--op", strconv.Itoa(subOp)},
					})
				}
			}
		}
	} else {
		for _, ln := range lines {
			vm.submitBootstrapProof(buf, nLimb, strconv.FormatUint(ln.aux, 10), ln.limb,
				ln.topo, "modup", "vfhe_modup_*.bin")
		}
	}

	fmt.Fprintf(os.Stderr, "[bootstrap-prove] modup SNARK: %d/%d proofs dispatched (V0+V1, Q+P; one shared buffer %s; %s; verdicts at pool drain)\n",
		passed, total, muName, capNote("HECATE_MODUP_MAX"))
}

// proveCoeffsToSlots is the UNIFIED CoeffsToSlots / SlotsToCoeffs proof: it
// fires the real lattice-zkSNARK over BOTH halves of one BSGS homomorphic linear
// transform and reports ONE verdict, replacing the previously-scattered
// per-subgadget self-checks + isolated inner-sum proof. The two SNARK halves
// together prove the full matrix-step arithmetic, chaining through the giant-step
// rotate inputs cQP_g:
//   - INNER accumulate  out = Σ_k w_k·in_k  (LinearTransform_gadget), proved over
//     the full QP basis the giant-step key-switch consumes (Q + P).
//   - GIANT-STEP accumulate  cout[m] = Σ_g cQP_g[idx_g[m]] (PermuteAccumulate_gadget),
//     the permuted sum that ties the inner sums into the step output (Q).
//
// The cQP_g ← KS(tmp1_g)+tmp0_g key-switch and the final ÷P mod-down reuse the
// existing rotate / rescale gadgets (taken as advice here; capture pending). The
// per-half HECATE_*_MAX caps still bound the proof volume. pfx selects the stage:
// "c2s" = CoeffsToSlots, "s2c" = SlotsToCoeffs (structurally the inverse DFT).
func (vm *VM) proveCoeffsToSlots(s *modupSink, pfx string) {
	vm.ensurePrimeToSlot()
	stage := "CoeffsToSlots"
	if pfx == "s2c" {
		stage = "SlotsToCoeffs"
	}
	// One buffer per inner sum (matrix step, giant step) and per accumulate (matrix
	// step), each holding every Q and P limb as its own section; one board per limb.
	lt := vm.proveLinTransSteps(s, pfx)
	pa := vm.provePermAccumSteps(s, pfx)
	fmt.Fprintf(os.Stderr,
		"[ctos-trace] %s(%s) %d inner-sum + %d accumulate boards (Q+P, one buffer per op)\n",
		stage, pfx, lt, pa)
}

// dumpOfflineProof writes a proof buffer to the dump dir as a persistent file and
// appends a line to ctos_proofs.manifest so it can be proven OFFLINE later, exactly
// as the inline path would have invoked the prover:
//
//	vfhe_prove_tool lattigo <file> <bytes> <mod_count> <aux> <limb> <topo>
//
// This lets the FHE op + capture run cheaply now and the (heavy) R1CS proving run
// later from the files — the same dump-then-prove model the KS/mod-down/rescale
// buffers already use.
func (vm *VM) dumpOfflineProof(s *modupSink, name string, buf []byte, modCount int, aux uint64, limb int, topo string) {
	fname := filepath.Join(s.ksDir, name)
	if !s.writeDump(name, buf) {
		return
	}
	mf, err := os.OpenFile(filepath.Join(s.ksDir, "ctos_proofs.manifest"),
		os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err == nil {
		fmt.Fprintf(mf, "%s %d %d %d %d %s\n", name, len(buf), modCount, aux, limb, topo)
		mf.Close()
	}
	// The sub-op index of the BUFFER just written (bootstrapSubOp). Taken here
	// rather than from vm.opIndex: vm.opIndex is the ckks.bootstrapc itself, one
	// index for the whole family, so every board of the same role and limb would
	// share a net and an honest run would report conflicts. Keyed on the buffer so
	// that boards of one logical op keep one index and their intra-op nets meet --
	// the same number vfhe_prove_all recovers by counting distinct names offline.
	subOp := bootstrapSubOp(s.noteSubOp(name))
	s.pfCount++
	// PLAN-ONLY writes the manifest line and NOT the buffer, so there is nothing on
	// disk to prove -- dispatching here hands the prover a path to a file that does
	// not exist. EmitBootstrapPlan already unsets HECATE_SCHED/HECATE_CTOS_STREAM so
	// both are nil on the probe path, but that makes correctness depend on the
	// caller's environment hygiene rather than on the mode itself; a plan-only run
	// with a scheduler already up would queue thousands of doomed jobs.
	if s.planOnly {
		return
	}

	// Streaming auto-verify: dispatch this freshly-written buffer for proving now,
	// instead of leaving it for an end-of-run batch. The manifest line above still
	// lands, so vfhe_prove_all / vfhe_crs_gen can also consume the same dir later.
	// HECATE_SCHED=1 -> the resident-key scheduler (server keeps each CRS loaded);
	// else the spawn-per-trace pool. Both are nil in plain dump mode (no-op).
	if s.sched != nil {
		// The scheduler's `op` parameter is the PROGRAM op index -- it is what the
		// scheduler attributes drained port observations to. It was being handed
		// s.pfCount, a running count of dumped proof buffers, so every bootstrap
		// proof claimed a different, fictional op and no two could ever share a net.
		s.sched.submitBootstrap(fname, len(buf), modCount, aux, limb, subOp, topo)
	} else {
		s.pool.submit(proveJob{
			file: fname,
			name: name,
			args: []string{strconv.Itoa(len(buf)), strconv.Itoa(modCount),
				strconv.FormatUint(aux, 10), strconv.Itoa(limb), topo,
				"--op", strconv.Itoa(subOp)},
		})
	}
}

// provePermAccumSteps proves every captured giant-step accumulate
// (PermuteAccumulate_gadget): cout_c[m] = SUM_g cqp_g_c[idx_g[m]] per matrix step, in
// EVERY factor of the QP basis -- the Q primes and, now, the P primes too.
//
// THE P HALF. The accumulate runs in QP: the final ÷P mod-down reads c_out's P limbs
// as the P side of its input, and the rotations feeding it are lazy QP values. It
// used to be proved over Q only, so the 40 final-accumulate mod-downs had a P-side
// operand (their X, the integer every Q limb divides out) with no producing proof
// -- the gap the coverage report counted as mdp_prodP_acc. The fork now captures
// cqp/cout's P limbs (ltg*_cqpP / ltg*_coutP, gmeta[2] = levelP) and each P prime
// gets its own board, at factor limb levelQ+1+v.
//
// ONE BUFFER per matrix step (writeLimbSections), one board per limb at its real
// factor limb, so the op is one sub-op whose `out` is the mod-down's operand at
// every factor and whose `in<g>` binds to the giant rotation's lazy `qp` output (or
// the j==0 inner sum) at every factor.
func (vm *VM) provePermAccumSteps(s *modupSink, pfx string) int {
	N := 1 << vm.logN
	bpp := N * 8
	const ctSize = 2
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	maxP := proofCap("HECATE_PERMACCUM_MAX")
	if s.ksDir != "" {
		maxP = 1 << 30
	}
	total := 0
	for step := 0; s.m[msKey("ltg"+pfx+"_gmeta", step)] != nil && step < maxP; step++ {
		gmeta := s.m[msKey("ltg"+pfx+"_gmeta", step)]
		nGS, level := int(gmeta[0]), int(gmeta[1])
		levelP := -1
		if len(gmeta) >= 3 {
			levelP = int(gmeta[2])
		}
		if nGS == 0 {
			continue
		}
		nQ, nPl := level+1, levelP+1
		nSec := nQ + nPl
		secBytes := (nGS*ctSize + nGS + ctSize) * bpp
		secs := make([][]byte, nSec)
		var pairs []string
		sk := pcPermAccumStepKey(pfx, step)
		aux := uint64(sk)<<16 | uint64(nGS)
		for f := 0; f < nSec; f++ {
			suffix, prime, l := "", uint64(0), f
			if f < nQ {
				if f >= len(Q) {
					continue
				}
				prime = Q[f]
			} else {
				suffix, l = "P", f-nQ
				if l >= len(P) {
					continue
				}
				prime = P[l]
			}
			slot, ok := vm.primeToSlot[prime]
			if !ok {
				continue
			}
			sec := make([]byte, secBytes)
			put := func(off int, v []uint64) {
				for m := 0; m < N && m < len(v); m++ {
					binary.LittleEndian.PutUint64(sec[off+m*8:], v[m])
				}
			}
			okData := true
			for gs := 0; gs < nGS; gs++ {
				for c := 0; c < ctSize; c++ {
					cqp := s.m[msKey("ltg"+pfx+"_cqp"+suffix, rtLtgCqpBase(step, gs, c)*rtLtMaxLimb+l)]
					if cqp == nil {
						okData = false
						continue
					}
					put((gs*ctSize+c)*bpp, cqp)
				}
				idx := s.m[msKey("ltg"+pfx+"_idx", step*rtLtMaxGS+gs)]
				if idx == nil {
					okData = false
					continue
				}
				put((nGS*ctSize+gs)*bpp, idx)
			}
			for c := 0; c < ctSize; c++ {
				cout := s.m[msKey("ltg"+pfx+"_cout"+suffix, rtLtgCoutBase(step, c)*rtLtMaxLimb+l)]
				if cout == nil {
					okData = false
					continue
				}
				put((nGS*ctSize+nGS+c)*bpp, cout)
			}
			if !okData {
				fmt.Fprintf(os.Stderr, "[bootstrap-prove] permaccum %s step %d factor %d: "+
					"capture incomplete, no board\n", pfx, step, f)
				continue
			}
			secs[f] = sec
			pairs = append(pairs, fmt.Sprintf("%d", f),
				fmt.Sprintf("PERMACC_STEP%d_N%d_LIMB_%d_%s", sk, nGS, f, slot))
		}
		if len(pairs) == 0 {
			continue
		}
		name := fmt.Sprintf("ctos_pa_%05d.bin", s.pfCount)
		total += vm.dumpOrSubmitLines(s, name, writeLimbSections(secs, secBytes), nSec,
			aux, pairs, "permaccum", "vfhe_pa_*.bin")
		if s.ksDir == "" {
			continue
		}
		// DECLARED EDGES. in<g> is giant step g's rotate input cQP_g -- the giant
		// rotation's lazy `qp` output, or for j == 0 the inner sum itself -- over every
		// factor; out is the accumulated step output the final ÷P mod-down reads, over
		// every factor.
		sub := s.noteSubOp(name)
		for g := 0; g < nGS; g++ {
			idx := make([]int, ctSize)
			for c := 0; c < ctSize; c++ {
				idx[c] = rtLtgCqpBase(step, g, c) * rtLtMaxLimb
			}
			s.edgeConsumeComps(Q[0], sub, g, nSec, "ltg"+pfx+"_cqp", idx,
				"ltg"+pfx+"_cqp", nQ, nil)
		}
		oidx := make([]int, ctSize)
		for c := 0; c < ctSize; c++ {
			oidx[c] = rtLtgCoutBase(step, c) * rtLtMaxLimb
		}
		s.edgeProduceAt(Q[0], sub, "ltg"+pfx+"_cout", oidx)
	}
	return total
}

type ltProveResult struct{ passed, total int }

// allZero reports whether a captured polynomial is identically zero. Used to
// recognise a STRUCTURAL zero operand -- see expectZeroOperand for why an observed
// zero is sound evidence of one. A nil (uncaptured) region is not a zero.
func allZero(v []uint64) bool {
	if v == nil {
		return false
	}
	for _, x := range v {
		if x != 0 {
			return false
		}
	}
	return true
}

// proveLinTransSteps proves every captured BSGS inner sum out = SUM_k w_k * in_k
// (LinearTransform_gadget), over the FULL QP basis of its giant step.
//
// ONE BUFFER per (matrix step, giant step) holding every Q and P limb as its own
// section (writeLimbSections), one board per limb at its real FACTOR limb (Q: l,
// P: levelQ+1+v). They used to be dumped one buffer per prime and dispatched at
// limb 0, so every prime's board was a separate sub-op filed at the wrong limb:
// the inner sum's operands never met the baby rotations that produce them, its
// result never met the key-switch / mod-down / accumulate that read it, and the
// ÷P mod-down's P factors needed a per-prime "@0" port to reach them at all.
//
// The diagonals are a public input of the board; each limb's set is pinned under
// that limb's topology key (expectLinTransDiagonals).
func (vm *VM) proveLinTransSteps(s *modupSink, pfx string) int {
	N := 1 << vm.logN
	bpp := N * 8
	const ctSize = 2
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	maxP := proofCap("HECATE_LINTRANS_MAX")
	if s.ksDir != "" {
		maxP = 1 << 30
	}
	total := 0
	emitted := 0
	for step := 0; s.m[msKey("lt"+pfx+"_meta", rtLtMetaIdx(step, 0))] != nil; step++ {
		for gs := 0; emitted < maxP; gs++ {
			meta := s.m[msKey("lt"+pfx+"_meta", rtLtMetaIdx(step, gs))]
			if meta == nil {
				break
			}
			K := int(meta[2])
			nQ := int(meta[0]) + 1
			nPl := 0
			if len(meta) >= 5 {
				nPl = int(meta[4]) + 1
			}
			nSec := nQ + nPl
			secBytes := (K*ctSize + K + ctSize) * bpp
			secs := make([][]byte, nSec)
			var pairs []string
			sk := pcLinTransStepKey(pfx, step, gs)
			aux := uint64(sk)<<16 | uint64(K)
			for f := 0; f < nSec; f++ {
				suffix, prime, l := "", uint64(0), f
				if f < nQ {
					if f >= len(Q) {
						continue
					}
					prime = Q[f]
				} else {
					suffix, l = "P", f-nQ
					if l >= len(P) {
						continue
					}
					prime = P[l]
				}
				slot, ok := vm.primeToSlot[prime]
				if !ok {
					continue
				}
				sec := make([]byte, secBytes)
				put := func(off int, v []uint64) {
					for m := 0; m < N && m < len(v); m++ {
						binary.LittleEndian.PutUint64(sec[off+m*8:], v[m])
					}
				}
				okData := true
				diags := make([][]uint64, K)
				for k := 0; k < K; k++ {
					for c := 0; c < ctSize; c++ {
						in := s.m[msKey("lt"+pfx+"_in"+suffix, rtLtInBase(step, gs, k, c)*rtLtMaxLimb+l)]
						if in == nil {
							okData = false
							continue
						}
						put((k*ctSize+c)*bpp, in)
					}
					w := s.m[msKey("lt"+pfx+"_w"+suffix, rtLtWBase(step, gs, k)*rtLtMaxLimb+l)]
					if w == nil {
						okData = false
						continue
					}
					diags[k] = w
					put((K*ctSize+k)*bpp, w)
				}
				for c := 0; c < ctSize; c++ {
					out := s.m[msKey("lt"+pfx+"_out"+suffix, rtLtOutBase(step, gs, c)*rtLtMaxLimb+l)]
					if out == nil {
						okData = false
						continue
					}
					put((K*ctSize+K+c)*bpp, out)
				}
				if !okData {
					fmt.Fprintf(os.Stderr, "[bootstrap-prove] lintrans %s step %d gs %d "+
						"factor %d: capture incomplete, no board\n", pfx, step, gs, f)
					continue
				}
				topo := fmt.Sprintf("LINTRANS_STEP%d_N%d_LIMB_%d_%s", sk, K, f, slot)
				// The diagonals are a public INPUT of the board, not a baked
				// coefficient, so the key does not commit to them -- pin them, on
				// every dispatch path (a pin only some paths apply is not a pin).
				s.expectLinTransDiagonals(topo, f, K, diags, N)
				secs[f] = sec
				pairs = append(pairs, fmt.Sprintf("%d", f), topo)
			}
			if len(pairs) == 0 {
				continue
			}
			emitted++
			name := fmt.Sprintf("ctos_lt_%05d.bin", s.pfCount)
			total += vm.dumpOrSubmitLines(s, name, writeLimbSections(secs, secBytes), nSec,
				aux, pairs, "lintrans", "vfhe_lt_*.bin")
			if s.ksDir == "" {
				continue
			}
			// DECLARED EDGES. Operand k is baby rotation diags[k]'s lazy QP output
			// over every factor -- except the diagonal-0 operand, which is P*c: the
			// step input's P-scaling (a PMUL over the Q primes) at the Q factors, and
			// exactly zero at every P factor (P*c == 0 mod p_j). Those P slices are
			// structural zeros, pinned; the Q part binds to the PMUL.
			sub := s.noteSubOp(name)
			diagidx := s.m[msKey("lt"+pfx+"_diagidx", rtLtMetaIdx(step, gs))]
			for k := 0; k < K; k++ {
				idx := make([]int, ctSize)
				for c := 0; c < ctSize; c++ {
					idx[c] = rtLtInBase(step, gs, k, c) * rtLtMaxLimb
				}
				i := -1
				if k < len(diagidx) {
					i = int(int64(diagidx[k]))
				}
				pZero := i == 0 && nPl > 0
				for c := 0; pZero && c < ctSize; c++ {
					for v := 0; v < nPl; v++ {
						if !allZero(s.m[msKey("lt"+pfx+"_inP", idx[c]+v)]) {
							pZero = false
						}
					}
				}
				if pZero {
					zl := make([]int, 0, nPl)
					for v := 0; v < nPl; v++ {
						zl = append(zl, nQ+v)
					}
					s.edgeConsumeComps(Q[0], sub, k, nQ, "lt"+pfx+"_in", idx,
						"lt"+pfx+"_in", nQ, zl)
				} else {
					s.edgeConsumeComps(Q[0], sub, k, nSec, "lt"+pfx+"_in", idx,
						"lt"+pfx+"_in", nQ, nil)
				}
			}
			// BOTH COMPONENTS: the giant key-switch's c_in and the accumulate read
			// component 0 (tmp0), the inner-sum ÷P mod-down reads component 1 (tmp1).
			oidx := make([]int, ctSize)
			for c := 0; c < ctSize; c++ {
				oidx[c] = rtLtOutBase(step, gs, c) * rtLtMaxLimb
			}
			s.edgeProduceAt(Q[0], sub, "lt"+pfx+"_out", oidx)
		}
	}
	return total
}

type bootGadget struct {
	stage  string
	ok     bool
	depth  string // "math" or "io"
	detail string
}

// --- Gadget 1: ScaleDown (public-scalar multiply) ---
func (vm *VM) gadgetScaleDown(s *modupSink) bootGadget {
	meta := s.m[msKey("scaledown_meta", 0)]
	scalar := s.m[msKey("scaledown_scalar", 0)]
	if meta == nil || scalar == nil {
		return bootGadget{"ScaleDown", true, "math", "absent (no scale-up needed)"}
	}
	sdLevel, ctSize := int(meta[0]), int(meta[1])
	N := 1 << vm.logN
	Q := vm.btpEval.BootstrappingParameters.Q()
	bad := 0
	for k := 0; k < ctSize; k++ {
		for i := 0; i <= sdLevel; i++ {
			qi := Q[i]
			op := s.m[msKey("scaledown_operand", k*(sdLevel+1)+i)]
			res := s.m[msKey("scaledown_result", k*(sdLevel+1)+i)]
			if op == nil || res == nil {
				bad++
				continue
			}
			for j := 0; j < N; j++ {
				if mulModU(scalar[i], op[j], qi) != res[j]%qi {
					bad++
				}
			}
		}
	}
	return bootGadget{"ScaleDown", bad == 0, "math",
		fmt.Sprintf("scalar-mul %dx%d limbs", ctSize, sdLevel+1)}
}

// --- Gadget 2: ModUp (centered CRT lift, both components) ---
func (vm *VM) gadgetModUp(s *modupSink, levelQ, levelP int) bootGadget {
	N := 1 << vm.logN
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	q0 := Q[0]
	bad := 0
	check := func(comp int, strict bool, qiAt func(int) uint64, lo, hi int, liftRegion string, liftIdx func(int) int) {
		op := s.m[msKey("modup_operand", comp)]
		sign := s.m[msKey("modup_sign", comp)]
		if op == nil || sign == nil {
			bad++
			return
		}
		for i := lo; i <= hi; i++ {
			qi := qiAt(i)
			lift := s.m[msKey(liftRegion, liftIdx(i))]
			if lift == nil {
				bad++
				continue
			}
			for j := 0; j < N; j++ {
				wL, wS := centeredLift(op[j], q0, qi, strict)
				if lift[j] != wL || sign[j] != wS {
					bad++
				}
			}
		}
	}
	check(0, false, func(i int) uint64 { return Q[i] }, 1, levelQ, "modup_lift", func(i int) int { return i })
	check(1, true, func(i int) uint64 { return Q[i] }, 0, levelQ, "modup_lift", func(i int) int { return 1*(levelQ+1) + i })
	check(1, true, func(i int) uint64 { return P[i] }, 0, levelP, "modup_liftP", func(i int) int { return i })
	return bootGadget{"ModUp", bad == 0, "math",
		fmt.Sprintf("centered CRT lift, %d Q + %d P limbs", levelQ, levelP+1)}
}

// --- Gadgets 3 & 5: homomorphic DFT (CoeffsToSlots / SlotsToCoeffs) ---
func (vm *VM) gadgetDFT(s *modupSink, pfx, stage string) bootGadget {
	N := 1 << vm.logN
	nSteps := 0
	for s.m[msKey(pfx+"_meta", nSteps)] != nil {
		nSteps++
	}
	if nSteps == 0 {
		return bootGadget{stage, false, "io", "no steps captured"}
	}
	type dims struct{ level, ctSize int }
	d := make([]dims, nSteps)
	bad := 0
	for st := 0; st < nSteps; st++ {
		m := s.m[msKey(pfx+"_meta", st)]
		d[st] = dims{int(m[0]), int(m[1])}
		for k := 0; k < d[st].ctSize; k++ {
			for i := 0; i <= d[st].level; i++ {
				if s.m[msKey(pfx+"_operand", c2sIdxRT(st, k, i))] == nil ||
					s.m[msKey(pfx+"_result", c2sIdxRT(st, k, i))] == nil {
					bad++
				}
			}
		}
	}
	// Step-to-step chaining. Two consecutive matrix steps INSIDE a level group
	// share a level and chain directly (operand[st+1] == result[st]). At a level
	// GROUP boundary dft() rescales in between (dft.go, once per mat.Levels entry),
	// so the raw result is not the next operand — and the old `levels differ =>
	// skip` guard therefore stepped over every rescale seam in the transform,
	// leaving the majority of the step stream unchained while still reporting the
	// stage VERIFIED. Those seams now chain through the rescale's captured output
	// ("rescaled:<pfx>:<st>", stashed by flushRescale), so the step stream is
	// continuous across the whole stage.
	//
	// A seam we cannot chain is counted and FAILS the gadget rather than being
	// skipped: the common cause is HECATE_CTOS_MAX capping the rescale flush, which
	// makes the run a deliberately partial one — that has to be visible in the
	// verdict, not absorbed into it.
	Q := vm.btpEval.BootstrappingParameters.Q()
	chained, seams, unchained := 0, 0, 0
	for st := 0; st+1 < nSteps; st++ {
		if d[st+1].level == d[st].level {
			for k := 0; k < d[st].ctSize; k++ {
				for i := 0; i <= d[st].level; i++ {
					op := s.m[msKey(pfx+"_operand", c2sIdxRT(st+1, k, i))]
					re := s.m[msKey(pfx+"_result", c2sIdxRT(st, k, i))]
					if op == nil || re == nil {
						continue
					}
					for j := 0; j < N; j++ {
						if op[j] != re[j] {
							bad++
						}
					}
				}
			}
			chained++
			continue
		}
		// Rescale seam: exactly one level is consumed, and the rescale that
		// consumed it was keyed by the step whose output it read (st).
		src := s.edge[fmt.Sprintf("rescaled:%s:%d", pfx, st)]
		if d[st+1].level != d[st].level-1 || src == nil {
			unchained++
			continue
		}
		outLimbs := d[st+1].level + 1
		seamBad := 0
		for k := 0; k < d[st].ctSize && k < 2; k++ {
			for i := 0; i < outLimbs && i < len(Q); i++ {
				op := s.m[msKey(pfx+"_operand", c2sIdxRT(st+1, k, i))]
				base := (k*outLimbs + i) * N
				if op == nil || base+N > len(src) {
					continue
				}
				for j := 0; j < N; j++ {
					if op[j]%Q[i] != src[base+j] {
						seamBad++
					}
				}
			}
		}
		if seamBad > 0 {
			bad += seamBad
			fmt.Fprintf(os.Stderr,
				"[ctos-trace] OP-TO-OP MISMATCH: %s step %d operand != rescale(step %d) output (%d bad)\n",
				stage, st+1, st, seamBad)
		}
		seams++
	}
	if unchained > 0 {
		fmt.Fprintf(os.Stderr,
			"[ctos-trace] %s: %d step seam(s) UNCHAINED (no captured rescale output — "+
				"HECATE_CTOS_MAX caps the rescale flush?)\n", stage, unchained)
	}
	return bootGadget{stage, bad == 0 && unchained == 0, "io",
		fmt.Sprintf("%d matrix steps, %d chained + %d rescale seams, %d unchained",
			nSteps, chained, seams, unchained)}
}

// --- Gadget 4: EvalMod (offset / poly-eval / double-angle op stream) ---
func (vm *VM) gadgetEvalMod(s *modupSink) bootGadget {
	N := 1 << vm.logN
	type st struct{ idx, level, ctSize, kind, opLevel int }
	var steps []st
	kinds := map[int]int{}
	for i := 0; i < 200; i++ {
		m := s.m[msKey("evalmod_meta", i)]
		if m == nil {
			continue
		}
		steps = append(steps, st{i, int(m[0]), int(m[1]), int(m[2]), int(m[3])})
		kinds[int(m[2])]++
	}
	if len(steps) == 0 {
		return bootGadget{"EvalMod", false, "io", "no steps captured"}
	}
	bad, chained := 0, 0
	have := map[int]st{}
	for _, e := range steps {
		have[e.idx] = e
		for k := 0; k < e.ctSize; k++ {
			for i := 0; i <= e.opLevel; i++ {
				if s.m[msKey("evalmod_operand", c2sIdxRT(e.idx, k, i))] == nil {
					bad++
				}
			}
			for i := 0; i <= e.level; i++ {
				if s.m[msKey("evalmod_result", c2sIdxRT(e.idx, k, i))] == nil {
					bad++
				}
			}
		}
	}
	// Step-to-step chaining. Unlike the DFT there is no seam to bridge: each step
	// emits (snapshot of res, res), so the next step's operand IS this step's
	// result object and their levels agree by construction — the poly-eval's and
	// double-angle's internal rescales happen INSIDE a step, before its result is
	// emitted. A level disagreement therefore means the step stream is genuinely
	// broken (or a step went uncaptured), so it is counted and reported instead of
	// being skipped. `!ok` is the benign case: the last step of a call, and the
	// ctReal/ctImag EvalMod traces are separated by the +50 TraceStep stride.
	unchained := 0
	for _, e := range steps {
		nxt, ok := have[e.idx+1]
		if !ok {
			continue
		}
		if nxt.opLevel != e.level {
			unchained++
			fmt.Fprintf(os.Stderr,
				"[evalmod-trace] step %d result level %d != step %d operand level %d — UNCHAINED\n",
				e.idx, e.level, nxt.idx, nxt.opLevel)
			continue
		}
		for k := 0; k < e.ctSize; k++ {
			for i := 0; i <= e.level; i++ {
				op := s.m[msKey("evalmod_operand", c2sIdxRT(e.idx+1, k, i))]
				re := s.m[msKey("evalmod_result", c2sIdxRT(e.idx, k, i))]
				if op == nil || re == nil {
					continue
				}
				for j := 0; j < N; j++ {
					if op[j] != re[j] {
						bad++
					}
				}
			}
		}
		chained++
	}
	return bootGadget{"EvalMod", bad == 0 && unchained == 0, "io",
		fmt.Sprintf("%d steps (%d poly, %d dbl-angle, %d offset, %d arcsine), %d chained, %d unchained",
			len(steps), kinds[1], kinds[2], kinds[0], kinds[3], chained, unchained)}
}

// --- Stage seams: the wires BETWEEN the five stage gadgets ---
//
// Each stage gadget verifies its own stage in isolation, so nine PASSes still say
// nothing about whether one stage's output is what the next stage consumed: a
// prover could hand back a self-consistent ModUp over a ciphertext that is not
// ScaleDown's output and every gadget would accept. That is the composition
// question the intra-stage chaining (DFT step seams, EvalMod step stream, the
// baby-rot/inner-sum/÷P/rescale edges) already answers WITHIN a stage; this ledger
// is the same question BETWEEN them.
//
// Two of the four seams are checkable today and two are not, and the difference is
// entirely about what the fork traces. The blocked ones are separated from their
// neighbour by operations that emit nothing at all — so there is no consumer-side
// value to compare against, and pretending otherwise is what made the old
// "whole bootstrap: VERIFIED" banner an overclaim. They are listed by name here so
// the gap is reported rather than absorbed, and so the instrumentation work has an
// explicit target list.
type stageSeam struct {
	name    string
	ok      bool
	blocked string // non-empty => not checkable yet; names what has to be traced
	detail  string
}

// seamEqual compares a producer region against a consumer region limb by limb,
// canonically (mod q_i). Returns (edges compared, coefficient mismatches).
func (vm *VM) seamEqual(s *modupSink, prod, cons string, prodStep, consStep,
	ctSize, limbs int) (int, int) {
	N := 1 << vm.logN
	Q := vm.btpEval.BootstrappingParameters.Q()
	edges, bad := 0, 0
	for k := 0; k < ctSize; k++ {
		for i := 0; i < limbs && i < len(Q); i++ {
			p := s.m[msKey(prod, c2sIdxRT(prodStep, k, i))]
			c := s.m[msKey(cons, c2sIdxRT(consStep, k, i))]
			if p == nil || c == nil {
				continue
			}
			edges++
			for j := 0; j < N && j < len(p) && j < len(c); j++ {
				if p[j]%Q[i] != c[j]%Q[i] {
					bad++
				}
			}
		}
	}
	return edges, bad
}

// lastStep returns the highest captured step index in [0, limit) for `region`+
// "_meta", and its [level, ctSize]; ok is false if the region is empty.
func (s *modupSink) lastStep(region string, limit int) (step, level, ctSize int, ok bool) {
	for i := 0; i < limit; i++ {
		if m := s.m[msKey(region+"_meta", i)]; m != nil && len(m) >= 2 {
			step, level, ctSize, ok = i, int(m[0]), int(m[1]), true
		}
	}
	return
}

// checkStageSeams walks the four stage-to-stage wires and reports each as
// verified or blocked-on-a-named-untraced-op.
func (vm *VM) checkStageSeams(s *modupSink) []stageSeam {
	bp := vm.btpEval.BootstrappingParameters
	// The C2S output format decides whether a real/imag split runs between
	// CoeffsToSlots and EvalMod, and whether a recombination runs between EvalMod
	// and SlotsToCoeffs. Both of those blocks are plain ckks ops in dft.go that
	// emit no trace, so they are exactly what blocks seams 3 and 4 when present.
	c2sSplit := vm.btpEval.C2SDFTMatrix.Format == dft.RepackImagAsReal ||
		vm.btpEval.C2SDFTMatrix.Format == dft.SplitRealAndImag
	// ctImag is non-nil (hence the Mul(1i)+Add recombination runs) exactly when the
	// packing is dense — CoeffsToSlotsNew allocates it on LogSlots == LogMaxSlots.
	denseImag := vm.btpEval.C2SDFTMatrix.LogSlots == bp.LogMaxSlots()

	// ScaleDown -> ModUp. Every op between the two stages now emits: the prime
	// drops as modswitch boards, RescaleTo as n single-level rescales, and the
	// eval->coeff conversion as an intt board. The seam is therefore no longer
	// blocked on a missing trace -- it is witnessed by the op-to-op commitment
	// chain those flushes participate in, which is a capture-side check until the
	// dispatch carries an op index (see the ports note in checkStageSeams).
	seams := []stageSeam{scaleDownToModUpSeam(s), {
		name: "ModUp->CoeffsToSlots",
		// Every operation ModUp performs now emits: the dense->sparse and
		// sparse->dense key-switches (the latter through the traced HOISTED gadget
		// product), the message-ratio scaling, the post-key-switch add, and the
		// Trace/SubSum ladder. Which of them actually RUN depends on the packing --
		// a densely packed bootstrap has no sparse-secret switch and a Trace that
		// reduces to the identity -- so a zero count here is a configuration fact,
		// not a missing capture.
		blocked: "captured end to end; its binding is the capture-side op-to-op " +
			"check, not verifier-side",
	}}

	// Seam 3: CoeffsToSlots -> EvalMod. Without the split, C2S's output IS the
	// EvalMod input, so the wire is an identity we can check outright. The C2S
	// output is POST-rescale (dft() rescales after the last level group too), so
	// the producer side is the rescale edge, not the last matrix step's result.
	if c2sSplit {
		// The Sub / Mul(-1i) / Add of the split now emit through the shared linear-op
		// capture and are proved on the sub / plainop / add boards, so they are no
		// longer a hole in the op stream — flushLinOp binds each one's operands to
		// the prior op's committed output (emBound). What is still missing is the
		// CONJUGATE at the head of the block: it is an automorphism key-switch and
		// needs the rotation capture, not the linear-op one. Until it lands the
		// chain from CoeffsToSlots into the split is broken at its first op.
		seams = append(seams, stageSeam{
			name: "CoeffsToSlots->EvalMod",
			// The whole real/imag split now emits: the Conjugate through the traced
			// automorphism, the Sub on its own board, the Mul(-1i) as a plainop bound
			// to the public constant, and the adds.
			blocked: "captured end to end; its binding is the capture-side op-to-op " +
				"check, not verifier-side",
		})
	} else if st, level, ctSize, ok := s.lastStep("c2s", 256); ok {
		seams = append(seams, vm.seamViaRescale(s, "CoeffsToSlots->EvalMod", "c2s", st,
			"evalmod_operand", 0, ctSize, level))
	} else {
		seams = append(seams, stageSeam{name: "CoeffsToSlots->EvalMod",
			blocked: "no CoeffsToSlots steps captured"})
	}

	// Seam 4: EvalMod -> SlotsToCoeffs. With sparse packing ctImag is nil and
	// SlotsToCoeffs consumes ctReal directly, so this too is an identity. EvalMod's
	// final result is already its stage output (the trailing assignment is scale
	// metadata only), so no rescale edge is involved on the producer side.
	if denseImag {
		// Both ops of the recombination now emit and are proved (plainop + add), and
		// each is bound to its producer by the op-to-op commitment check. The seam is
		// therefore witnessed — but by a CAPTURE-SIDE check the prover runs on
		// itself, not yet by the verifier, which is why this is not reported green.
		seams = append(seams, stageSeam{
			name: "EvalMod->SlotsToCoeffs",
			blocked: "the Mul(1i)+Add recombination is now captured and proved; its " +
				"binding is still the capture-side op-to-op check, not verifier-side",
		})
	} else if st, level, ctSize, ok := s.lastStep("evalmod", 50); ok {
		// s2c step 0's operand is at the S2C matrix's starting level, which can be
		// below EvalMod's output level (SlotsToCoeffs starts at S2CDFTMatrix.LevelQ);
		// compare over the limbs they share.
		limbs := level + 1
		if _, l0, _, ok0 := s.lastStep("s2c", 1); ok0 && l0+1 < limbs {
			limbs = l0 + 1
		}
		edges, bad := vm.seamEqual(s, "evalmod_result", "s2c_operand", st, 0, ctSize, limbs)
		seams = append(seams, stageSeam{
			name: "EvalMod->SlotsToCoeffs", ok: edges > 0 && bad == 0,
			detail: fmt.Sprintf("%d limb edges, %d mismatched", edges, bad)})
	} else {
		seams = append(seams, stageSeam{name: "EvalMod->SlotsToCoeffs",
			blocked: "no EvalMod steps captured"})
	}
	return seams
}

// seamViaRescale checks a seam whose producer side is a DFT stage: the stage's
// output is the rescale of its last matrix step, so the comparison runs against
// the "rescaled:<pfx>:<step>" edge flushRescale stashed.
func (vm *VM) seamViaRescale(s *modupSink, name, pfx string, step int,
	consRegion string, consStep, ctSize, level int) stageSeam {
	N := 1 << vm.logN
	Q := vm.btpEval.BootstrappingParameters.Q()
	src := s.edge[fmt.Sprintf("rescaled:%s:%d", pfx, step)]
	if src == nil {
		return stageSeam{name: name,
			blocked: fmt.Sprintf("no captured rescale output for %s step %d", pfx, step)}
	}
	outLimbs := level
	edges, bad := 0, 0
	for k := 0; k < ctSize && k < 2; k++ {
		for i := 0; i < outLimbs && i < len(Q); i++ {
			c := s.m[msKey(consRegion, c2sIdxRT(consStep, k, i))]
			base := (k*outLimbs + i) * N
			if c == nil || base+N > len(src) {
				continue
			}
			edges++
			for j := 0; j < N && j < len(c); j++ {
				if c[j]%Q[i] != src[base+j] {
					bad++
				}
			}
		}
	}
	return stageSeam{name: name, ok: edges > 0 && bad == 0,
		detail: fmt.Sprintf("%d limb edges, %d mismatched", edges, bad)}
}

// catalogCoverageGap lists the bootstrap-chain primes with no catalog slot.
//
// WHY IT IS A PRECONDITION AND NOT A STATISTIC. Every dispatcher here skips a limb
// whose prime has no slot -- there is no prover field for it, so no proof can be
// made. That much is unavoidable. What makes it dangerous is that the PLAN is the
// manifest those same loops write: a skipped limb never enters the plan, so the
// verifier never expects a proof for it, `missing` stays zero, and the run can
// ACCEPT with that limb computed but constrained by nothing. CKKS is RNS -- the
// plaintext is determined by CRT across ALL limbs -- so one unconstrained limb lets
// a server choose the value.
//
// It is the one place in this design that fails OPEN rather than closed: everywhere
// else an unprovable thing becomes a declared thing with no artifact and REJECTs.
// The configuration is meant to make the gap empty (ensureBootstrapper pins the
// stage primes into the catalog); this is what turns "meant to" into "checked".
func (vm *VM) catalogCoverageGap() (gapQ, gapP []uint64) {
	if vm.btpEval == nil {
		return nil, nil
	}
	vm.ensurePrimeToSlot()
	for _, q := range vm.btpEval.BootstrappingParameters.Q() {
		if _, ok := vm.primeToSlot[q]; !ok {
			gapQ = append(gapQ, q)
		}
	}
	for _, p := range vm.btpEval.BootstrappingParameters.P() {
		if _, ok := vm.primeToSlot[p]; !ok {
			gapP = append(gapP, p)
		}
	}
	return gapQ, gapP
}

// proveBootstrap runs all five bootstrap-stage gadgets over one captured trace
// and reports a whole-bootstrap verdict. Returns true iff every stage verifies.
func (vm *VM) proveBootstrap(s *modupSink, levelQ, levelP int) bool {
	gs := []bootGadget{
		vm.gadgetScaleDown(s),
		vm.gadgetModUp(s, levelQ, levelP),
		vm.gadgetDFT(s, "c2s", "CoeffsToSlots"),
		vm.gadgetLinTrans(s, "c2s"),      // BSGS inner-sum math check (lineartransform)
		vm.gadgetLinTransGiant(s, "c2s"), // BSGS giant-step perm+accumulate check
		vm.gadgetEvalMod(s),
		vm.gadgetDFT(s, "s2c", "SlotsToCoeffs"),
		vm.gadgetLinTrans(s, "s2c"),
		vm.gadgetLinTransGiant(s, "s2c"),
	}
	all := true
	for _, g := range gs {
		status := "OK"
		if !g.ok {
			status = "FAILED"
			all = false
		}
		fmt.Fprintf(os.Stderr, "[bootstrap-prove] %-14s %-8s [%s] %s\n", g.stage, status, g.depth, g.detail)
	}

	// Stage seams: the wires BETWEEN the stages, compared value by value against the
	// capture. Like the gadgets these are CAPTURE-SIDE -- a comparison of two regions
	// of the prover's own trace -- so a seam that agrees says the capture is
	// self-consistent, never that a server could not have chosen both sides. What
	// binds them verifier-side is the declared edge the plan probe discovers for each
	// hand-off; reportStageSeams (plan_edges.go) reports THAT, from the edge
	// resolution, and is the line to read for a soundness claim.
	seams := vm.checkStageSeams(s)
	seamOK, seamBlocked, seamBad := 0, 0, 0
	for _, sm := range seams {
		switch {
		case sm.blocked != "":
			seamBlocked++
			fmt.Fprintf(os.Stderr, "[bootstrap-prove] seam %-22s NOT COMPARED  %s\n", sm.name, sm.blocked)
		case sm.ok:
			seamOK++
			fmt.Fprintf(os.Stderr, "[bootstrap-prove] seam %-22s AGREES        %s\n", sm.name, sm.detail)
		default:
			seamBad++
			all = false
			fmt.Fprintf(os.Stderr, "[bootstrap-prove] seam %-22s BROKEN        %s\n", sm.name, sm.detail)
		}
	}

	overall := "CONSISTENT"
	if !all {
		overall = "FAILED"
	}
	// THE BANNER IS A CAPTURE CHECK, AND SAYS SO.
	//
	// Everything above -- the nine stage gadgets, the seam comparisons, every
	// selfCheck* and every op-to-op counter below -- is Go recomputing a relation
	// from the same buffers the prover produced. That is worth running: it catches
	// capture bugs, miscompiles and engine drift, and it is the gate on whether the
	// trace faithfully describes the computation. It is worth exactly nothing against
	// a dishonest server, which can simply not run it.
	//
	// This used to print "=== whole bootstrap: stages VERIFIED ===", which reads as
	// the soundness claim and is the one thing it cannot be. The verdict that means
	// something comes from `verify` over the on-disk artifacts, and only after the
	// plan, the keys and the endpoint expectations are in place.
	scope := fmt.Sprintf("%d/%d stage seams compared", seamOK, len(seams))
	if seamBlocked > 0 {
		scope += fmt.Sprintf(", %d not comparable in this capture", seamBlocked)
	}
	fmt.Fprintf(os.Stderr,
		"[bootstrap-prove] === CAPTURE SELF-CHECK: stages %s; %s ===\n",
		overall, scope)
	fmt.Fprintf(os.Stderr,
		"[bootstrap-prove]     (a faithful-capture gate, NOT a proof verdict: it is "+
			"the prover checking itself. The verdict is `verify`'s.)\n")

	// CoeffsToSlots/SlotsToCoeffs key-switch tracing: the baby-step + giant-step
	// rotations are captured + self-checked + (HECATE_CTOS_DUMP) dumped as they
	// stream through flushKS during the bootstrap; the per-step rescales via
	// flushRescale. Report the running totals.
	if s.rlCount > 0 || s.loCount > 0 {
		fmt.Fprintf(os.Stderr,
			"[evalmod-trace] EvalMod ops: relins %d (%d PASS, %d FAIL) [multi-P KS]; linear ops %d (%d PASS, %d FAIL) [add/mul/plainop/multhenadd, double-angle + poly-eval]\n",
			s.rlCount, s.rlPass, s.rlFail, s.loCount, s.loPass, s.loFail)
	}
	if s.emBound > 0 || s.emExt > 0 || s.emEdgeBad > 0 {
		verdict := "SOUND"
		if s.emEdgeBad > 0 {
			verdict = "UNSOUND"
		}
		fmt.Fprintf(os.Stderr,
			"[evalmod-trace] op-to-op binding (hole 2): %s — %d operands bound to producer commitment, %d external (step input/plaintext), %d BROKEN (producer output != consumer input)\n",
			verdict, s.emBound, s.emExt, s.emEdgeBad)
	}
	if s.emCoeff > 0 || s.emCoeffBad > 0 {
		verdict := "SOUND"
		if s.emCoeffBad > 0 {
			verdict = "UNSOUND"
		}
		fmt.Fprintf(os.Stderr,
			"[evalmod-trace] coefficient binding (hole 1): %s — %d plaintexts bound to the public polynomial coefficient, %d mismatched\n",
			verdict, s.emCoeff, s.emCoeffBad)
	}
	if s.inttCount > 0 {
		verdict := "PASS"
		if s.inttFail > 0 {
			verdict = "FAIL"
		}
		fmt.Fprintf(os.Stderr,
			"[bootstrap-prove] ModUp eval->coeff conversions: %d (%d %s) [intt board]\n",
			s.inttCount, s.inttPass, verdict)
	}
	if s.msCount > 0 {
		verdict := "PASS"
		if s.msFail > 0 {
			verdict = "FAIL"
		}
		fmt.Fprintf(os.Stderr,
			"[bootstrap-prove] ScaleDown prime drops: %d (%d %s) [limb truncation, modswitch board]\n",
			s.msCount, s.msPass, verdict)
	}
	if s.ksCount > 0 || s.rsCount > 0 || s.mdCount > 0 {
		fmt.Fprintf(os.Stderr,
			"[ctos-trace] key-switch rotations: %d (%d PASS, %d FAIL); ÷P mod-downs: %d (%d PASS, %d FAIL); per-step rescales: %d%s\n",
			s.ksCount, s.ksPass, s.ksFail, s.mdCount, s.mdPass, s.mdFail, s.rsCount,
			func() string {
				if s.ksDir != "" {
					return " (dumped to " + s.ksDir + ")"
				}
				return ""
			}())
		if s.opMatch > 0 || s.opMism > 0 {
			verdict := "SOUND"
			if s.opMism > 0 {
				verdict = "UNSOUND"
			}
			fmt.Fprintf(os.Stderr,
				"[ctos-trace] op-to-op chaining (inner-sum/accumulate→÷P, ÷P→KS, ÷P→rescale): %s (%d edges matched, %d mismatch)\n",
				verdict, s.opMatch, s.opMism)
		}
	}

	// Catalog coverage: which bootstrap-chain primes are catalog-bound (hence
	// SNARK-provable via vfhe_prove_tool). The lattice prover needs precompiled
	// fields for the EXACT catalog primes; Lattigo's auto bootstrap stage primes
	// are not in the catalog, so only catalog primes (e.g. q0) can be proven.
	Q := vm.btpEval.BootstrappingParameters.Q()
	P := vm.btpEval.BootstrappingParameters.P()
	gapQ, gapP := vm.catalogCoverageGap()
	q0Slot := vm.primeToSlot[Q[0]]
	fmt.Fprintf(os.Stderr, "[bootstrap-prove] catalog coverage: %d/%d Q + %d/%d P primes catalog-bound (q0=%d slot=%q)\n",
		len(Q)-len(gapQ), len(Q), len(P)-len(gapP), len(P), Q[0], q0Slot)
	if len(gapQ)+len(gapP) > 0 {
		fmt.Fprintf(os.Stderr,
			"[bootstrap-prove] WARNING: %d chain prime(s) are NOT catalog-bound; their "+
				"limbs are computed but never proved, and because the plan is written by "+
				"the same walk that skips them they do not appear as MISSING either. "+
				"EmitBootstrapPlan refuses to write such a plan.\n", len(gapQ)+len(gapP))
	}

	// Offline DUMP mode: when HECATE_CTOS_DUMP is set, dump the inner-sum +
	// accumulate proof buffers to files (like the KS/mod-down/rescale dumps) so the
	// FHE op runs cheaply now and the R1CS proving runs LATER from the files. No
	// inline exec. (KS/mod-down/rescale already dumped via the streaming flush.)
	if s.ksDir != "" {
		vm.proveCoeffsToSlots(s, "c2s")
		vm.proveCoeffsToSlots(s, "s2c")
	}

	// ScaleDown's q0 scalar-multiply and ModUp's centered CRT lift.
	//
	// These used to be gated on `s.ksDir == ""` -- INLINE ONLY. Under a dump dir the
	// block was skipped entirely, so the OFFLINE path, which is the one a full
	// end-to-end run takes, proved neither: the plan listed no ScaleDown and no
	// ModUp, no artifact was ever produced for either, and the two families carrying
	// the bootstrap's actual arithmetic -- the scale-up and the base extension --
	// were the only ones the pipeline never covered. Nothing rejected, because
	// nothing was ever claimed. That is the failure mode a plan checked in both
	// directions is supposed to make impossible, and it slipped through because the
	// families never reached the manifest at all.
	//
	// proveOrDump now routes them either way: a manifest line under a dump dir (a
	// buffer too, unless plan-only), the op pool otherwise. The HECATE_VFHE_SINK
	// gate stays for the INLINE case, where dispatching means proving right now and
	// CRS generation at N=2^15 / 60-bit is heavy; under a dump dir there is nothing
	// heavy to gate, because writing a manifest line costs nothing.
	if s.ksDir != "" || os.Getenv("HECATE_VFHE_SINK") == "lattice" {
		// HECATE_VFHE_BOOTSTRAP_ONLY focuses a run on the bootstrap stage under
		// active development (modup): skip the circuit per-op proofs (gated in
		// vm.go) and the already-validated ScaleDown q0 proof.
		// HECATE_VFHE_ONLY focuses a run on one stage's SNARK (scaledown|modup|
		// lintrans); empty => all (BOOTSTRAP_ONLY still skips scaledown + circuit ops).
		only := os.Getenv("HECATE_VFHE_ONLY")
		if (only == "" || only == "scaledown") && os.Getenv("HECATE_VFHE_BOOTSTRAP_ONLY") != "1" {
			vm.proveScaleDownSNARK(s)
		}
		if only == "" || only == "modup" {
			vm.proveModUpSNARK(s, levelQ, levelP)
		}
		// "lintrans" kept as an alias for the unified CoeffsToSlots/SlotsToCoeffs
		// proof (inner accumulate + giant-step permute-accumulate in one verdict).
		// The dump path above already ran these, so only the inline case gets here.
		if s.ksDir == "" && (only == "" || only == "lintrans" || only == "ctos") {
			vm.proveCoeffsToSlots(s, "c2s")
			vm.proveCoeffsToSlots(s, "s2c")
		}
	}

	// The dump dir + manifest are now fully written (KS/mod-down/rescale from the
	// streaming flushes during the bootstrap; inner-sum/accumulate from the dump-mode
	// proveCoeffsToSlots above). Opt-in (HECATE_CTOS_PROVE) auto-kicks the GPU-balanced
	// driver to prove the whole set OFFLINE from the files — by default in the
	// BACKGROUND so the FHE run returns immediately; =wait blocks until proofs finish.
	// Streaming auto-verify: every buffer was submitted to the GPU pool as it was
	// dumped (during capture + the dump-mode proveCoeffsToSlots above). Drain it
	// now and report one verdict. This SUPERSEDES the end-of-run batch kick below.
	if s.sched != nil {
		// s.sched is the SHARED per-op scheduler (vm.sched) — do NOT wait/drain here,
		// that would tear down the shared server pool mid-run. Bootstrap proofs stay
		// queued and drain once at end-of-run via vm.waitProofs().
		fmt.Fprintf(os.Stderr,
			"[prove-pool] bootstrap proofs queued on the shared scheduler (drain at end of run)\n")
	} else if s.pool != nil {
		passed, failed, retried := s.pool.wait()
		verdict := "VERIFIED"
		if failed > 0 {
			verdict = "FAILED"
		}
		fmt.Fprintf(os.Stderr,
			"[prove-pool] === streaming bootstrap proofs: %s — %d passed, %d failed (%d retried) ===\n",
			verdict, passed, failed, retried)
	}

	if s.ksDir != "" && s.pool == nil && os.Getenv("HECATE_CTOS_PROVE") != "" {
		driver := filepath.Join(os.Getenv("HECATE"), "build", "bin", "vfhe_prove_all")
		cmd := exec.Command(driver, s.ksDir)
		cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
		if os.Getenv("HECATE_CTOS_PROVE") == "wait" {
			fmt.Fprintf(os.Stderr, "[ctos-trace] proving dump dir %s (blocking)\n", s.ksDir)
			if err := cmd.Run(); err != nil {
				fmt.Fprintf(os.Stderr, "[ctos-trace] vfhe_prove_all: %v\n", err)
			}
		} else {
			fmt.Fprintf(os.Stderr, "[ctos-trace] launching vfhe_prove_all on %s in background\n", s.ksDir)
			if err := cmd.Start(); err != nil {
				fmt.Fprintf(os.Stderr, "[ctos-trace] vfhe_prove_all launch: %v\n", err)
			}
		}
	}

	vm.lastSelfCheckOK = all
	return all
}

// scaleDownToModUpSeam reports the ScaleDown -> ModUp wire.
//
// The two stages are separated by ScaleDown's prime drops, its rescale, and
// ModUp's eval->coeff conversion. All three are captured now, and each one's
// operand is bound to the previous op's committed output as it flushes, so the
// path from ScaleDown's proven scale-up to the integer the centered lift binds is
// continuous. What that binding is NOT yet is verifier-side: it is the capture's
// own commitment check, so this reports the seam as witnessed rather than green.
func scaleDownToModUpSeam(s *modupSink) stageSeam {
	if s.inttCount == 0 {
		return stageSeam{name: "ScaleDown->ModUp",
			blocked: "no eval->coeff conversion captured (ModUp did not run?)"}
	}
	if s.inttFail > 0 || s.msFail > 0 {
		return stageSeam{name: "ScaleDown->ModUp",
			detail: fmt.Sprintf("%d intt + %d prime-drop self-checks FAILED",
				s.inttFail, s.msFail)}
	}
	return stageSeam{name: "ScaleDown->ModUp",
		blocked: fmt.Sprintf("captured end to end (%d prime drops, %d intt); its "+
			"binding is the capture-side op-to-op check, not verifier-side",
			s.msCount, s.inttCount)}
}
