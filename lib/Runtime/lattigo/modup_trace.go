package main

// Runtime capture of the bootstrap MOD-UP centered CRT lift, emitted by the fork
// (ring.ModUpCentered for V[0]; inline emission for the V[1] q0->QP lift that
// feeds the hoisted key-switch). This is the first bootstrap stage instrumented
// for vFHE proof. The lift targets the BOOTSTRAP chain (extended, incl. the
// 60-bit stage primes), not the residual vm.params chain.
//
// Captured regions (per component): operand (q0 coeffs), sign (centering flag),
// lift (centered lift into each Q prime), liftP (V[1] only, into each P prime).
// V[0] centers with >= and lifts i in 1..levelQ; V[1] centers with strict > and
// lifts i in 0..levelQ (Q) and 0..levelP (P) — matching Lattigo's ModUp exactly.

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// modupSink implements ring.TraceSink, collecting the ModUp lift polynomials in
// a map keyed by region+index (the self-check reads them back; a flat prover
// layout will be derived from this contract later).
//
// It ALSO streams the CoeffsToSlots/SlotsToCoeffs giant-step + baby-step
// key-switch captures: the fork emits each rotation's "ks_*" regions ending in
// "ks_meta"; on that meta the sink assembles the layout_relin_multip buffer,
// self-checks it, optionally dumps it, and CLEARS the "ks_*" keys — so memory
// stays bounded to one rotation (a full CtS at N=2^15 is ~60 rotations × 233 MB).
type modupSink struct {
	m             map[string][]uint64
	vm            *VM            // for flushing ks_ rotations (bootstrap rings + dump dir)
	ksDir         string         // HECATE_CTOS_DUMP: dump each rotation here ("" = self-check only)
	planOnly      bool           // HECATE_PLAN_ONLY: write the manifest but NOT the buffers
	ksMax         int            // HECATE_CTOS_MAX: cap rotations processed (0 = unlimited)
	pool          *proverPool    // HECATE_CTOS_STREAM=1: dispatch each dumped buffer to a GPU on completion
	sched         *schedPool     // HECATE_SCHED=1: dispatch each dumped buffer to a resident-key server
	ksCount       int            // rotations seen
	ks1Count      int            // single-P key-switches seen (ModUp dense->sparse)
	rsOrigin      map[uint64]int // rescale operand commitment -> ring.RsOrigin* tag
	ksPass        int            // self-check passes
	ksFail        int
	rsCount       int // per-step rescales seen
	rlCount       int // EvalMod double-angle relinearizations (multi-P key-switch) seen
	rlPass        int
	rlFail        int
	loCount       int // EvalMod linear ops (add/mul/plainop/multhenadd) captured (double-angle + poly-eval)
	loPass        int
	loFail        int
	emBound       int              // EvalMod op-to-op edges bound (operand == a prior op's output)
	emExt         int              // EvalMod operands with no prior producer (step input / plaintext)
	emEdgeBad     int              // bound operand != producer's committed output (UNSOUND, hole 2)
	emOut         map[uint64]int   // limb-0 fingerprint → producer op-id (edge lookup)
	emOpData      map[int][]uint64 // producer op-id → committed limb-0 output bytes (edge enforcement)
	emOpId        int              // monotonic EvalMod op-id (structural edge key)
	emCoeff       int              // EvalMod plaintexts bound to the public coefficient (hole 1)
	emCoeffBad    int              // plaintext != independent coefficient reference (would be UNSOUND)
	msCount       int              // limb truncations seen (ScaleDown's prime drop)
	msPass        int
	msFail        int
	inttCount     int // ModUp's eval->coeff conversions seen
	inttPass      int
	inttFail      int
	mdCount       int // ÷P mod-downs seen (inner-sum + accumulate base reductions)
	mdPass        int
	mdFail        int
	opMatch       int // op-to-op boundary edges that chained (producer out == consumer in)
	opMism        int
	pfCount       int            // offline inner-sum / accumulate proof buffers dumped
	subOpOf       map[string]int // dump buffer name -> sub-op index (see bootstrapSubOp)
	edgesPath     string         // HECATE_PLAN_EDGES: declare inter-proof edges here
	edgeProducers []edgeSide     // output commitments, in emission order
	edgeConsumers []edgeSide     // operand commitments, in emission order
	// The same two, for hand-offs where the operand is ONE COMPONENT of the
	// producer's result rather than the whole ciphertext (a key-switch reads only
	// the polynomial it decomposes). Kept apart from the pair above so ordinary
	// whole-ciphertext resolution -- which matches on component 0 alone, by design
	// -- is not perturbed by the extra fingerprints.
	edgeProducerComps []edgeSide
	edgeConsumerComps []edgeSide
	edgeSeq           int                 // emission counter for order-aware matching
	babySubOp         map[int]int         // babyKey -> sub-op of the rotation proving it
	giantSubOp        map[[3]int]int      // (pfx, step, gs) -> sub-op of the giant rotation
	unbound           map[string]int      // hand-offs with no producing proof (reported)
	unboundSides      []edgeSide          // ...the records themselves, for boundary matching
	cov               map[string]*edgeCov // per-region edge coverage (plan_edges.go)
	selfOnly          map[string]int      // ...unbound only because the sole producer is the consumer
	zeroFPv           uint64              // memoised commitment of the all-zero polynomial
	entryRegion       string              // the consumer region resolveBoundary claimed as the entry
	planEdges         []planEdge          // discovered hand-offs (plan_edges.go)
	// The bootstrap's OWN boundary: which sub-proof consumes the ciphertext that
	// entered the family, and which produces the one that leaves it. Sub-op indices
	// (pre-bootstrapSubOp), or -1 when the probe could not identify them. See
	// resolveBoundary.
	entrySubOp   int
	entryOperand int
	entryLimbs   int
	exitSubOp    int
	exitLimbs    int
	exp          expectSet // CONSTANT nets and the values they must carry (expect_gen.go)
	// Edge-region store: a producer op stashes its canonical output region under an
	// edge key as it flushes; the consumer op (flushed later) reads + compares — so
	// op-to-op edges chain across the streamed clears regardless of capture order.
	edge map[string][]uint64
	// Structurally-zero operand slices, named and pinned once the edges are known
	// (plan_edges.go zeroPin / flushZeroPins).
	pendingZeros    []zeroPin
	pendingZeroOuts []zeroOut
	// A setup constant the store already held with a different value (setupPubConst).
	pubconstBad bool
	// ModUp: the sub-op its ONE multi-section buffer will get, and the edge seq it
	// was reserved at (flushIntt). See proveModUpSNARK / reserveModUpProducer.
	modupPending []modupProducer
}

func newModupSink() *modupSink {
	return &modupSink{m: map[string][]uint64{}, edge: map[string][]uint64{},
		emOut: map[uint64]int{}, emOpData: map[int][]uint64{},
		// -1, not 0: sub-op 0 is a real buffer, so a zero value would silently
		// declare the first proof of the family as the bootstrap's entry point.
		entrySubOp: -1, exitSubOp: -1}
}

func msKey(region string, idx int) string { return region + ":" + itoaRT(idx) }

// writeDump persists one proof buffer, or skips it under plan-only. Returns
// whether the caller should go on to record the manifest line -- which it always
// should: the manifest is the point of a plan-only run.
func (s *modupSink) writeDump(name string, buf []byte) bool {
	if s.planOnly {
		return true
	}
	if err := os.WriteFile(filepath.Join(s.ksDir, name), buf, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "[vfhe] proof dump %s failed: %v\n", name, err)
		return false
	}
	return true
}

func (s *modupSink) Poly(region string, idx int, vals []uint64) {
	s.m[msKey(region, idx)] = append([]uint64{}, vals...)
	regIndexPoly(region, idx, vals)
	// Streaming triggers: a rotation's / rescale's meta arrives LAST, after all
	// of its regions, so the buffer is complete and can be drained + cleared.
	if s.vm != nil {
		switch region {
		case "ks_meta":
			s.vm.flushKS(s, vals)
		case "rs_meta":
			s.vm.flushRescale(s, vals)
		case "rl_meta":
			s.vm.flushRelinMultiP(s, vals)
		case "lo_meta":
			s.vm.flushLinOp(s, vals)
		case "mdp_meta":
			s.vm.flushModDown(s, vals)
		case "ms_meta":
			s.vm.flushModswitch(s, vals)
		case "intt_meta":
			s.vm.flushIntt(s, vals)
		case "ks1_meta":
			s.vm.flushKS1(s, vals)
		}
	}
}

// stageKey keys a per-stage NTT snapshot (region "modup_ntt"/"modup_nttP").
func stageKey(region string, idx, stage int) string {
	return region + ":" + itoaRT(idx) + ":" + itoaRT(stage)
}

// Stage stores the per-stage forward-NTT snapshots of the centered lift (emitted
// by ring.NTTLiftTraced) so proveModUpSNARK can feed them to the CT_NTT gadget,
// binding eval_i = NTT(lift_i).
func (s *modupSink) Stage(region string, idx, stage int, vals []uint64) {
	s.m[stageKey(region, idx, stage)] = append([]uint64{}, vals...)
}

// captureModUp runs a real bootstrap with the ModUp centered-lift trace captured
// via the fork sink. Returns the bootstrapped ciphertext, the captured sink, the
// bootstrap Q/P top levels, and ok.
func (vm *VM) captureModUp(src uint16) (out *rlwe.Ciphertext, s *modupSink, levelQ, levelP int, ok bool) {
	bp := vm.btpEval.BootstrappingParameters
	levelQ = len(bp.Q()) - 1
	levelP = len(bp.P()) - 1
	s = newModupSink()
	s.vm = vm
	s.ksDir = os.Getenv("HECATE_CTOS_DUMP")
	// PLAN-ONLY probe. The dump manifest lists exactly the proofs a run produces --
	// which is precisely what the CRS plan and the sidecar need to declare, and the
	// only description of that set guaranteed not to drift from reality, because it
	// IS reality. Enumerating the set by hand instead risks both directions: a key
	// planned but never proved counts as `missing`, one proved but never planned as
	// `undeclared`, and the verifier rejects on either. So the plan is taken from a
	// probe run -- and in plan-only mode the (very large) buffers are skipped, since
	// only the manifest lines are wanted.
	s.planOnly = os.Getenv("HECATE_PLAN_ONLY") != ""
	// Endpoint expectations for the CONSTANT nets (expect_gen.go). Written from the
	// same probe walk that produces the plan, so the sub-op numbering the net names
	// use is the manifest's own line numbering and cannot drift from it.
	//
	// ONLY ON A PROBE. This used to read the variable unconditionally, so a PROVING
	// run with HECATE_EXPECT_OUT set in its environment -- which is how the flow is
	// documented -- collected the bootstrap's constants from the prover's own walk and
	// wrote the file the verifier then compared it against. Same hole as the main
	// run's (see vm.go's flush), in the one path that had its own sink.
	if s.planOnly || vm.probe {
		s.exp.path = os.Getenv("HECATE_EXPECT_OUT")
	}
	// Inter-proof edges for the bootstrap's sub-proofs. Discovered by the plan
	// probe at setup and declared to the verifier; see plan_edges.go for why that
	// is sound and why the compiler cannot supply them.
	s.edgesPath = os.Getenv("HECATE_PLAN_EDGES")

	s.ksMax = envInt("HECATE_CTOS_MAX", 0)
	// Streaming auto-verify: dispatch per-op buffers for proving the moment each flush
	// dumps them. HECATE_SCHED=1 -> the resident-key scheduler; else the spawn-per-trace
	// pool. CRITICAL: under the scheduler we SHARE the one per-op scheduler (vm.sched)
	// and its server pool — we must NOT stand up a second set of N servers, or the two
	// schedulers oversubscribe the GPUs (2N persistent CRS-resident processes on N GPUs
	// → memory pressure + contention). Bootstrap proofs route through the shared
	// scheduler as sticky keys and drain once at end-of-run (vm.waitProofs).
	if s.ksDir != "" && useScheduler() {
		s.sched = vm.ensureSched()
	} else if s.ksDir != "" && os.Getenv("HECATE_CTOS_STREAM") == "1" {
		s.pool = newProverPool(s.ksDir)
	}
	vm.btpEval.TraceSink = s
	vm.btpEval.Mod1Evaluator.TraceStep = 0 // reset EvalMod step base
	o, err := vm.btpEval.Bootstrap(vm.ciphers[src])
	vm.btpEval.TraceSink = nil
	if err != nil {
		chk(err, "bootstrap (modup capture)")
		return nil, nil, 0, 0, false
	}
	return o, s, levelQ, levelP, true
}

// centeredLift returns centered(a, q0) mod m, where the centered representative
// x satisfies a = x mod q0 and |x| < q0/2 (the bound the prover binds). `strict`
// selects > vs >= for the centering threshold (V[1] uses strict, V[0] does not).
func centeredLift(a, q0, m uint64, strict bool) (lift, sign uint64) {
	half := q0 >> 1
	neg := a >= half
	if strict {
		neg = a > half
	}
	if !neg {
		return a % m, 0
	}
	t := (q0 - a) % m
	if t == 0 {
		return 0, 1
	}
	return m - t, 1
}

// c2sIdxRT mirrors the fork's c2sIdx: (step,comp,limb) -> trace index.
func c2sIdxRT(step, comp, limb int) int { return (step*8+comp)*64 + limb }

// itoaRT is a tiny int->string for sink keys (avoids strconv import churn).
func itoaRT(i int) string {
	if i == 0 {
		return "0"
	}
	neg := i < 0
	if neg {
		i = -i
	}
	var b []byte
	for i > 0 {
		b = append([]byte{byte('0' + i%10)}, b...)
		i /= 10
	}
	if neg {
		b = append([]byte{'-'}, b...)
	}
	return string(b)
}
