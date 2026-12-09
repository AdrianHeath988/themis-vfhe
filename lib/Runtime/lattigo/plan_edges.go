package main

// Declared inter-proof edges for the bootstrap.
//
// THE PROBLEM. ChainVerifier binds proof A's result to proof B's operand only
// when the PLAN declares the edge: load_edges builds producer_of_[{consumer,
// operand}], and without an entry a consumer's `in` port resolves to
// "x<op>:<slot>" -- a program INPUT, i.e. an endpoint somebody has to pin. The
// compiler emits those edges for ordinary SSA ops, but a bootstrap is one
// ckks.bootstrapc: it has no SSA interior, so the sub-proofs it expands into had
// no edges at all. Their hand-offs were checked only by the capture-side
// commitment walk -- a check the prover runs on itself -- which is why
// checkStageSeams reports them as "not verifier-side".
//
// WHY DISCOVERY IS SOUND HERE. The edges are found by the PLAN PROBE, at setup,
// from the parameters and the public keys, on its own ciphertext -- before any
// server input exists. A bootstrap's dataflow is data-independent (the schedule is
// fixed by the parameters), so the topology the probe walks is the topology of
// every run. The result becomes part of the plan the verifier trusts; a prover is
// then REQUIRED to satisfy those edges. That is the opposite of inferring the
// graph from the prover's own values, which would let it present whatever DAG its
// numbers happened to fit.
//
// The probe's ciphertext is an encryption of zeros, but RLWE encryption is
// randomised, so the q0 residues that identify a value are pseudorandom and
// distinguishable -- the same commitment ctLimb0 already computes for the
// capture-side check.

import (
	"bufio"
	"fmt"
	"math/bits"
	"os"
	"sort"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// Rescale ORIGIN TAGS — must match ring.RsOrigin* (the fork's ring/trace.go), which
// is where the emitters read them from.
const (
	rsOriginScaleDown   = 0
	rsOriginDFTStep     = 1
	rsOriginDoubleAngle = 2
	rsOriginPolyEval    = 3
)

func rsOriginName(t int) string {
	switch t {
	case rsOriginScaleDown:
		return "ScaleDown RescaleTo"
	case rsOriginDFTStep:
		return "DFT per-level-group"
	case rsOriginDoubleAngle:
		return "EvalMod double-angle"
	case rsOriginPolyEval:
		return "EvalMod poly-eval"
	}
	return "untagged"
}

// planEdge is one declared hand-off, in ChainEdge's terms (SidecarPlan.h).
type planEdge struct {
	producer int // sub-op that produced the value
	consumer int // sub-op consuming it
	operand  int // MLIR data-operand slot on the consumer (board slot k -> k+1)
	limbs    int // limbs bound by the edge = the producer's result-limb count
	// Which component of the producer this operand carries; -1 = the component the
	// consumer's own port names, which is every whole-ciphertext operand. See
	// ChainEdge::producer_component (SidecarPlan.h).
	producerComponent int
	// Which component of the CONSUMER this edge binds; -1 = all of them. See
	// ChainEdge::consumer_component. Every discovered edge is per component now:
	// one consumer operand can be assembled from two producers (ModUp's output is
	// (c0 + ks0, ks1)), and a component no edge names is an input to pin.
	consumerComponent int
	// The producer's port family: "" = its `out` ports, "t" = the MUL tensor's `t`
	// ports, "qp" = a BSGS rotation's lazy QP `qp` ports (ChainEdge::producer_role).
	role string
}

// fpAt is ctLimb0 for regions whose per-component index is not a fixed stride --
// the BSGS families address theirs as base(step, gs, comp)*maxLimb + limb, so the
// caller passes the limb-0 index of each component explicitly. Same commitment
// either way: the q0 residues of every component, which identify a ciphertext
// value independently of its level.
// fpAtP is fpAt against the first P prime: a P-basis region's limb 0 is a residue
// mod P[0], not mod q0, so it needs its own modulus or the commitment is nonsense.
func (s *modupSink) fpAtP(region string, idx []int, p0 uint64) (uint64, bool) {
	return s.fpAt(region, idx, p0)
}

// fpAt hashes COMPONENT 0 only, for the same reason c0Commit does.
func (s *modupSink) fpAt(region string, idx []int, q0 uint64) (uint64, bool) {
	if len(idx) > 1 {
		idx = idx[:1]
	}
	const offset = uint64(1469598103934665603)
	const prime = uint64(1099511628211)
	h := offset
	for _, i := range idx {
		v := s.m[msKey(region, i)]
		if v == nil {
			return 0, false
		}
		for x := 0; x < len(v); x++ {
			h = (h ^ (v[x] % q0)) * prime
		}
	}
	return h, true
}

// edgeProduceAt / edgeConsumeAt are the explicit-index forms, for those families.
func (s *modupSink) edgeProduceAt(q0 uint64, subOp int, region string, idx []int) {
	if !s.wantPlanEdges() {
		return
	}
	if fp, ok := s.fpAt(region, idx, q0); ok {
		s.edgeSeq++
		s.edgeProducers = append(s.edgeProducers, edgeSide{fp: fp, subOp: subOp, seq: s.edgeSeq})
	}
	s.noteProducerComps(q0, subOp, region, idx)
}

func (s *modupSink) edgeConsumeAt(q0 uint64, subOp, slot, limbs int, region string, idx []int) {
	s.edgeConsumeComps(q0, subOp, slot, limbs, region, idx, region, limbs, nil)
}

// edgeConsumeComps declares board slot `slot` of `subOp` as an operand, ONE
// COMPONENT AT A TIME: `idx[c]` is component c's limb-0 region index, and limb l of
// component c lives at idx[c]+l (both the stride and the BSGS index conventions
// satisfy that). Each component binds to whichever proof produced THAT polynomial,
// found through the per-component producer registry, with the producer's component
// and port family carried onto the edge.
//
// Whole-ciphertext matching on component 0 alone (c0Commit) was the old rule, and
// it is what made every assembled or partly-structural operand a conflict: a
// key-switch's additive input is (c0, 0), ModUp's output is (c0 + ks0, ks1), a
// 3-component add can take a 2-component operand padded with zero. Per component,
// each part binds to its own producer and a component that is identically zero
// over `limbs` becomes a PINNED structural constant (zeroPin) instead of a hand-off
// no proof could ever satisfy.
//
// `regionLimbs` is how many limbs `region` itself holds per component (a QP operand
// whose P half lives in a separate region binds more limbs than its Q region has);
// the zero test reads only those. `zeroLimbs`, when given, are further limbs
// (beyond `limbs`) the operand reads and that are zero by construction -- the P-basis
// half of the BSGS diagonal-0 operand, which is P*c and so 0 mod every P prime. They
// are pinned, not bound.
func (s *modupSink) edgeConsumeComps(q0 uint64, subOp, slot, limbs int, region string,
	idx []int, who string, regionLimbs int, zeroLimbs []int) {
	for c, i0 := range idx {
		s.edgeConsumeOne(q0, subOp, slot, c, limbs, region, i0, who, regionLimbs, zeroLimbs)
	}
}

// edgeConsumeOne is edgeConsumeComps for ONE consumer component c, read from
// `region` at limb-0 index i0 -- for the boards whose operand components live in
// different capture regions (KS1: c0 in ks1_c_in, c1 in ks1_target).
func (s *modupSink) edgeConsumeOne(q0 uint64, subOp, slot, c, limbs int, region string,
	i0 int, who string, regionLimbs int, zeroLimbs []int) {
	if !s.wantPlanEdges() && !s.wantExpect() {
		return
	}
	{
		v := s.m[msKey(region, i0)]
		if v == nil {
			// ABSENT is ZERO. The board reads every component the caller names, and a
			// component the capture never emitted -- the third polynomial of a
			// 2-component operand fed to a 3-component add -- is written into the
			// buffer as zeros (dumpLinOp's writeFlat). So it is a structural zero of
			// the board and is pinned like one; if the board ever held something else
			// there, the pin fails closed.
			var ls []int
			rl := limbs
			if regionLimbs > 0 && regionLimbs < rl {
				rl = regionLimbs
			}
			for l := 0; l < rl; l++ {
				ls = append(ls, l)
			}
			s.pendingZeros = append(s.pendingZeros,
				zeroPin{subOp: subOp, slot: slot, comp: c, limbs: ls})
			return
		}
		if len(zeroLimbs) > 0 {
			s.pendingZeros = append(s.pendingZeros,
				zeroPin{subOp: subOp, slot: slot, comp: c, limbs: zeroLimbs})
		}
		rl := limbs
		if regionLimbs > 0 && regionLimbs < rl {
			rl = regionLimbs
		}
		zero := true
		for l := 0; l < rl && zero; l++ {
			if w := s.m[msKey(region, i0+l)]; w != nil && !allZero(w) {
				zero = false
			}
		}
		if zero {
			var ls []int
			for l := 0; l < rl; l++ {
				if s.m[msKey(region, i0+l)] != nil {
					ls = append(ls, l)
				}
			}
			s.pendingZeros = append(s.pendingZeros,
				zeroPin{subOp: subOp, slot: slot, comp: c, limbs: ls})
			if s.wantPlanEdges() {
				s.noteConsumer(edgeSide{fp: s.zeroFP(), subOp: subOp, slot: slot,
					limbs: limbs, who: who, consComp: c}, false)
			}
			return
		}
		if !s.wantPlanEdges() {
			return
		}
		s.edgeSeq++
		s.edgeConsumerComps = append(s.edgeConsumerComps,
			edgeSide{fp: fnvQ0(v, q0), subOp: subOp, seq: s.edgeSeq, slot: slot,
				limbs: limbs, who: who, consComp: c})
	}
}

// TWO PASSES, NOT ONE.
//
// Producers and consumers are recorded as they are seen and matched at the END,
// because emission order is not program order: the streamed capture flushes a
// mod-down or a giant rotation DURING the bootstrap, while the inner sum that
// produced its operand is only dumped later, from proveBootstrap. Resolving on the
// fly missed every such edge -- measured: 44 mod-down operands and 44 key-switch
// operands whose producing region was right there in the capture.
//
// Matching still respects order: a consumer binds to the LAST producer of that
// value recorded before it, so a recomputed value binds to the computation the
// consumer actually read, not an earlier identical one.
type edgeSide struct {
	fp    uint64
	subOp int
	seq   int
	slot  int    // consumers only
	limbs int    // consumers only
	who   string // consumers only: which hand-off, for the unbound report
	comp  int    // per-component registry only: which component of the producer
	// consumers only: which component of the consumer this registration is (-1 =
	// the operand's only component, e.g. a key-switch's switched polynomial).
	consComp int
	role     string // producers only: the port family (see planEdge.role)
}

// zeroPin is one (consumer, operand, component, limb) slice observed to be
// IDENTICALLY ZERO: a structural constant of the circuit, never a hand-off. Its net
// name depends on which edges end up declared (a slice no edge binds is the input
// net `x<op>:<slot>.<c>@<l>`), so it is named only after resolution.
type zeroPin struct {
	subOp, slot, comp int
	limbs             []int
}

// c0Commit is the identity of a ciphertext VALUE for edge discovery: the q0
// residues of COMPONENT 0 alone.
//
// Not the whole ciphertext. Captures disagree about how many components a value
// has and what the others hold -- captureKSRotation writes c_in's component 1 as
// zeros, ModUp lifts a single coefficient against a two-component INTT result, a
// relin consumes a size-3 product as size 2. Hashing every component makes the
// commitment sensitive to those representation choices, so producer and consumer
// missed each other even when the value was identical: 74 key-switch inputs, 44
// mod-down operands and 23 ModUp operands, all confirmed by region identification
// to be the same polynomial.
//
// Component 0 at limb 0 is N pseudorandom residues -- ample to identify a value,
// and the one part every capture agrees on.
//
// KNOWN COLLISION, and why it is fail-closed. Limb 0 is exactly what ModUp leaves
// ALONE: V[0]'s centered lift targets primes 1..levelQ, so the q0 residues of the
// coefficient-domain value are identical before and after the base extension --
// and therefore so are the eval-domain residues once the lift is NTT'd back. A
// pre-ModUp value and its post-ModUp lift are DIFFERENT ciphertexts with the SAME
// commitment. Measured: the INTT's operand and the message-ratio scaling's operand
// collide for precisely this reason.
//
// It cannot make a bad chain accepted: a wrongly-matched pair is declared as an
// edge, and the verifier then requires producer.out == consumer.in over the edge's
// limb count, which a genuinely different value fails. So the damage is a REJECTED
// honest run, not an accepted dishonest one. Widening the commitment past limb 0 is
// the fix if that ever bites -- at the cost of the representation-insensitivity
// this comment's first half exists to buy.
func (s *modupSink) c0Commit(r edgeRef, q0 uint64) (uint64, bool) {
	v := s.m[msKey(r.region, 0)]
	if v == nil {
		return 0, false
	}
	h := uint64(1469598103934665603)
	for _, x := range v {
		h = (h ^ (x % q0)) * 1099511628211
	}
	return h, true
}

// edgeProduce registers a proof buffer's OUTPUT so later consumers can find it.
// `subOp` is the buffer's sub-op index (noteSubOp), the same number the port nets
// are owned by.
func (s *modupSink) edgeProduce(q0 uint64, subOp int, out edgeRef) {
	if !s.wantPlanEdges() && !s.wantExpect() {
		return
	}
	if fp, ok := s.c0Commit(out, q0); ok {
		s.edgeSeq++
		s.edgeProducers = append(s.edgeProducers, edgeSide{fp: fp, subOp: subOp, seq: s.edgeSeq})
	}
	idx := make([]int, out.ctSize)
	for c := range idx {
		idx[c] = c * out.stride
	}
	s.noteProducerCompsRole(q0, subOp, out.region, idx, "", s.edgeSeq, out.stride)
}

// noteProducerComps indexes a producer's output ONE COMPONENT AT A TIME, so a
// consumer that reads a single component can name which one.
//
// c0Commit deliberately hashes component 0 alone -- captures disagree about how
// many components a value has and what the others hold -- and that stays the rule
// for whole-ciphertext operands. This is an ADDITIONAL index, not a replacement,
// and it has to be fed from every producer registration or the consumers that need
// it silently find nothing: the first version fed it only from edgeProduce and the
// hand-offs whose producer registers through edgeProduceAt or registerBabyProducers
// went unbound for that reason alone.
//
// `idx[c]` is component c's LIMB-0 index, the same convention fpAt takes.
func (s *modupSink) noteProducerComps(q0 uint64, subOp int, region string, idx []int) {
	s.noteProducerCompsRole(q0, subOp, region, idx, "", s.edgeSeq, 0)
}

// noteProducerCompsRole is noteProducerComps for a producer whose value is carried
// on a port family other than `out` (the MUL tensor's `t`, a BSGS rotation's lazy
// `qp`), at an explicit emission seq. A structurally ZERO component is not
// registered: no consumer may bind to a zero -- it is pinned as a constant -- and a
// zero fingerprint shared by every zero polynomial would otherwise pair unrelated
// boards.
func (s *modupSink) noteProducerCompsRole(q0 uint64, subOp int, region string,
	idx []int, role string, seq, limbs int) {
	if !s.wantPlanEdges() && !s.wantExpect() {
		return
	}
	for c, i := range idx {
		v := s.m[msKey(region, i)]
		if v == nil {
			// ABSENT is ZERO here too: the dump writes a component the capture never
			// emitted as zeros (dumpLinOp's writeFlat -- a plaintext add on a
			// ciphertext whose c1 is the zero polynomial), and the board publishes it.
			// Pinned over the op's own limb count; without one it cannot be named.
			if limbs > 0 {
				s.pendingZeroOuts = append(s.pendingZeroOuts,
					zeroOut{subOp: subOp, comp: c, role: role, region: region, idx0: i,
						limbs: limbs, absent: true})
			}
			continue
		}
		if allZero(v) {
			// A structurally ZERO output component (a plaintext add on a zero
			// ciphertext leaves c1 = 0): no consumer binds to a zero (they pin theirs),
			// so it is an OUTPUT nobody reads -- pinned as the zero it is. The zero
			// limbs are counted NOW: streamed regions are cleared long before the
			// pins are named.
			n, lim := 0, limbs
			if lim == 0 && c+1 < len(idx) && idx[c+1] > i {
				lim = idx[c+1] - i // never walk into the next component
			}
			for l := 0; (lim == 0 || l < lim) && l < 64; l++ {
				w := s.m[msKey(region, i+l)]
				if w == nil || !allZero(w) {
					break
				}
				n++
			}
			if n > 0 {
				s.pendingZeroOuts = append(s.pendingZeroOuts,
					zeroOut{subOp: subOp, comp: c, role: role, region: region, idx0: i,
						limbs: n, absent: true})
			}
			continue
		}
		if s.wantPlanEdges() {
			s.edgeProducerComps = append(s.edgeProducerComps,
				edgeSide{fp: fnvQ0(v, q0), subOp: subOp, seq: seq, comp: c, role: role})
		}
	}
}

// zeroOut is one structurally-zero OUTPUT component of a producer, pinned by
// flushZeroPins over the limbs the region holds (idx0 + l for l = 0.. while present).
type zeroOut struct {
	subOp, comp int
	role        string
	region      string
	idx0        int
	limbs       int  // how many limbs (from 0) are zero
	absent      bool // counted at registration (always, now): pin limbs [0, limbs)
}

// edgeConsumeSwitched declares the polynomial a multi-P key-switch DECOMPOSES as an
// operand of that key-switch.
//
// It is not among the captured regions in its own right -- the capture holds only
// its digits -- but at factor 0, which is native to digit 0, the base extension is
// the identity, so the last NTT stage of modup_ntt[0] IS that polynomial's limb 0 in
// NTT form. That is the same wire gen_board_relin_multip now publishes as `in1.0`,
// and the same one flushKS's OP-TO-OP check already compares against its producer.
//
// Without this the digits are bound to their own shared bits and to each other and
// to nothing upstream, and the key-switch proves a statement about digits the prover
// chose. Slot 1, because slot 0 is the additive input (c_in).
func (s *modupSink) edgeConsumeSwitched(prefix string, subOp, N, L, nP, d int,
	q0 uint64) {
	if !s.wantPlanEdges() || N <= 0 || d <= 0 || nP <= 0 {
		return
	}
	last := bits.TrailingZeros(uint(N)) - 1
	if last < 0 {
		return
	}
	v := s.m[stageKey(prefix+"modup_ntt", 0, last)] // factor 0, digit 0: the diagonal
	if v == nil {
		return
	}
	s.edgeSeq++
	s.edgeConsumerComps = append(s.edgeConsumerComps,
		edgeSide{fp: fnvQ0(v, q0), subOp: subOp, seq: s.edgeSeq, slot: 1, limbs: L,
			who: prefix + "switched"})
}

// edgeConsume declares that `in` is board slot `slot` of `subOp`, and binds it to
// whichever proof produced that value. A miss is not an error: the operand may be
// a genuine bootstrap input, a plaintext, or a value whose producer is not itself
// proved -- all of which correctly remain endpoints.
func (s *modupSink) edgeConsume(q0 uint64, subOp, slot, limbs int, in edgeRef) {
	s.edgeConsumeNamed(q0, subOp, slot, limbs, in, in.region)
}

func (s *modupSink) edgeConsumeNamed(q0 uint64, subOp, slot, limbs int, in edgeRef, who string) {
	idx := make([]int, in.ctSize)
	for c := range idx {
		idx[c] = c * in.stride
	}
	s.edgeConsumeComps(q0, subOp, slot, limbs, in.region, idx, who, in.stride, nil)
}

// registerBabyProducers declares each proved baby rotation's QP-basis output.
//
// Deferred to here because captureBabyResult writes bm_result AFTER the
// key-switch capture that owns it, so at flush time the region does not exist yet.
// bm_result is kept rather than streamed precisely so this pass can run.
//
// The edge seq is set below every consumer's, so the ordering preference in
// resolvePlanEdges still binds an inner-sum operand to the rotation that produced
// it rather than skipping it as "no producer preceded me".
func (s *modupSink) registerBabyProducers(q0, p0 uint64, ctOut int) {
	if !s.wantPlanEdges() {
		return
	}
	// Both kinds publish on the BabyCombine board's `qp` ports (net `w<op>`), which
	// is where the lazy QP value lives -- NOT on `out`, which in a non-BSGS rotation
	// is the Q-basis result after the mod-down, a different quantity. seq 0: every
	// consumer comes after, so none of them skips it as "no producer preceded me".
	// The registration is over the Q basis's limb 0; the P half is the same
	// sub-op's boards at the P factors, covered by the consumer's limb count.
	for key, sub := range s.giantSubOp {
		pfx := "c2s"
		if key[0] == 1 {
			pfx = "s2c"
		}
		idx := make([]int, ctOut)
		for c := 0; c < ctOut; c++ {
			idx[c] = rtLtgCqpBase(key[1], key[2], c) * rtLtMaxLimb
		}
		s.noteProducerCompsRole(q0, sub, "ltg"+pfx+"_cqp", idx, "qp", 0, 0)
	}
	for bk, sub := range s.babySubOp {
		idx := make([]int, ctOut)
		for c := 0; c < ctOut; c++ {
			idx[c] = (bk*2 + c) * 64
		}
		s.noteProducerCompsRole(q0, sub, "bm_result", idx, "qp", 0, 0)
	}
	_ = p0
}

// modupProducer is the lifted ciphertext a ModUp will produce, reserved at the
// INTT that opens it. fp[c] is component c's commitment: limb 0 of the lifted
// ciphertext is NTT(a_c) mod q0, which is exactly the INTT's eval-domain operand at
// limb 0 -- the value every consumer of the lifted ciphertext fingerprints.
type modupProducer struct {
	fp   [2]uint64
	have [2]bool
	seq  int
}

// reserveModUpProducer takes the ModUp's PRODUCER slot in emission order at the
// INTT, where it belongs in program order.
//
// The ModUp buffer itself is dumped at the very end (proveBootstrap), long after
// CoeffsToSlots' key-switches -- which read the lifted ciphertext -- were flushed
// and registered as consumers. Resolution binds a consumer to the LATEST producer
// of its value BEFORE it, so a producer registered at dump time would come after
// every one of them and lose to the pre-ModUp producer of the same limb-0 value (a
// ModUp leaves limb 0 unchanged, so the two share a commitment -- see c0Commit).
// Reserving the seq here puts the ModUp between its input and its readers.
func (s *modupSink) reserveModUpProducer(q0 uint64, ctSize, limbs int) {
	if !s.wantPlanEdges() {
		return
	}
	var r modupProducer
	for c := 0; c < ctSize && c < 2; c++ {
		if v := s.m[msKey("intt_operand", c*limbs)]; v != nil {
			r.fp[c], r.have[c] = fnvQ0(v, q0), true
		}
	}
	s.edgeSeq++
	r.seq = s.edgeSeq
	s.modupPending = append(s.modupPending, r)
}

// claimModUpProducer registers the ModUp buffer `sub` as the producer of the
// lifted ciphertext at the seq its INTT reserved: whole-ciphertext (component 0's
// commitment) and per component, since the key-switches read single components.
func (s *modupSink) claimModUpProducer(sub int) {
	if !s.wantPlanEdges() {
		return
	}
	if len(s.modupPending) == 0 {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan] WARNING ModUp buffer (sub-op %d) has no "+
			"reserved producer slot (no INTT preceded it): its lifted ciphertext is "+
			"registered as nobody's operand\n", sub)
		return
	}
	r := s.modupPending[0]
	s.modupPending = s.modupPending[1:]
	if r.have[0] {
		s.edgeProducers = append(s.edgeProducers, edgeSide{fp: r.fp[0], subOp: sub, seq: r.seq})
	}
	for c := 0; c < 2; c++ {
		if r.have[c] {
			s.edgeProducerComps = append(s.edgeProducerComps,
				edgeSide{fp: r.fp[c], subOp: sub, seq: r.seq, comp: c})
		}
	}
}

// resolvePlanEdges matches consumers to producers. Called once, after the walk.
func (s *modupSink) resolvePlanEdges() {
	if s.selfOnly == nil {
		s.selfOnly = map[string]int{}
	}
	byFp := map[uint64][]edgeSide{}
	for _, p := range s.edgeProducers {
		byFp[p.fp] = append(byFp[p.fp], p)
	}
	for _, c := range s.edgeConsumers {
		best, found := -1, -1
		for _, p := range byFp[c.fp] {
			// the latest producer at or before this consumer; fall back to any
			// producer if none precedes it (emission order is not program order)
			if p.subOp == c.subOp {
				continue // self-edge: an op reading its own output
			}
			if p.seq < c.seq && p.seq > best {
				best, found = p.seq, p.subOp
			}
		}
		if found < 0 {
			// No producer PRECEDES this consumer. Map iteration order is random in
			// Go, so "first non-self" made the choice nondeterministic run to run.
			// Take the EARLIEST producer instead: deterministic, and the closest
			// thing to a real producer when emission order cannot decide.
			earliest := -1
			for _, p := range byFp[c.fp] {
				if p.subOp == c.subOp {
					continue
				}
				if earliest < 0 || p.seq < earliest {
					earliest, found = p.seq, p.subOp
				}
			}
		}
		if found < 0 {
			// WHY it is unbound, which is the difference between a wiring bug and a
			// coverage gap and was previously indistinguishable. A value whose only
			// producer is the consuming proof ITSELF was skipped as a self-edge just
			// above: the operand is real and produced, but by nobody else, so the fix
			// is a missing producer registration rather than a missing board. No
			// producer at all is the other case.
			if len(byFp[c.fp]) > 0 {
				s.selfOnly[c.who]++
			}
			// UNBOUND: either a genuine program input (the bootstrap's own
			// ciphertext) or a value produced by an op nothing proves. The plan
			// cannot tell them apart, so it reports rather than deciding -- an
			// operand silently left as an endpoint is exactly how an unproven op
			// hides.
			if s.unbound == nil {
				s.unbound = map[string]int{}
			}
			s.unbound[c.who]++
			// Keep the record, not just the tally: one of these is the bootstrap's
			// own INPUT, and resolveBoundary picks it out by fingerprint.
			s.unboundSides = append(s.unboundSides, c)
			s.noteConsumer(c, false)
			continue
		}
		s.noteConsumer(c, true)
		// ChainVerifier maps board slot k to MLIR data-operand k+1 (operand 0 is the
		// DPS destination), so the declared operand must be k+1 or the net resolves
		// against the wrong slot and the edge silently never binds.
		s.planEdges = append(s.planEdges, planEdge{
			producer: bootstrapSubOp(found), consumer: bootstrapSubOp(c.subOp),
			operand: c.slot + 1, limbs: c.limbs, producerComponent: -1, consumerComponent: -1,
		})
	}
	s.resolveComponentEdges()
}

// resolveComponentEdges is resolvePlanEdges for the hand-offs that carry ONE
// component of the producer, matched against the per-component index rather than
// the component-0 one. Same ordering preference, same fail-to-report behaviour: an
// operand with no producing proof stays an endpoint and is counted, because that is
// how an unproved op hides.
func (s *modupSink) resolveComponentEdges() {
	if len(s.edgeConsumerComps) == 0 {
		return
	}
	byFp := map[uint64][]edgeSide{}
	for _, p := range s.edgeProducerComps {
		byFp[p.fp] = append(byFp[p.fp], p)
	}
	if s.selfOnly == nil {
		s.selfOnly = map[string]int{}
	}
	for _, c := range s.edgeConsumerComps {
		best, sub, comp, role := -1, -1, -1, ""
		for _, p := range byFp[c.fp] {
			if p.subOp == c.subOp {
				continue
			}
			if p.seq < c.seq && p.seq > best {
				best, sub, comp, role = p.seq, p.subOp, p.comp, p.role
			}
		}
		if sub < 0 {
			// See resolvePlanEdges: earliest, not map order.
			earliest := -1
			for _, p := range byFp[c.fp] {
				if p.subOp == c.subOp {
					continue
				}
				if earliest < 0 || p.seq < earliest {
					earliest, sub, comp, role = p.seq, p.subOp, p.comp, p.role
				}
			}
		}
		if sub < 0 {
			if len(byFp[c.fp]) > 0 {
				s.selfOnly[c.who]++
			}
			if s.unbound == nil {
				s.unbound = map[string]int{}
			}
			s.unbound[c.who]++
			s.unboundSides = append(s.unboundSides, c)
			s.noteConsumer(c, false)
			continue
		}
		s.noteConsumer(c, true)
		s.planEdges = append(s.planEdges, planEdge{
			producer: bootstrapSubOp(sub), consumer: bootstrapSubOp(c.subOp),
			operand: c.slot + 1, limbs: c.limbs, producerComponent: comp,
			consumerComponent: c.consComp, role: role,
		})
	}
}

func (s *modupSink) wantPlanEdges() bool { return s.edgesPath != "" }

// ctCommit is c0Commit for a real CIPHERTEXT rather than a captured region: the
// FNV of component 0's limb-0 residues, reduced mod q0. Identical derivation, so a
// ciphertext and the region a proof captured it into produce the same value.
func ctCommit(ct *rlwe.Ciphertext, q0 uint64) (uint64, bool) {
	if ct == nil || len(ct.Value) == 0 || len(ct.Value[0].Coeffs) == 0 {
		return 0, false
	}
	h := uint64(1469598103934665603)
	for _, x := range ct.Value[0].Coeffs[0] {
		h = (h ^ (x % q0)) * 1099511628211
	}
	return h, true
}

// resolveBoundary identifies the bootstrap's OWN two endpoints: the sub-proof that
// consumes the ciphertext entering the family, and the one producing the ciphertext
// leaving it.
//
// WHY THEY NEED IDENTIFYING AT ALL. Every sub-proof is numbered in a synthetic band
// (bootstrapSubOp, base 1<<24) because the compiler sees one `ckks.bootstrapc` and
// the family expands into thousands of boards. That solves the collision it was
// meant to solve and creates a different one: NO edge crosses the band. The
// compiler's edge "op P feeds the bootstrap" names an op index no sub-proof has, so
// it binds nothing; the bootstrap's input resolves as `x<subop>:0` -- a program
// INPUT -- and its output as a program OUTPUT. Both are then endpoints requiring an
// --expect record, and neither can ever have one: they are server-side
// intermediates the client never saw. A fully proved bootstrap therefore said
// nothing about WHICH ciphertext was bootstrapped, which is most of what proving it
// was for.
//
// Naming them here (and rewriting the compiler's two edges onto them in
// expand_bootstrap_sidecar) closes the band: the producing op's `v<P>` net and the
// entry sub-proof's `in0` become one net, and likewise on the way out.
//
// The ENTRY is found among the consumers that resolved to no producer -- exactly
// the set that would otherwise become unpinnable inputs -- by matching the incoming
// ciphertext's commitment. The EXIT is the last producer committing the outgoing
// one. Both are probe-time facts from the client's own objects, so this is a
// declaration the prover is later REQUIRED to satisfy, not an inference from
// whatever the prover's numbers happened to fit.
// `inFP` is the commitment to the ciphertext that ENTERED, taken by the caller
// BEFORE the run. It cannot be recomputed here: Bootstrap mutates its input in
// place (ScaleDown's scale-up is Mul(ctIn, scaleUp, ctIn)), so by the time this
// runs the object holds the scaled-up value and matches nothing any proof captured
// -- which is exactly how this silently found no entry the first time.
func (s *modupSink) resolveBoundary(inFP uint64, haveIn bool, out *rlwe.Ciphertext,
	q0 uint64) {
	if !s.wantPlanEdges() {
		return
	}
	if fp := inFP; haveIn {
		// EARLIEST unbound consumer of that value: the bootstrap may read its input
		// more than once (the scale-up reads it, and so does the prime drop that
		// follows if no scale-up ran), and the edge belongs to the first.
		best := -1
		for _, c := range s.unboundSides {
			if c.fp == fp && (best < 0 || c.seq < best) {
				best = c.seq
				s.entrySubOp, s.entryOperand, s.entryLimbs = c.subOp, c.slot+1, c.limbs
				s.entryRegion = c.who
			}
		}
	}
	if fp, ok := ctCommit(out, q0); ok {
		// LATEST producer: the final value can pass through several boards that leave
		// it unchanged (a scale assignment, a no-op rescale), and the edge should name
		// the last proof that actually produced it.
		best := -1
		for _, p := range s.edgeProducers {
			if p.fp == fp && p.seq >= best {
				best = p.seq
				s.exitSubOp = p.subOp
			}
		}
		// A producer record carries no limb count (only consumers declare one), so the
		// exit edge is sized by the ciphertext that leaves.
		if s.exitSubOp >= 0 && out != nil && len(out.Value) > 0 {
			s.exitLimbs = out.Level() + 1
		}
	}
	// The entry operand is bound by the BOUNDARY declaration (the program's producer
	// is rewritten onto it), every component of it -- so none of its registrations is
	// an unbound hand-off. The per-component registry records one per component, and
	// the coverage report would otherwise count the entry's second component as a
	// dataflow gap that cannot exist.
	if s.entrySubOp >= 0 {
		for _, c := range s.unboundSides {
			if c.subOp != s.entrySubOp || c.slot+1 != s.entryOperand {
				continue
			}
			if e := s.cov[c.who]; e != nil && e.unboundFP[c.fp] {
				delete(e.unboundFP, c.fp)
				e.unbound--
				e.boundFP[c.fp] = true
				e.bound++
			}
		}
	}
	if s.entrySubOp < 0 || s.exitSubOp < 0 {
		// Not fatal -- the plan is still usable -- but it is the difference between a
		// bootstrap bound to the program and one floating beside it, so it must not
		// pass silently. The verifier reports the same gap from the other side, as
		// endpoints nothing can pin.
		fmt.Fprintf(os.Stderr,
			"[bootstrap-plan] WARNING boundary not identified (entry=%d exit=%d): the "+
				"bootstrap's input/output will resolve as program endpoints that no "+
				"--expect record can pin\n", s.entrySubOp, s.exitSubOp)
	} else {
		fmt.Fprintf(os.Stderr,
			"[bootstrap-plan] boundary: entry sub-op %d operand %d (%d limbs), "+
				"exit sub-op %d (%d limbs)\n",
			s.entrySubOp, s.entryOperand, s.entryLimbs, s.exitSubOp, s.exitLimbs)
	}
}

// reportStageSeams answers, from the edge resolution, the question the
// capture-side seam comparison cannot: is each stage-to-stage wire bound
// VERIFIER-SIDE?
//
// WHY IT IS DERIVED AND NOT WRITTEN DOWN. checkStageSeams used to carry the answer
// as prose, one hand-maintained string per seam, and prose does not track code: by
// the time it was read again it claimed the conjugate at the head of the real/imag
// split was untraced (it is traced, four lines above a comment saying so) and
// described three of the four seams as "captured end to end; its binding is the
// capture-side op-to-op check, not verifier-side" -- written before the plan probe
// declared any edges at all. A seam is bound verifier-side iff the consuming
// operand resolved to a producing proof, which is exactly what resolvePlanEdges
// computes, so this reads that instead of restating it.
//
// The unit is the CONSUMER REGION: an operand that found a producer became a
// declared edge the verifier will require the prover to satisfy; one that did not
// stays an endpoint nobody can pin. `unbound` holds the second set by region name,
// so a seam's verdict is whether its consumer-side regions appear in it.
func (s *modupSink) reportStageSeams() {
	if !s.wantPlanEdges() {
		return
	}
	// Each seam names the region(s) that carry its CONSUMING side. A stage's first
	// op is what reads the previous stage's output, so that op's operand region is
	// the wire.
	seams := []struct {
		name    string
		regions []string
	}{
		// ScaleDown's scale-up feeds the prime drops, the rescale and the
		// eval->coeff conversion; ModUp's centered lift reads what the INTT produced.
		{"ScaleDown->ModUp", []string{"intt_operand", "modup_operand"}},
		// ModUp hands the lifted, key-switched ciphertext to the first DFT matrix
		// step, whose baby rotations consume it.
		{"ModUp->CoeffsToSlots", []string{"ks_c_in", "ltc2s_in", "ltc2s_inP"}},
		// CoeffsToSlots' output enters EvalMod through the real/imag split's linear
		// ops (or directly, when the packing needs no split).
		{"CoeffsToSlots->EvalMod", []string{"lo_a", "lo_b"}},
		// EvalMod's result is the first SlotsToCoeffs matrix step's operand.
		{"EvalMod->SlotsToCoeffs", []string{"lts2c_in", "lts2c_inP"}},
	}
	// DISTINCT VALUES, not registrations. An operand is declared once per LIMB --
	// proveLinTransDomain dumps a proof per limb and declares the edge each time,
	// all with the same limb-0 fingerprint -- so the registration tally is inflated
	// by the limb count and says nothing about how many hand-offs are actually
	// unbound. Reporting it made a 62-value gap read as 646.
	fmt.Fprintf(os.Stderr, "[bootstrap-plan] stage seams, verifier-side "+
		"(distinct values):\n")
	for _, sm := range seams {
		bound, unbound, zeros := 0, 0, 0
		for _, r := range sm.regions {
			e := s.cov[r]
			if e == nil {
				continue
			}
			bound += len(e.boundFP)
			zeros += len(e.zeroFP)
			ub := len(e.unboundFP)
			// The bootstrap's own input is bound by the BOUNDARY declaration rather
			// than by an interior edge, so it is not an unbound hand-off -- counting
			// it as one asks for a producer inside the family that cannot exist.

			unbound += ub
		}
		note := ""
		if zeros > 0 {
			note = fmt.Sprintf("  [+%d structural zero operand(s): a constant, not a "+
				"hand-off -- pin, do not bind]", zeros)
		}
		if unbound == 0 {
			fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %-24s BOUND      "+
				"all %d hand-off(s) resolved to a producing proof%s\n",
				sm.name, bound, note)
			continue
		}
		fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %-24s %3d/%-3d UNBOUND  "+
			"hand-off(s) with no producing proof (%s)%s\n",
			sm.name, unbound, bound+unbound, strings.Join(sm.regions, ", "), note)
	}
	// The family's own two ends, which are not seams between stages but between the
	// bootstrap and the program, and are the ones no --expect record can rescue.
	if s.entrySubOp >= 0 && s.exitSubOp >= 0 {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %-24s BOUND      "+
			"entry sub-op %d, exit sub-op %d\n", "program<->bootstrap",
			s.entrySubOp, s.exitSubOp)
	} else {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %-24s UNBOUND    "+
			"entry=%d exit=%d -- the bootstrap is not tied to the program around it\n",
			"program<->bootstrap", s.entrySubOp, s.exitSubOp)
	}
}

// edgeCov is per-region edge coverage: how many operand registrations of that
// region found a producing proof, and how many DISTINCT values each side covered.
//
// The distinct counts are the ones to read. A consumer is registered once per LIMB
// (proveLinTransDomain dumps a proof per limb and declares the edge each time) with
// the SAME limb-0 fingerprint, so the raw tallies are inflated by the limb count and
// a bare "318 unbound" says nothing about how many hand-offs that actually is.
type edgeCov struct {
	bound, unbound int
	boundFP        map[uint64]bool
	unboundFP      map[uint64]bool
	// Structurally-zero operands, split out of unboundFP: a constant of the circuit,
	// not a hand-off (see zeroFP).
	zeroFP map[uint64]bool
	// HECATE_REGION_ID only: which OTHER captured regions hold each unbound value.
	// That names the producing op directly, instead of guessing region names --
	// which has been wrong more than once.
	elsewhere map[string]bool
}

// zeroFP is the commitment of the all-zero polynomial: the value a STRUCTURAL
// ZERO operand carries.
//
// Several boards take an operand that is identically zero by construction, not by
// coincidence -- the BSGS inner sum's diagonal-0 operand in the P basis is exactly
// 0 (the operand is P*c, and P*c === 0 mod every P_v), and a non-hoisted
// key-switch capture writes an absent component as zeros. Those are CONSTANTS of
// the circuit, not hand-offs: no proof produces a zero, so counting them as
// operands "with no producing proof" overstates the dataflow gap and points at a
// fix that cannot exist. They still have to be PINNED as endpoints -- which is
// easy, since they are data-independent -- but that is the endpoint pass's job.
func (s *modupSink) zeroFP() uint64 {
	if s.zeroFPv != 0 {
		return s.zeroFPv
	}
	n := 0
	if s.vm != nil {
		n = 1 << s.vm.logN
	}
	h := uint64(1469598103934665603)
	for i := 0; i < n; i++ {
		h = (h ^ 0) * 1099511628211
	}
	s.zeroFPv = h
	return h
}

func (s *modupSink) noteConsumer(c edgeSide, bound bool) {
	if s.cov == nil {
		s.cov = map[string]*edgeCov{}
	}
	e := s.cov[c.who]
	if e == nil {
		e = &edgeCov{boundFP: map[uint64]bool{}, unboundFP: map[uint64]bool{},
			zeroFP: map[uint64]bool{}}
		s.cov[c.who] = e
	}
	if bound {
		e.bound++
		e.boundFP[c.fp] = true
		return
	}
	e.unbound++
	if c.fp == s.zeroFP() {
		e.zeroFP[c.fp] = true
	} else {
		e.unboundFP[c.fp] = true
	}
	for _, r := range regWhere(c.fp, c.who) {
		if e.elsewhere == nil {
			e.elsewhere = map[string]bool{}
		}
		e.elsewhere[r] = true
	}
}

// reportUnbound lists per-region edge coverage: what bound, what did not, and how
// many distinct VALUES each of those is.
func (s *modupSink) reportUnbound() {
	if len(s.cov) == 0 {
		return
	}
	keys := make([]string, 0, len(s.cov))
	for k := range s.cov {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	fmt.Fprintf(os.Stderr,
		"[bootstrap-plan] operand coverage (registrations, then distinct values):\n")
	fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %-28s %8s %8s   %7s %7s %6s %8s\n",
		"region", "bound", "UNBOUND", "dist.b", "dist.UB", "zero", "selfEdge")
	for _, k := range keys {
		e := s.cov[k]
		mark := "  "
		if len(e.unboundFP) > 0 {
			mark = "!!"
		}
		fmt.Fprintf(os.Stderr, "[bootstrap-plan] %s  %-28s %8d %8d   %7d %7d %6d %8d\n",
			mark, k, e.bound, e.unbound, len(e.boundFP), len(e.unboundFP),
			len(e.zeroFP), s.selfOnly[k])
	}
	if s.entrySubOp >= 0 && s.entryRegion != "" {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %s carries the family's INPUT, "+
			"bound by the boundary declaration rather than an interior edge\n",
			s.entryRegion)
	}
	for _, k := range keys {
		e := s.cov[k]
		if len(e.elsewhere) == 0 {
			continue
		}
		where := make([]string, 0, len(e.elsewhere))
		for r := range e.elsewhere {
			where = append(where, r)
		}
		sort.Strings(where)
		fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %s unbound value(s) also live in: %s\n",
			k, strings.Join(where, ", "))
	}
	// Name the STAGE of every rescale operand that found no producer. "a rescale
	// somewhere" is not something anyone can act on; "the ScaleDown ladder" is.
	if e := s.cov["rs_operand"]; e != nil && len(e.unboundFP) > 0 {
		seen := map[string]int{}
		for fp := range e.unboundFP {
			o, ok := s.rsOrigin[fp]
			if !ok {
				o = -1
			}
			seen[rsOriginName(o)]++
		}
		for name, n := range seen {
			fmt.Fprintf(os.Stderr, "[bootstrap-plan]     %d unbound rescale operand(s) "+
				"from: %s\n", n, name)
		}
	}
	fmt.Fprintf(os.Stderr, "[bootstrap-plan]     selfEdge = the only proof producing "+
		"that value is the one consuming it: produced, but the producing side is not "+
		"separately registered (a wiring gap, not a missing board)\n")
}

// writeEdgeCoverage writes the per-region dataflow coverage next to the plan, one
// line per consumer region:
//
//	<region> <bound> <unbound> <distinct_bound> <distinct_unbound> <self_only>
//
// A MACHINE-READABLE ARTIFACT, not a log line, because this is the number that
// decides whether the bootstrap can reach ACCEPT and it needs to be diffable. An
// operand with no producing proof becomes a dangling endpoint the client cannot
// pin -- it is a server-side intermediate -- so every distinct_unbound here is a
// verify REJECT waiting to happen, and a regression in one is invisible in a log
// nobody reads.
//
// Read the DISTINCT columns. A consumer is registered once per limb with the same
// limb-0 fingerprint, so the raw tallies are inflated by the limb count: the same
// state read 646 as raw registrations and 62 as distinct hand-offs.
func writeEdgeCoverage(path string, s *modupSink) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	keys := make([]string, 0, len(s.cov))
	for k := range s.cov {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		e := s.cov[k]
		fmt.Fprintf(w, "%s %d %d %d %d %d %d\n", k, e.bound, e.unbound,
			len(e.boundFP), len(e.unboundFP), s.selfOnly[k], len(e.zeroFP))
	}
	return w.Flush()
}

// writePlanEdges emits the declared edges next to the plan manifest, one per line:
//
//	<producer_op> <consumer_op> <consumer_operand> <limb_count> <producer_component>
//
// The fifth field is -1 for an ordinary whole-ciphertext hand-off, which is every
// edge that existed before it; a reader that stops at four fields therefore reads
// the same plan it always did.
//
// Deduplicated: one hand-off is discovered once per RNS factor that carries it,
// and the plan wants the edge, not the repetitions.
//
// Plus, when the probe identified them (resolveBoundary), the family's own two
// endpoints, as KEYWORD lines:
//
//	entry <sub_op> <consumer_operand> <limb_count>
//	exit  <sub_op> <limb_count>
//
// They are not edges: the op on the far side is the enclosing program's, which this
// probe does not know and has no business guessing. They name the sub-proofs the
// COMPILER's two edges -- the one feeding `ckks.bootstrapc` and the one reading it
// -- must be rewritten onto, which expand_bootstrap_sidecar does with both halves
// in hand. A keyword line parses as a skipped line in a reader that predates them.
func writePlanEdges(path string, edges []planEdge, s *modupSink) (int, error) {
	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	seen := map[planEdge]bool{}
	// TWO-CYCLE GUARD.
	//
	// The fallback above pairs a consumer with a producer by FINGERPRINT when no
	// producer precedes it, and the two halves of one key switch (MPKSD/MPKSC, one
	// buffer, two manifest lines) carry the same fingerprint -- so each resolved to
	// the other and the plan declared A->B and B->A. ToyBoot had exactly one such
	// pair (sub-ops 771/772 of ctos_ks_00026), and a dataflow cycle is not a local
	// defect: the verifier's drift fixpoint cannot settle a cycle, so all 394 ops
	// downstream of it were reported unresolved and their adds went unchecked.
	// Dedup on the exact tuple does not catch it -- the two edges differ.
	// Keep the direction that runs producer < consumer and drop its inverse.
	type pair struct{ a, b int }
	both := map[pair]bool{}
	// Two edges binding the SAME consumer wire (operand, component) to different
	// producers is a plan the verifier would silently resolve to one of them.
	type wire struct{ cons, operand, comp int }
	wires := map[wire]int{}
	for _, e := range edges {
		if e.producer != e.consumer {
			both[pair{e.producer, e.consumer}] = true
		}
	}
	dropped := 0
	n := 0
	for _, e := range edges {
		if seen[e] {
			continue
		}
		if e.producer > e.consumer && both[pair{e.consumer, e.producer}] {
			dropped++
			continue
		}
		seen[e] = true
		if prev, ok := wires[wire{e.consumer, e.operand, e.consumerComponent}]; ok && prev != e.producer {
			fmt.Fprintf(os.Stderr,
				"[plan-edges] WARNING consumer %d operand %d comp %d bound to two producers "+
					"(%d and %d)\n", e.consumer, e.operand, e.consumerComponent, prev, e.producer)
		}
		wires[wire{e.consumer, e.operand, e.consumerComponent}] = e.producer
		role := e.role
		if role == "" {
			role = "-"
		}
		fmt.Fprintf(w, "%d %d %d %d %d %d %s\n", e.producer, e.consumer, e.operand,
			e.limbs, e.producerComponent, e.consumerComponent, role)
		n++
	}
	if dropped > 0 {
		fmt.Fprintf(os.Stderr,
			"[plan-edges] dropped %d back-edge(s) that formed a 2-cycle with their inverse\n",
			dropped)
	}
	if s != nil && s.entrySubOp >= 0 {
		fmt.Fprintf(w, "entry %d %d %d\n", bootstrapSubOp(s.entrySubOp),
			s.entryOperand, s.entryLimbs)
	}
	if s != nil && s.exitSubOp >= 0 {
		fmt.Fprintf(w, "exit %d %d\n", bootstrapSubOp(s.exitSubOp), s.exitLimbs)
	}
	return n, w.Flush()
}

// flushZeroPins turns every structurally-zero operand slice the walk observed into an
// expectation record, under the net ChainVerifier will render it as. Called AFTER
// resolvePlanEdges: a slice is an unbound input -- `x<op>:<slot>.<c>@<l>` -- exactly
// when no declared edge binds that (operand, component, limb), and edges bind the
// limbs [0, limb_count) of the components they name (ChainVerifier::producer_for).
//
// A zero slice that an edge DOES bind is reported rather than pinned: it would mean
// a producer's nonzero output was matched onto a structural zero, which the verifier
// would then see as a conflict. It should not happen -- zero components are never
// registered on either side of the fingerprint match -- so saying so beats a quiet
// wrong name.
func (s *modupSink) flushZeroPins() {
	if !s.wantExpect() || len(s.pendingZeros)+len(s.pendingZeroOuts) == 0 {
		return
	}
	type key struct{ cons, operand int }
	byCons := map[key][]planEdge{}
	for _, e := range s.planEdges {
		k := key{e.consumer, e.operand}
		byCons[k] = append(byCons[k], e)
	}
	N := 1 << s.vm.logN
	zero := pairsOf(make([]uint64, N), N)
	pinned, bound := 0, 0
	for _, z := range s.pendingZeros {
		op := bootstrapSubOp(z.subOp)
		for _, l := range z.limbs {
			covered := false
			for _, e := range byCons[key{op, z.slot + 1}] {
				if (e.consumerComponent < 0 || e.consumerComponent == z.comp) &&
					(e.limbs == 0 || l < e.limbs) {
					covered = true
					break
				}
			}
			if covered {
				bound++
				continue
			}
			s.addExpect(fmt.Sprintf("x%d:%d.%d@%d", op, z.slot, z.comp, l), zero)
			pinned++
		}
	}
	// Structurally-zero OUTPUT components: the net ChainVerifier renders for the
	// producer's port, <prefix><op>.<c>@<l>. Only limbs whose region slice exists
	// (the op's own limb count) and is itself zero.
	outPinned := 0
	for _, z := range s.pendingZeroOuts {
		pfx := "v"
		switch z.role {
		case "t":
			pfx = "t"
		case "qp":
			pfx = "w"
		}
		op := bootstrapSubOp(z.subOp)
		for l := 0; (z.limbs == 0 || l < z.limbs) && l < 64; l++ {
			if !z.absent {
				v := s.m[msKey(z.region, z.idx0+l)]
				if v == nil || !allZero(v) {
					break
				}
			}
			s.addExpect(fmt.Sprintf("%s%d.%d@%d", pfx, op, z.comp, l), zero)
			outPinned++
		}
	}
	fmt.Fprintf(os.Stderr, "[bootstrap-plan] structural zeros: %d operand slice(s) and "+
		"%d output slice(s) pinned as constants", pinned, outPinned)
	if bound > 0 {
		fmt.Fprintf(os.Stderr, "; WARNING %d zero slice(s) are ALSO bound by a declared "+
			"edge (a producer's value matched onto a structural zero)", bound)
	}
	fmt.Fprintln(os.Stderr)
}
