package main

// Endpoint expectations for the program's OWN boundary: its inputs, its outputs,
// and its plaintext constants. The evaluation-key half is evk_expect.go.
//
// WHY A BOUNDARY CHECK IS NOT OPTIONAL. Comparing interior nets says only that the
// proofs are consistent with each other. A server can hand back a chain that is
// perfectly self-consistent about a computation on values the client never sent,
// with weights it chose itself, and every per-proof check, the composition check
// and the plan check still pass. The nets nothing in the proof set can bind are
// exactly the program's edges, and they mean nothing until they are compared
// against what the client encrypted, what it expects back, and what the program
// declares. That comparison is this file.
//
// WHICH NETS. Decided by the same rule the verifier uses, from the same data:
//
//	input     an `in<k>` port with no declared producer (SidecarPlan's chain_edges,
//	          which is what ChainVerifier::producer_of_ is built from) -> `x<op>:<k>`
//	output    every program RESULT (last writer of a returned register),
//	          whether or not a declared edge also consumes it          -> `v<op>`
//	constant  a mulcp/addcp plaintext operand                          -> `k<op>:[m<j>.]pt`
//
// Using the compiler's declared dataflow rather than a second opinion is what
// keeps the two sides naming the same set: a record for a net the proofs do not
// present is reported as [UNKNOWN], and an endpoint with no record as [UNPINNED],
// so a disagreement costs two failures for one naming slip.
//
// A `v` net whose consumer WAS declared but never proved is deliberately not
// emitted. Nobody can pin it -- it is an intermediate value the client does not
// know -- and it dangles because coverage is thin, not because it is an edge.
//
// PROVENANCE, and what is left of the harness compromise. The values come from
// client-side objects: the ciphertext encryptInput produced, the ciphertext
// decryptInto reads, and the plaintexts preprocess() encoded from the program's own
// .cst constants. None is read out of a trace buffer or a proof statement.
//
// WHO RUNS THIS, AND WHEN. The two halves have different provenance and are now
// produced in different passes (client_setup.go):
//
//	plaintext constants   the SETUP PROBE, before the server has anything. They are
//	                      the client's own encoding of the declared weights at the
//	                      compiler's static (level, scale), so setup-time knowledge
//	                      covers them completely.
//	inputs / outputs      the POST-RUN client pass (clientPinIO), because an input is
//	                      whatever the client chose to send and an output is not known
//	                      until the server answers. The probe records only their SHAPE.
//
// A PROVING run reaches neither: vm.exp is empty for it, so it collects nothing. That
// is the point -- these records are what the verifier compares the prover against, and
// the prover used to write them.
//
// The remaining compromise is that in THIS harness the client and the server are one
// process and share one encoder, so the separation is by discipline rather than by
// construction. It is now confined to the ciphertext boundary; the evaluation keys are
// separated by construction (the prover holds no secret key and cannot derive them).

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// buildEdgeIndex mirrors ChainVerifier::load_edges: (consumer op, consumer
// operand) -> producer, plus the set of ops some edge names as a producer.
// Operand numbering is MLIR's, where operand 0 is the destination-passing-style
// dst -- so board slot k is operand k+1.
func (vm *VM) buildEdgeIndex(edges []chainEdge) {
	vm.producerOf = map[[2]uint32]uint32{}
	vm.isProducer = map[uint32]bool{}
	for _, e := range edges {
		vm.producerOf[[2]uint32{e.ConsumerOp, e.ConsumerOperand}] = e.ProducerOp
		vm.isProducer[e.ProducerOp] = true
	}
}

// portPrefix is the "m<j>." a REGION board puts in front of every member's port
// name, or "" for a board that proves one op. ChainVerifier strips it to find the
// member's own op, so it appears in a CONSTANT net (whose name keeps the whole
// port) but not in an `x`/`v` net (whose name is rebuilt from the role).
func portPrefix(e traceEntry) string {
	if e.RegionCrsID == "" {
		return ""
	}
	return fmt.Sprintf("m%d.", e.RegionMemberIdx)
}

// provableLimbs is the limb range whose proofs actually exist: the surviving
// limbs, minus any whose runtime prime has no catalog slot. That is the same
// filter proveLattigo and dispatchRegionProof apply before dispatching, so a limb
// they skip has no proof, no port and no net -- and a record for it would be an
// expectation for a net nobody presents.
func (vm *VM) provableLimbs(modCount int) []int {
	vm.ensurePrimeToSlot()
	Q := vm.params.Q()
	var out []int
	for l := 0; l < modCount && l < len(Q); l++ {
		if _, ok := vm.primeToSlot[Q[l]]; ok {
			out = append(out, l)
		}
	}
	return out
}

// opOperands maps one bytecode op to its ciphertext operands in BOARD SLOT order
// and its plaintext operand, or (nil, nil) for an op with no boundary of its own.
//
// The slot order is the contract ChainVerifier assumes: board slot k is MLIR
// data-operand k+1, operand 0 being the destination-passing-style dst. EmitHEVM
// lowers those operands to (Lhs, Rhs) in the same order, so slot 0 is Lhs and
// slot 1 is Rhs -- and for a plaintext op the constant is not a slot at all, it is
// the board's own `pt` port.
func (vm *VM) opOperands(op hevmOp) ([]*rlwe.Ciphertext, *rlwe.Plaintext) {
	ct := func(i uint16) *rlwe.Ciphertext {
		if int(i) < len(vm.ciphers) {
			return vm.ciphers[i]
		}
		return nil
	}
	pt := func(i uint16) *rlwe.Plaintext {
		if int(i) < len(vm.plains) {
			return vm.plains[i]
		}
		return nil
	}
	switch op.Opcode {
	case 1, 2, 3, 4: // rotate / negate / rescale / modswitch: one ct operand
		return []*rlwe.Ciphertext{ct(op.Lhs)}, nil
	case 6, 8: // addcc / mulcc
		return []*rlwe.Ciphertext{ct(op.Lhs), ct(op.Rhs)}, nil
	case 7, 9: // addcp / mulcp
		return []*rlwe.Ciphertext{ct(op.Lhs)}, pt(op.Rhs)
	}
	return nil, nil
}

// expectOpEndpoints records every endpoint expectation ONE op's proofs present.
//
// `ins` are the op's ciphertext operands in BOARD SLOT order (slot k = MLIR
// operand k+1), captured before the op ran; `pt` is its plaintext operand, if any;
// `out` is the result the op's `out` port carries. A nil entry is skipped, so a
// caller with nothing to say for a slot passes nil rather than inventing a value.
//
// The result's limb count is the op's mod_count: every board sizes its regions by
// the RESULT (traceModswitch dumps even its operand at the surviving count), so
// that is the limb range the ports cover.
func (vm *VM) expectOpEndpoints(opIndex uint32, dst uint16, ins []*rlwe.Ciphertext,
	pt *rlwe.Plaintext, out *rlwe.Ciphertext) {
	if !vm.exp.want() || out == nil {
		return
	}
	entries := vm.sidecar[opIndex]
	if len(entries) == 0 {
		return // not marked for tracing: no proof, no ports, no nets
	}
	pre := portPrefix(entries[0])
	N := 1 << vm.logN
	limbs := vm.provableLimbs(out.Level() + 1)

	if pt != nil {
		for _, l := range limbs {
			if l >= len(pt.Value.Coeffs) {
				continue
			}
			vm.exp.add(fmt.Sprintf("k%d:%spt@%d", opIndex, pre, l),
				pairsOf(pt.Value.Coeffs[l], N))
		}
	}
	// PROBE: the plaintext constants above are the client's own encoding of the
	// program's declared weights, so the probe pins them and they are done. The
	// CIPHERTEXT endpoints below are not -- a probe runs on dummy inputs, and pinning
	// a net to a dummy would either reject every honest run or, worse, pass because
	// the server echoed the dummy back. They come from the client's real encryption
	// and the ciphertext it gets back instead (clientPinIO).
	if vm.probe {
		return
	}
	for slot, ct := range ins {
		if ct == nil {
			continue
		}
		// A declared producer means some other proof's `out` lands on this net, so
		// it is an interior hand-off the composition check binds -- not an edge.
		if _, ok := vm.producerOf[[2]uint32{opIndex, uint32(slot) + 1}]; ok {
			continue
		}
		vm.expectCTPorts(fmt.Sprintf("x%d:%d", opIndex, slot), ct, limbs, N)
	}
	// A program RESULT is pinned whether or not a declared edge also consumes it:
	// the hand-off binds the proofs to each other, not to the ciphertext the client
	// decrypts (see recordBoundaryShape). A non-result nothing consumes is kept as
	// before -- it is the net the verifier will otherwise report UNPINNED.
	if _, isResult := vm.resultIndexOf(opIndex, dst); isResult || !vm.isProducer[opIndex] {
		vm.expectCTPorts(fmt.Sprintf("v%d", opIndex), out, limbs, N)
	}
}

// expectCTPorts records one ciphertext's per-(component, limb) ports under `stem`,
// the net name up to the component -- "x<op>:<slot>" or "v<op>". Values are
// exactly dumpCT's read, ct.Value[comp].Coeffs[limb][0..N), which is what the
// board's port slices.
func (vm *VM) expectCTPorts(stem string, ct *rlwe.Ciphertext, limbs []int, N int) {
	for comp := 0; comp < len(ct.Value); comp++ {
		coeffs := ct.Value[comp].Coeffs
		for _, l := range limbs {
			if l >= len(coeffs) {
				continue
			}
			vm.exp.add(fmt.Sprintf("%s.%d@%d", stem, comp, l), pairsOf(coeffs[l], N))
		}
	}
}
