package main

// Endpoint expectations: the file `vfhe_verify_tool --expect` pins CONSTANT nets
// against.
//
// A public constant is a value a board reads out of its STATEMENT rather than out
// of its KEY, so one CRS serves every value of it and no proof says which was used
// (ChainVerifier.h's `k` nets). The EvalMod plaintexts are exactly that: the
// Chebyshev / arcsine coefficients and the double-angle constant enter prove_plainop
// as the `pt` port, the verifier SEES them, and until now had nothing to compare
// them against -- a server that swaps a coefficient produces a proof that verifies
// against a statement nobody checks. Constant nets have a single member by
// construction (nothing else lands on them), so they cannot be bound by agreement
// between proofs; they have to be pinned from outside.
//
// The values come from the plan probe itself, which is the correct provenance and
// not a circularity: the probe runs at SETUP time from the parameters and the
// PUBLIC bootstrapping keys, before any server input exists, and the EvalMod
// schedule is data-independent -- levels and scales are fixed by the parameters, so
// any input walks the same ops with the same (coefficient, scale, level) triples.
// The plaintext recorded here is the engine's own encoding of the public
// coefficient (the "lo_ptref" reference region), the same derivation
// EmitEvalModPlaintexts uses, so the two cannot drift apart.
//
// Net names are addressed by the sub-op numbering (bootstrapSubOp): a constant of
// manifest line `i` at limb `l` is "k<subop>:pt@<l>", exactly as ChainVerifier
// renders it.

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// ---------------------------------------------------------------------------
// WHO PRODUCES WHAT. An unconstrained net has to be pinned from outside, and each
// class has a DIFFERENT authority. None of them may come from the prover's own
// statement, which is what --dump-endpoints hands you.
//
//	bootstrap constants  this file. The EvalMod plaintexts, from the PLAN PROBE:
//	                     setup-time, from the parameters and the public keys,
//	                     before any server input exists.
//	evaluation keys      evk_expect.go, from the client's own rlk / Galois keys.
//	                     Digested (PortClass::Global), so one record per
//	                     (key, digit, component, factor) rather than N values.
//	inputs / outputs /   endpoint_expect.go, from the ciphertext the client
//	plaintext constants   encrypted, the one it gets back, and its own encoding
//	                     of the program's declared weights.
//
// Two classes need NO producer, and are stronger for it: `invq`, `qlast` and
// `invp` are pure functions of the prime chain, so vfhe_verify_tool RECOMPUTES
// them; and a region member's result that a sibling member consumes is aliased
// onto that operand inside the board, so the R1CS binds it.
//
// The plaintext class carries one standing hazard: .cst holds raw float64 vectors
// (bytecode.go parseConstData), so the RNS residues only exist after CKKS encoding
// at the scale and level the compiler assigned. That encoding must come from the
// CLIENT's encoder and never be re-implemented in the compiler -- a second encoder
// that drifts from Lattigo's fails honest runs, and the tempting "fix" is to match
// the server, which voids the whole check.
//
// Values are (lo, hi) per field element via pairsOf, in statement order, and the
// manifest is written by writeExpectations below -- both already cross-checked
// against vfhe/ExpectFile.h by expect_gen_test.go.
// ---------------------------------------------------------------------------

// expectRec is one endpoint expectation: a net name and the RAW word stream the
// net must carry -- (lo, hi) per field element, in statement order, exactly as
// ChainVerifier stores it. Raw rather than "one word per element" because a
// digested net (PortClass::Global) holds four words that are not elements at all,
// and giving both forms one representation is what keeps the file format single.
type expectRec struct {
	net  string
	vals []uint64 // (lo, hi) pairs, or a 4-word digest
}

// pairsOf interleaves residues with a zero high word: an RNS residue is < 2^64, so
// the high half of its canonical form is always zero.
func pairsOf(residues []uint64, n int) []uint64 {
	out := make([]uint64, 2*n)
	for i := 0; i < n && i < len(residues); i++ {
		out[2*i] = residues[i]
	}
	return out
}

// digestOf is the Go half of vfhe::digest_values (include/vfhe/Sha256.h): SHA-256
// over the raw word stream, each word little-endian, folded into 4 little-endian
// u64. The two must agree word for word or every digested endpoint reports
// MISMATCH -- which is why both sides carry fixed vectors for it.
func digestOf(raw []uint64) []uint64 {
	h := sha256.New()
	var b [8]byte
	for _, v := range raw {
		binary.LittleEndian.PutUint64(b[:], v)
		h.Write(b[:])
	}
	sum := h.Sum(nil)
	out := make([]uint64, 4)
	for w := 0; w < 4; w++ {
		out[w] = binary.LittleEndian.Uint64(sum[w*8:])
	}
	return out
}

// expectMagic must match vfhe_verify_tool.cpp's kExpectMagic.
var expectMagic = [8]byte{'V', 'F', 'H', 'E', 'X', 'P', 'C', 1}

// writeExpectations writes the binary expectation manifest:
//
//	magic "VFHEXPC\1" | u32 count | { u32 name_len, name, u64 nvals, u64[2*nvals] }*
//
// Values are (lo, hi) pairs of each element's canonical residue. Binary rather
// than the text form because these are per-coefficient over the whole ring: a
// degree-2^16 plaintext is 65536 elements per limb, and hex would be both large
// and slow to parse for no benefit -- nothing reads this file by eye.
func writeExpectations(path string, recs []expectRec) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	if _, err := w.Write(expectMagic[:]); err != nil {
		return err
	}
	var u32 [4]byte
	var u64 [8]byte
	binary.LittleEndian.PutUint32(u32[:], uint32(len(recs)))
	if _, err := w.Write(u32[:]); err != nil {
		return err
	}
	for _, r := range recs {
		binary.LittleEndian.PutUint32(u32[:], uint32(len(r.net)))
		if _, err := w.Write(u32[:]); err != nil {
			return err
		}
		if _, err := w.WriteString(r.net); err != nil {
			return err
		}
		// nvals counts ELEMENTS; the stream is two words each.
		binary.LittleEndian.PutUint64(u64[:], uint64(len(r.vals)/2))
		if _, err := w.Write(u64[:]); err != nil {
			return err
		}
		for _, v := range r.vals {
			binary.LittleEndian.PutUint64(u64[:], v)
			if _, err := w.Write(u64[:]); err != nil {
				return err
			}
		}
	}
	return w.Flush()
}

// readExpectations reads a manifest back. The client writes the file in two passes --
// the setup probe pins the evaluation keys and the plaintext constants, and the
// post-run boundary pass adds the ciphertexts it sent and got back -- and the second
// pass has to start from the first's records so ONE file carries the whole pinning.
// (vfhe_verify_tool takes a single --expect path, and an expectation naming a net that
// is not an endpoint is itself an error, so two files cannot simply both be passed.)
//
// Mirrors writeExpectations exactly; a short or malformed file is an error rather than
// a partial read, because silently returning the records that happened to parse would
// drop pins and report them as [UNPINNED].
func readExpectations(path string) ([]expectRec, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < len(expectMagic)+4 || !bytes.Equal(b[:len(expectMagic)], expectMagic[:]) {
		return nil, fmt.Errorf("%s: not an expectation manifest", path)
	}
	off := len(expectMagic)
	n := binary.LittleEndian.Uint32(b[off:])
	off += 4
	recs := make([]expectRec, 0, n)
	for i := uint32(0); i < n; i++ {
		if off+4 > len(b) {
			return nil, fmt.Errorf("%s: truncated at record %d", path, i)
		}
		nl := int(binary.LittleEndian.Uint32(b[off:]))
		off += 4
		if off+nl+8 > len(b) {
			return nil, fmt.Errorf("%s: truncated in record %d", path, i)
		}
		net := string(b[off : off+nl])
		off += nl
		nv := int(binary.LittleEndian.Uint64(b[off:]))
		off += 8
		// nvals counts ELEMENTS; the stream is two words each.
		if nv < 0 || off+nv*16 > len(b) {
			return nil, fmt.Errorf("%s: record %d (%s) runs past the end", path, i, net)
		}
		vals := make([]uint64, nv*2)
		for j := range vals {
			vals[j] = binary.LittleEndian.Uint64(b[off+j*8:])
		}
		off += nv * 16
		recs = append(recs, expectRec{net: net, vals: vals})
	}
	return recs, nil
}

// expectSet accumulates the records for one output file, deduped by net.
//
// One per PRODUCER, not one global: the bootstrap plan probe (modupSink) and the
// main run (VM) walk different op sets, in different processes, and each writes its
// own manifest. Sharing the type is what keeps the dedup rule and the file format
// from drifting between them.
type expectSet struct {
	path string         // HECATE_EXPECT_OUT; "" = collect nothing
	recs []expectRec    // CONSTANT nets and the values they must carry
	seen map[string]int // net -> index in recs
	bad  bool           // HECATE_EXPECT_NEGTEST already fired (one record, once)
}

// negtestPattern is the SOUNDNESS SELF-TEST: HECATE_EXPECT_NEGTEST corrupts one
// word of the first record whose net contains its value ("1" or any other string
// with no ':' matches the first record of all), which is exactly what a
// substituted key, weight or ciphertext looks like from the verifier's side. An
// honest run must then be REJECTED with a [MISMATCH] on that net. A pin that has
// only ever agreed proves nothing -- it agrees just as happily when it is reading
// the wrong thing, or nothing at all.
func negtestPattern() (string, bool) {
	v, ok := os.LookupEnv("HECATE_EXPECT_NEGTEST")
	if !ok || v == "" || v == "0" {
		return "", false
	}
	if v == "1" {
		return "", true // match anything: corrupt the first record recorded
	}
	return v, true
}

// want reports whether an expectation file was asked for. Collecting the records
// costs a full copy of every pinned value, so it stays off unless a file is going
// to be written.
func (e *expectSet) want() bool { return e.path != "" }

// add records one expectation, DEDUPED by net.
//
// Dedup is the point of a key-derived net, not an optimisation: one Galois element
// is used by many rotations across the giant steps, so the same evk slice is
// recorded thousands of times and the file would otherwise carry thousands of
// identical records for a net that has exactly one value.
//
// A repeat that DISAGREES is reported and the first value kept. It should be
// impossible -- the same key slice at the same prime is the same bytes -- so it
// means the net name does not identify the value it claims to, and every proof on
// that net would then conflict at verify time for a reason the run itself already
// knew.
func (e *expectSet) add(net string, vals []uint64) {
	if e.seen == nil {
		e.seen = map[string]int{}
	}
	if i, ok := e.seen[net]; ok {
		prev := e.recs[i].vals
		same := len(prev) == len(vals)
		for j := 0; same && j < len(prev); j++ {
			same = prev[j] == vals[j]
		}
		if !same {
			fmt.Fprintf(os.Stderr,
				"[expect] net %s recorded twice with DIFFERENT values -- the net name "+
					"does not identify its value; keeping the first\n", net)
		}
		return
	}
	if pat, on := negtestPattern(); on && !e.bad && len(vals) > 0 &&
		strings.Contains(net, pat) {
		e.bad = true
		vals = append([]uint64(nil), vals...)
		vals[0] ^= 1
		fmt.Fprintf(os.Stderr,
			"[expect] NEGTEST: corrupting one word of %s -- verify MUST report "+
				"[MISMATCH] on it and REJECT\n", net)
	}
	e.seen[net] = len(e.recs)
	e.recs = append(e.recs, expectRec{net: net, vals: vals})
}

// flush writes the manifest, or reports why there is nothing to write. An empty
// set is NOT an error -- a program with no key-switch and no plaintext operand has
// no constants to pin -- but it is the difference between a pinned run and an
// unpinned one, so it never passes silently. `what` names the producer in the log.
func (e *expectSet) flush(what string) error {
	if !e.want() {
		return nil
	}
	if len(e.recs) == 0 {
		fmt.Fprintf(os.Stderr,
			"[expect] WARNING: %s pinned no endpoints; whatever the prover presents "+
				"for them stands unchecked\n", what)
		return nil
	}
	if err := writeExpectations(e.path, e.recs); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "[expect] %s pinned %d endpoint(s) -> %s\n", what,
		len(e.recs), e.path)
	return nil
}

func (s *modupSink) addExpect(net string, vals []uint64) { s.exp.add(net, vals) }

// expectPlaintext records the `pt` port of the manifest line just written by
// appendCtosManifest, for every limb that line actually proves.
//
// `line` is the BUFFER's sub-op index (noteSubOp), not a line number: one logical
// op can write several manifest lines and they share an index. `limbs` are the
// limb numbers of the (limb, topo)
// pairs on the line -- NOT 0..L-1: a limb whose prime is absent from the catalog
// gets no pair, hence no proof, hence no net to pin, and a record for it would be
// reported as an expectation for a net that does not exist.
func (s *modupSink) expectPlaintext(line int, limbs []int, pt [][]uint64, N int) {
	if !s.wantExpect() {
		return
	}
	op := bootstrapSubOp(line)
	for _, l := range limbs {
		if l >= len(pt) || pt[l] == nil {
			continue
		}
		s.addExpect(fmt.Sprintf("k%d:pt@%d", op, l), pairsOf(pt[l], N))
	}
}

// expectZeroOperand pins a board operand that is IDENTICALLY ZERO by construction.
//
// A zero operand is not a hand-off: no proof produces a zero, so it can never bind
// to a producer, and it lands as a dangling `x<op>:<slot>` INPUT endpoint. Left
// unpinned that is both a REJECT and a real hole -- the port is a public input the
// board reads and no constraint fixes, so a prover could put something else there
// and the inner sum would honestly compute with it.
//
// It is pinnable precisely because it is structural. The BSGS diagonal-0 operand in
// the P basis is exactly zero for every input (the operand is P*c, and P*c === 0
// mod every P_v), so the probe's observation is the value every run carries. And
// "the probe saw exactly zero" is a sound way to RECOGNISE that: these are N
// pseudorandom residues under a randomised encryption, so an accidental all-zero
// polynomial has negligible probability -- an observed zero is a structural zero.
//
// The net name mirrors ChainVerifier's for an `in` port with no indexed producer,
// which is what expectCTPorts builds for the program's own inputs:
// "x<op>:<slot>.<comp>@<limb>".
func (s *modupSink) expectZeroOperand(subOp, slot, ctSize, limb, N int) {
	if !s.wantExpect() {
		return
	}
	zero := make([]uint64, N)
	for c := 0; c < ctSize; c++ {
		s.addExpect(fmt.Sprintf("x%d:%d.%d@%d", bootstrapSubOp(subOp), slot, c, limb),
			pairsOf(zero, N))
	}
}

// expectZeroPortsOf pins every (component, limb) of ONE board operand that is
// identically zero, reading the values straight out of the captured region.
//
// The general form of expectZeroOperand, for the operands whose zeroness is
// per-slice rather than whole: ModUp's HOISTED key-switch writes its c_in as zero
// for every component (the hoisted product has no c0 term to add), and a linear op
// can carry a zero operand for the same structural reason.
//
// Only limbs whose prime is CATALOG-BOUND are pinned. A limb with no slot is never
// dispatched, so it has no proof, no port and no net -- a record for it would be an
// expectation for a net nobody presents, which the verifier reports as [UNKNOWN]
// and rejects just as loudly as a missing one.
func (s *modupSink) expectZeroPortsOf(subOp, slot int, region string, ctSize, limbs, N int) {
	if !s.wantExpect() || s.vm == nil {
		return
	}
	s.vm.ensurePrimeToSlot()
	Q := s.vm.btpEval.BootstrappingParameters.Q()
	for l := 0; l < limbs && l < len(Q); l++ {
		if _, ok := s.vm.primeToSlot[Q[l]]; !ok {
			continue
		}
		for c := 0; c < ctSize; c++ {
			v := s.m[msKey(region, c*limbs+l)]
			if !allZero(v) {
				continue
			}
			s.addExpect(fmt.Sprintf("x%d:%d.%d@%d", bootstrapSubOp(subOp), slot, c, l),
				pairsOf(v, N))
		}
	}
}

func (s *modupSink) wantExpect() bool { return s.exp.want() }

// expectEvk records digest expectations for the evaluation-key ports of one split
// key-switch's DIGIT boards -- the `g:evk[...]` nets (PortClass::Global).
//
// One record per (topology key, digit, component, factor), NOT per proof. That is
// the whole point of keying the net by the value: 5,624 MPKSD proofs read a few
// hundred distinct key slices between them, so pinning costs a few hundred records
// instead of one per proof, and each is 32 bytes rather than the megabyte of
// residues an N=2^16 evk slice actually is.
//
// The digest input mirrors the prover exactly: the C++ board fills evk from
// `((i*ctOut + k)*F + fi)*N` of the same buffer this sink assembles, as
// FieldT(uint64), so the observed canonical form is (residue, 0) per coefficient.
//
// `pairs` is the (limb, topology_key) list ksFactorPairs produced for this line --
// taken rather than rebuilt so the net names cannot drift from the manifest, and so
// factors with no catalog slot (no proof, hence no net) are skipped the same way.
func (s *modupSink) expectEvk(prefix string, pairs []string, di, ctOut, F, N int) {
	if !s.wantExpect() {
		return
	}
	for j := 0; j+1 < len(pairs); j += 2 {
		fi, err := strconv.Atoi(pairs[j])
		if err != nil {
			continue
		}
		topo := pairs[j+1]
		for k := 0; k < ctOut; k++ {
			v := s.m[msKey(prefix+"evk", (di*ctOut+k)*F+fi)]
			if v == nil {
				continue
			}
			s.addExpect(fmt.Sprintf("g:evk[%s].d%d.%d@%d", topo, di, k, fi),
				digestOf(pairsOf(v, N)))
		}
	}
}

// expectLinTransDiagonals records digest expectations for the DFT diagonals of one
// BSGS inner-sum proof -- the `g:w[...]` nets (PortClass::Global).
//
// The diagonals used to be BAKED into the constraint coefficients, so the CRS was
// the commitment to them: a prover that applied a different decoding matrix simply
// could not produce a proof under that key. Making them a public input is what
// collapses 804 keys at N=2^16 into one blueprint per baby-step count -- but it
// hands the prover a value nothing constrains, and the DFT is the bootstrap's
// decoding matrix. Unpinned, substituting it is a total break, so this is not
// bookkeeping: it restores exactly the binding the baked coefficients provided.
//
// Keyed by the topology key, which carries the matrix step and giant step, so each
// distinct diagonal set gets its own net and every proof applying that set must
// agree on it.
func (s *modupSink) expectLinTransDiagonals(topo string, limb, K int, w [][]uint64, N int) {
	if !s.wantExpect() {
		return
	}
	for k := 0; k < K && k < len(w); k++ {
		if w[k] == nil {
			continue
		}
		s.addExpect(fmt.Sprintf("g:w[%s].%d@%d", topo, k, limb), digestOf(pairsOf(w[k], N)))
	}
}
