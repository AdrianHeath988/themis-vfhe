package main

// Public-constants generation for the CRS generator.
//
// Four boards bake, or take as a public input, a value that is NOT ciphertext
// data: the CoeffsToSlots/SlotsToCoeffs DFT diagonals (LinearTransform_gadget),
// the giant-step automorphism index maps (PermuteAccumulate_gadget), the
// plaintext each EvalMod scalar op applies (prove_plainop), and the evaluation
// key the key-switch MAC multiplies by (KeyswitchMAC_gadget). Every one of them
// is determined by the FHE parameters and the published bootstrapping keys alone.
//
// Until now the prover learned all four FROM THE TRACE and, under
// HECATE_PUBCONST_WRITE, wrote what it saw into the manifest — so the manifest
// was trust-on-first-use: it recorded whatever the first proving run happened to
// present, which is exactly the value a dishonest prover would like to choose.
// A constant the verifier cannot recompute is not a public constant.
//
// The four Emit* functions below close that. Each derives its payload from
// parameters and public keys ONLY:
//
//   EmitLinTransDiagonals  <- eval.C2SDFTMatrix / eval.S2CDFTMatrix
//   EmitPermAccumIdx       <- the giant-step Galois elements + N
//   EmitEvalModPlaintexts  <- eval.Mod1Parameters, via the real schedule on a
//                             ZERO ciphertext (the schedule is data-independent)
//   EmitEvkDigest          <- the serialized public EvaluationKeys
//
// None of them reads a trace, opens a dump dir, or touches the secret key. Run
// them before CRS generation (which needs the diagonals and the index maps to
// build the R1CS at all) and the manifest becomes an input to the setup rather
// than a recording of a run.

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/circuits/ckks/dft"
	ltckks "github.com/tuneinsight/lattigo/v6/circuits/ckks/lintrans"
	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Manifest payload kinds — must match vfhe::PubConstKind (include/vfhe/PublicConstants.h).
const (
	pcLinTransDiagonals = 0
	pcPermAccumIdx      = 1
	pcMpHeader          = 2
	pcMpRotIdx          = 3
	pcEvalModPlaintext  = 4
	pcEvkDigest         = 5
)

// pcBackend is the manifest namespace subdirectory. Must match
// vfhe::backend_name(BackendKind::Lattigo), which the prover puts in
// g_crs_backend_name and pubconst_path() interpolates.
const pcBackend = "Lattigo"

const (
	pcMagic   = uint32(0x50554243) // "PUBC"
	pcVersion = uint32(1)
)

// pubConstWrite writes one manifest entry in the exact on-disk layout
// vfhe::pubconst_read expects: a packed little-endian header then count*N
// uint64. Atomic via write-to-tmp + rename, so a concurrent reader never sees a
// half-written entry.
func pubConstWrite(dir, key string, kind uint32, count, n int, data []uint64) error {
	if len(data) != count*n {
		return fmt.Errorf("pubconst %s: have %d values, header declares %d*%d",
			key, len(data), count, n)
	}
	outDir := filepath.Join(dir, pcBackend)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	var buf bytes.Buffer
	for _, v := range []uint32{pcMagic, pcVersion, kind, uint32(count), uint32(n), 0} {
		if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
			return err
		}
	}
	raw := make([]byte, 8*len(data))
	for i, v := range data {
		binary.LittleEndian.PutUint64(raw[i*8:], v)
	}
	buf.Write(raw)

	path := filepath.Join(outDir, key+".pubconst")
	tmp := fmt.Sprintf("%s.tmp.%d", path, os.Getpid())
	if err := os.WriteFile(tmp, buf.Bytes(), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// pubConstWriteOnce is vfhe::pubconst_write_once: write the entry if absent, and if
// present require it to be BYTE-IDENTICAL -- the store is never overwritten, so an
// entry, once written at setup, is what every later reader is held to.
func pubConstWriteOnce(dir, key string, kind uint32, count, n int, data []uint64) error {
	path := filepath.Join(dir, pcBackend, key+".pubconst")
	if old, err := os.ReadFile(path); err == nil {
		var want bytes.Buffer
		for _, v := range []uint32{pcMagic, pcVersion, kind, uint32(count), uint32(n), 0} {
			_ = binary.Write(&want, binary.LittleEndian, v)
		}
		raw := make([]byte, 8*len(data))
		for i, v := range data {
			binary.LittleEndian.PutUint64(raw[i*8:], v)
		}
		want.Write(raw)
		if !bytes.Equal(old, want.Bytes()) {
			return fmt.Errorf("pubconst %s: the store already holds a DIFFERENT value "+
				"(entries are write-once)", key)
		}
		return nil
	}
	return pubConstWrite(dir, key, kind, count, n, data)
}

// pubConstShapeKey mirrors vfhe::pubconst_shape_key (PublicConstants.h).
func pubConstShapeKey(op string, L, nP, k int, variant string) string {
	key := fmt.Sprintf("%s__L%d__P%d__k%d", op, L, nP, k)
	if variant != "" {
		key += "__" + variant
	}
	return key
}

// pubConstKey mirrors vfhe::pubconst_key. The field slot is the prime as a
// decimal string, which is what the prover produces from Params::p_int.
func pubConstKey(op string, prime uint64, stepKey uint32, count int) string {
	return op + "__" + strconv.FormatUint(prime, 10) +
		"__step" + strconv.FormatUint(uint64(stepKey), 10) +
		"__n" + strconv.Itoa(count)
}

// ---------------------------------------------------------------------------
// Structural step keys
// ---------------------------------------------------------------------------
//
// The manifest key carries a step_key that must address the SAME entry from two
// directions: the prover, walking the trace, and this generator, walking the
// parameters. It therefore has to be a function of the position in the
// transform — (stage, matrix step, giant step) — and nothing else.
//
// It used to be a running counter incremented once per emitted proof, which is
// not addressable from here: the prover skips (step, gs) pairs whose level is
// below the limb being proved, so the counter depends on which limb the pass was
// for. Two proofs of the same giant step at different limbs would disagree about
// its step_key. These pack the position instead.

func pcPfxFlag(pfx string) uint32 {
	if pfx == "s2c" {
		return 1
	}
	return 0
}

// pcLinTransStepKey packs (stage, matrix step, giant step). Bounds match the
// capture-side packing limits (rtLtMaxGS giant steps, < 256 matrix steps).
func pcLinTransStepKey(pfx string, step, gs int) uint32 {
	return pcPfxFlag(pfx)<<16 | uint32(step&0xFF)<<8 | uint32(gs&0xFF)
}

// pcPermAccumStepKey packs (stage, matrix step): the giant-step accumulate is
// per matrix step, not per giant step.
func pcPermAccumStepKey(pfx string, step int) uint32 {
	return pcPfxFlag(pfx)<<16 | uint32(step&0xFF)
}

// pcEvalModStepKey packs (EvalMod call, op index within the call). The bootstrap
// runs EvalMod twice (ctReal, ctImag) and the capture separates them by a fixed
// TraceStep stride, so the call index has to be part of the key.
func pcEvalModStepKey(call, op int) uint32 {
	return uint32(call&0xFF)<<16 | uint32(op&0xFFFF)
}

// ---------------------------------------------------------------------------
// 1. DFT diagonals  (LinearTransform_gadget: out = sum_k in_k * w_k)
// ---------------------------------------------------------------------------

// EmitLinTransDiagonals writes the plaintext diagonals of every BSGS giant step
// of both homomorphic DFTs, one manifest entry per (stage, step, giant step,
// prime).
//
// The board bakes w into its constraint coefficients, so these ARE the CRS: with
// them the generator can build the R1CS with no trace at all, and on the prove
// path the same entries are what the trace is checked against.
//
// The emitted form matches the capture exactly (lintrans_traced.go
// emitLinTransInner): Lattigo multiplies with MulCoeffsMontgomeryLazy against a
// Montgomery-form diagonal, so the Montgomery factor cancels and the value the
// gadget proves over is IMForm(diag) reduced to a canonical residue. Diagonal di
// of giant step j is Vec[j+index[j][di]] — the same j+i indexing the evaluator
// uses. Both RNS bases are emitted: the Q diagonals and the P diagonals (the P
// half feeds the giant-step key-switch, and the board proves the inner sum over
// the full QP basis).
func EmitLinTransDiagonals(eval *bootstrapping.Evaluator, dir string) (int, error) {
	n := 0
	for _, m := range []struct {
		pfx string
		mat dft.Matrix
	}{{"c2s", eval.C2SDFTMatrix}, {"s2c", eval.S2CDFTMatrix}} {
		for step, lt := range m.mat.Matrices {
			index := bsgsIndex(lt)
			ringQP := eval.BootstrappingParameters.RingQP().AtLevel(lt.LevelQ, lt.LevelP)
			for gs, j := range sortedGiantSteps(index) {
				diags := index[j]
				k := pcLinTransStepKey(m.pfx, step, gs)
				w, err := pcDiagonals(ringQP, lt.Vec, j, diags)
				if err != nil {
					return n, err
				}
				c, err := pcWriteDomains(dir, "lineartransform", k, len(diags),
					eval.BootstrappingParameters, lt.LevelQ, lt.LevelP, w,
					pcLinTransDiagonals)
				if err != nil {
					return n, err
				}
				n += c
			}
		}
	}
	return n, nil
}

// pcDiagonals de-Montgomerises and canonicalises the diagonals of one giant step,
// returning them as [K] ringqp.Poly-shaped residue rows (Q rows then P rows are
// split by pcWriteDomains).
func pcDiagonals(ringQP ringqp.Ring, vec map[int]ringqp.Poly, j int,
	diags []int) ([]ringqp.Poly, error) {
	out := make([]ringqp.Poly, len(diags))
	for di, i := range diags {
		src, ok := vec[j+i]
		if !ok {
			return nil, fmt.Errorf("lintrans diagonal %d (j=%d, i=%d) absent from the matrix", di, j, i)
		}
		w := ringQP.NewPoly()
		ringQP.IMForm(src, w)
		ringQP.Reduce(w, w)
		out[di] = w
	}
	return out, nil
}

// pcWriteDomains writes one manifest entry per prime of the Q basis and per prime
// of the P basis: the board is per-field, so each prime gets its own copy of the
// rows at that limb. Returns the number of entries written.
func pcWriteDomains(dir, op string, stepKey uint32, count int, params ckks.Parameters,
	levelQ, levelP int, rows []ringqp.Poly, kind uint32) (int, error) {
	N := params.N()
	written := 0
	emit := func(primes []uint64, limbs int, pick func(r ringqp.Poly, l int) []uint64) error {
		for l := 0; l < limbs && l < len(primes); l++ {
			flat := make([]uint64, count*N)
			for di := 0; di < count; di++ {
				copy(flat[di*N:(di+1)*N], pick(rows[di], l))
			}
			if err := pubConstWrite(dir, pubConstKey(op, primes[l], stepKey, count),
				kind, count, N, flat); err != nil {
				return err
			}
			written++
		}
		return nil
	}
	if err := emit(params.Q(), levelQ+1, func(r ringqp.Poly, l int) []uint64 {
		return r.Q.Coeffs[l]
	}); err != nil {
		return written, err
	}
	if levelP >= 0 {
		if err := emit(params.P(), levelP+1, func(r ringqp.Poly, l int) []uint64 {
			return r.P.Coeffs[l]
		}); err != nil {
			return written, err
		}
	}
	return written, nil
}

// sortedGiantSteps returns the BSGS giant-step keys in the order the evaluator
// walks them (utils.GetSortedKeys), which is what defines the `gs` counter the
// capture and the step key both use.
func sortedGiantSteps(index map[int][]int) []int {
	keys := make([]int, 0, len(index))
	for j := range index {
		keys = append(keys, j)
	}
	sort.Ints(keys)
	return keys
}

// ---------------------------------------------------------------------------
// 2. Giant-step automorphism index maps  (PermuteAccumulate_gadget)
// ---------------------------------------------------------------------------

// EmitPermAccumIdx writes the automorphism index map of every giant step of both
// DFTs: idx_g[m], the permutation AutomorphismNTTWithIndex applies when the
// giant-step result is accumulated into the matrix-step output
// (out[c][m] = sum_g cqp_g[c][idx_g[m]]).
//
// The board bakes idx into its variable SELECTION, so like the diagonals it is
// part of the CRS identity. It is a pure function of the giant step's Galois
// element and N — GaloisElement(j) for j != 0, and the identity for j == 0 (the
// evaluator special-cases that giant step rather than rotating by 1).
//
// The permutation is position-based and therefore identical across every RNS
// limb, but the manifest is keyed per field because the board is; the same rows
// are written for each prime of the step's Q basis.
func EmitPermAccumIdx(eval *bootstrapping.Evaluator, dir string) (int, error) {
	params := eval.BootstrappingParameters
	N := params.N()
	nthRoot := params.RingQ().NthRoot()
	n := 0
	for _, m := range []struct {
		pfx string
		mat dft.Matrix
	}{{"c2s", eval.C2SDFTMatrix}, {"s2c", eval.S2CDFTMatrix}} {
		for step, lt := range m.mat.Matrices {
			index := bsgsIndex(lt)
			giants := sortedGiantSteps(index)
			flat := make([]uint64, len(giants)*N)
			for gs, j := range giants {
				row := flat[gs*N : (gs+1)*N]
				if j == 0 {
					for x := 0; x < N; x++ {
						row[x] = uint64(x)
					}
					continue
				}
				idx, err := ring.AutomorphismNTTIndex(N, nthRoot, params.GaloisElement(j))
				if err != nil {
					return n, fmt.Errorf("permaccum idx (%s step %d, j=%d): %w", m.pfx, step, j, err)
				}
				copy(row, idx)
			}
			key := pcPermAccumStepKey(m.pfx, step)
			// Every field the accumulate board is built in: the step's Q primes AND
			// its P primes (the giant-step accumulate runs in QP; its P half feeds
			// the final ÷P mod-down's P factors and is proved per P prime too).
			primes := append([]uint64{}, params.Q()[:min(lt.LevelQ+1, len(params.Q()))]...)
			if lt.LevelP >= 0 {
				primes = append(primes, params.P()[:min(lt.LevelP+1, len(params.P()))]...)
			}
			for _, q := range primes {
				if err := pubConstWrite(dir,
					pubConstKey("permaccum", q, key, len(giants)),
					pcPermAccumIdx, len(giants), N, flat); err != nil {
					return n, err
				}
				n++
			}
		}
	}
	return n, nil
}

// ---------------------------------------------------------------------------
// 3. EvalMod scalar-op plaintexts  (prove_plainop's `pt` public input)
// ---------------------------------------------------------------------------

// EmitEvalModPlaintexts writes, for every scalar op in the homomorphic modular
// reduction, the plaintext that op applies: the change-of-variable offset, each
// Chebyshev (and arcsine) coefficient the Paterson-Stockmeyer evaluation folds
// in, and the double-angle's -sqrt(2pi) constant.
//
// This is the "Chebyshev-coefficient binding" the prover previously left open.
// prove_plainop already puts the plaintext in the public statement, so the
// verifier SEES it — but with nothing to compare it against, a prover that swaps
// in a different coefficient produces a proof that verifies against a statement
// nobody checks. These entries are that something.
//
// Derivation. The coefficients are public (Mod1Parameters), but the plaintext is
// the coefficient ENCODED at the op's scale and level, and those come from the
// evaluation schedule — the double-angle scale ladder, the Paterson-Stockmeyer
// split, the rescale after each squaring. Rather than re-deriving that schedule
// (and re-deriving it wrongly the first time the library changes), we run the
// real one on a ZERO ciphertext. The schedule is data-independent: levels and
// scales are fixed by the parameters, so a zero input walks exactly the same ops
// with exactly the same (coefficient, scale, level) triples as a real one, and
// the engine's own encoder produces the plaintext. Nothing prover-supplied
// enters, and the values match the prove path by construction rather than by a
// re-implementation that has to be kept in sync.
func EmitEvalModPlaintexts(eval *bootstrapping.Evaluator, dir string) (int, error) {
	params := eval.BootstrappingParameters
	sink := &pcPlaintextSink{}
	n := 0
	// Two calls: the bootstrap evaluates EvalMod on ctReal and, under dense
	// packing, again on ctImag. Both walk the identical schedule, so one probe
	// yields both — but they are keyed separately because the capture separates
	// them (the +50 TraceStep stride) and a future schedule change could diverge.
	probe := ckks.NewCiphertext(params, 1, eval.Mod1Parameters.LevelQ)
	probe.Scale = params.DefaultScale()
	probe.IsNTT = true

	eval.Mod1Evaluator.TraceSink = sink
	eval.Mod1Evaluator.TraceStep = 0
	_, err := eval.Mod1Evaluator.EvaluateNew(probe)
	eval.Mod1Evaluator.TraceSink = nil
	if err != nil {
		return 0, fmt.Errorf("EvalMod probe on a zero ciphertext: %w", err)
	}
	if len(sink.ops) == 0 {
		return 0, fmt.Errorf("EvalMod probe captured no scalar ops")
	}

	Q := params.Q()
	calls := 1
	if eval.C2SDFTMatrix.LogSlots == params.LogMaxSlots() {
		calls = 2 // ctImag gets its own EvalMod, hence its own trace keys
	}
	for call := 0; call < calls; call++ {
		for op, pt := range sink.ops {
			key := pcEvalModStepKey(call, op)
			for l := 0; l < len(pt) && l < len(Q); l++ {
				if pt[l] == nil {
					continue
				}
				if err := pubConstWrite(dir,
					pubConstKey("evalmod_pt", Q[l], key, 1),
					pcEvalModPlaintext, 1, params.N(), pt[l]); err != nil {
					return n, err
				}
				n++
			}
		}
	}
	return n, nil
}

// pcPlaintextSink is a ring.TraceSink that keeps ONLY the independent plaintext
// reference each scalar op emits ("lo_ptref", one poly per limb, written by
// emitLinOp) and discards the ciphertext regions. Ops are recorded in emission
// order, which is the order the capture assigns its op ids.
type pcPlaintextSink struct {
	cur map[int][]uint64
	ops [][][]uint64 // [op][limb][coeff]
}

func (p *pcPlaintextSink) Poly(region string, idx int, vals []uint64) {
	switch region {
	case "lo_ptref":
		if p.cur == nil {
			p.cur = map[int][]uint64{}
		}
		p.cur[idx] = append([]uint64{}, vals...)
	case "lo_meta":
		// meta arrives last and closes the op. meta[1] = L (limb count),
		// meta[6] = 1 iff a reference was emitted (i.e. this is a scalar op).
		if len(vals) >= 7 && vals[6] == 1 && p.cur != nil {
			L := int(vals[1])
			rows := make([][]uint64, L)
			for l := 0; l < L; l++ {
				rows[l] = p.cur[l]
			}
			p.ops = append(p.ops, rows)
		}
		p.cur = nil
	}
}

func (p *pcPlaintextSink) Stage(region string, idx, stage int, vals []uint64) {}

// ---------------------------------------------------------------------------
// 4. Evaluation-key digest  (KeyswitchMAC_gadget's `evk` public input)
// ---------------------------------------------------------------------------

// EmitEvkDigest writes a SHA-256 digest over the serialized PUBLIC bootstrapping
// evaluation keys.
//
// Every key-switch board — relin, rotate, the multi-P bootstrap family — takes
// the key slice as a public input so the CRS stays key-agnostic. That makes the
// key part of each proof's statement, and leaves the verifier needing one
// addressable value to check those statements against; without it a prover can
// key-switch under a key of its own choosing and still verify. The digest is
// that anchor: one entry covering the whole published key set, which the
// verifier recomputes from the keys it already holds.
//
// The keys are serialized with Lattigo's own binary encoding and hashed in a
// fixed order, so the digest is reproducible by anyone with the public key set.
// It commits to the SET; binding an individual proof's evk slice to its key
// within that set is the per-proof check that consumes this entry.
func EmitEvkDigest(eval *bootstrapping.Evaluator, dir string) (int, error) {
	h := sha256.New()
	// Fixed order, each part length-prefixed so no concatenation ambiguity.
	add := func(tag string, m interface{ MarshalBinary() ([]byte, error) }) error {
		b, err := m.MarshalBinary()
		if err != nil {
			return fmt.Errorf("evk digest: marshal %s: %w", tag, err)
		}
		var hdr [8]byte
		binary.LittleEndian.PutUint64(hdr[:], uint64(len(b)))
		h.Write([]byte(tag))
		h.Write(hdr[:])
		h.Write(b)
		return nil
	}
	evk := eval.EvaluationKeys
	if evk == nil {
		return 0, fmt.Errorf("evk digest: the evaluator carries no evaluation keys")
	}
	if evk.EvkDenseToSparse != nil {
		if err := add("EvkDenseToSparse", evk.EvkDenseToSparse); err != nil {
			return 0, err
		}
	}
	if evk.EvkSparseToDense != nil {
		if err := add("EvkSparseToDense", evk.EvkSparseToDense); err != nil {
			return 0, err
		}
	}
	// The relinearization and Galois keys live in the embedded MemEvaluationKeySet,
	// which is a pointer — dereferencing its fields through a nil embed panics.
	if ks := evk.MemEvaluationKeySet; ks != nil {
		if ks.RelinearizationKey != nil {
			if err := add("RelinearizationKey", ks.RelinearizationKey); err != nil {
				return 0, err
			}
		}
		// Ascending Galois element, so the digest does not depend on map iteration
		// order (which Go deliberately randomises).
		els := make([]uint64, 0, len(ks.GaloisKeys))
		for el := range ks.GaloisKeys {
			els = append(els, el)
		}
		sort.Slice(els, func(a, b int) bool { return els[a] < els[b] })
		for _, el := range els {
			gk := ks.GaloisKeys[el]
			if gk == nil {
				continue
			}
			if err := add("GaloisKey/"+strconv.FormatUint(el, 10), gk); err != nil {
				return 0, err
			}
		}
	}

	sum := h.Sum(nil)
	limbs := make([]uint64, 4)
	for i := 0; i < 4; i++ {
		limbs[i] = binary.LittleEndian.Uint64(sum[i*8:])
	}
	if err := pubConstWrite(dir, pubConstKey("evk", 0, 0, 1), pcEvkDigest, 1, 4, limbs); err != nil {
		return 0, err
	}
	return 1, nil
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

// EmitAllPublicConstants runs the four emitters into `dir`, which becomes the
// HECATE_CRS_PUBCONST root the CRS generator and the prover read. Returns the
// per-emitter entry counts. Emitters are independent: one failing does not stop
// the others, so a run reports every problem rather than only the first.
func EmitAllPublicConstants(eval *bootstrapping.Evaluator, dir string) (map[string]int, error) {
	type job struct {
		name string
		run  func(*bootstrapping.Evaluator, string) (int, error)
	}
	counts := map[string]int{}
	var firstErr error
	for _, j := range []job{
		{"lineartransform", EmitLinTransDiagonals},
		{"permaccum", EmitPermAccumIdx},
		{"evalmod_pt", EmitEvalModPlaintexts},
		{"evk", EmitEvkDigest},
		{"program_ks", EmitProgramKeySwitchShapes},
	} {
		c, err := j.run(eval, dir)
		counts[j.name] = c
		if err != nil {
			fmt.Fprintf(os.Stderr, "[pubconst] %s: %v (%d entries written before the error)\n",
				j.name, err, c)
			if firstErr == nil {
				firstErr = fmt.Errorf("%s: %w", j.name, err)
			}
			continue
		}
		fmt.Fprintf(os.Stderr, "[pubconst] %s: %d entries\n", j.name, c)
	}
	return counts, firstErr
}

// EmitProgramKeySwitchShapes writes the multi-P shape constants of the PROGRAM's
// relinearizations (program_relin_multip.go): for every level L of the residual
// chain, the MpHeader [N, L, nP, d, Q[L], P[nP]] under mpks__L<L>__P<nP>__k<d> and the
// IDENTITY MpRotIdx under mpksidx__L<L>__P<nP>__k<d> (a relin does not permute).
// Both are pure functions of the parameters, and they are what the trace-free
// (crs_only) keygen builds the MPKSD/MPKSC boards from. Nothing is written for a
// single-special-prime chain, whose relin is the single-P board.
func EmitProgramKeySwitchShapes(eval *bootstrapping.Evaluator, dir string) (int, error) {
	params := eval.ResidualParameters
	nP := len(params.P())
	if nP < 2 {
		return 0, nil
	}
	N := params.N()
	Q, P := params.Q(), params.P()
	n := 0
	for L := 1; L <= len(Q); L++ {
		d := params.BaseRNSDecompositionVectorSize(L-1, nP-1)
		hdr := []uint64{uint64(N), uint64(L), uint64(nP), uint64(d)}
		hdr = append(hdr, Q[:L]...)
		hdr = append(hdr, P[:nP]...)
		if err := pubConstWrite(dir, pubConstShapeKey("mpks", L, nP, d, ""), pcMpHeader,
			1, len(hdr), hdr); err != nil {
			return n, err
		}
		idx := make([]uint64, N)
		for j := range idx {
			idx[j] = uint64(j)
		}
		if err := pubConstWrite(dir, pubConstShapeKey("mpksidx", L, nP, d, ""), pcMpRotIdx,
			1, N, idx); err != nil {
			return n, err
		}
		n += 2
	}
	return n, nil
}

// bsgsIndex reaches BSGSIndex through the base type: dft.Matrix holds
// ckks/lintrans.LinearTransformation, a defined type over the common one that
// forwards GaloisElements but not BSGSIndex.
func bsgsIndex(lt ltckks.LinearTransformation) map[int][]int {
	index, _, _ := lintrans.LinearTransformation(lt).BSGSIndex()
	return index
}

// ---------------------------------------------------------------------------
// 5. Bootstrap CRS key list
// ---------------------------------------------------------------------------
//
// Every bootstrap board used to resolve its key through the runtime FNV cache
// rather than a compile-time crs_id, so each proof was written with an
// `unplanned_` id naming no key on disk — and tools/vfhe_verify_tool.cpp counts
// those as unverifiable and REJECTS. The whole bootstrap proof set was therefore
// producing nothing a verifier could act on.
//
// The fix is the same one ckks.mulcc already uses: one MLIR op stands for several
// boards, each planned and verified in its own right, linked only by belonging to
// the same op. mulcc's expansion (multiply board + key-switch board) is small
// enough for the compiler to enumerate directly. A bootstrap's is not: the number
// of DFT matrix steps, the BSGS giant steps per step, the diagonals per giant
// step and the key-switch shapes all come out of Lattigo's parameter derivation,
// and re-deriving that in the MLIR pass would be a second implementation to keep
// in step with the first.
//
// So the compiler marks the op and this emitter enumerates the family, from the
// same parameter walk the public constants come from. It emits TOPOLOGY KEYS, not
// crs_ids: crs_id identity stays in one place (vfhe::crs_id_from_topology_key in
// CrsPlan.h), which is what keeps the generator and the prover from disagreeing
// about which key a board wants.
//
// Not emitted here, because they are already planned by the ordinary compiler
// path and their boards are shape-invariant: the EvalMod scalar ops (PMUL/PADD),
// its adds and multiplies, and every rescale.

// ---------------------------------------------------------------------------
// 6. The bootstrap PLAN, taken from a probe run
// ---------------------------------------------------------------------------

// firstOr is the first element of a prime list, or 0 for an empty one -- just so the
// refusal message can name a concrete prime to go look up.
func firstOr(v []uint64) uint64 {
	if len(v) == 0 {
		return 0
	}
	return v[0]
}

// EmitBootstrapPlan runs one bootstrap in PLAN-ONLY capture mode and leaves the
// dump manifest at `outPath`. That manifest is the plan: one line per proof the
// run would produce, each naming its buffer size, mod_count, aux and the
// (limb, topology_key) pairs it covers.
//
// WHY A PROBE RATHER THAN AN ENUMERATION. The verifier checks the artifact set
// against the plan in BOTH directions -- a planned key with no artifact is
// `missing`, an artifact for an unplanned op is `undeclared`, and either rejects.
// So an approximately-right plan is worth nothing, and a plan derived by walking
// the parameters and writing down what ought to be proved is approximately right
// at best: it has to model the BSGS decomposition, the split key-switch's digit
// count, which levels each matrix step runs at, and the EvalMod schedule. An
// earlier hand enumeration here undercounted by 3x, all of it in the split
// key-switch. A probe cannot drift from reality because it is reality.
//
// It is cheap: plan-only mode writes every manifest line and none of the buffers,
// which are the only expensive part. The ciphertext is a ZERO encryption -- the
// op stream is data-independent (levels, scales and shapes are fixed by the
// parameters), so the plan a zero input produces is the plan any input produces.
func EmitBootstrapPlan(vm *VM, outPath string) (int, error) {
	dir, err := os.MkdirTemp("", "vfhe-plan-*")
	if err != nil {
		return 0, err
	}
	defer os.RemoveAll(dir)

	// captureModUp reads these from the environment when it builds the sink.
	restore := func(k string) func() {
		old, had := os.LookupEnv(k)
		return func() {
			if had {
				os.Setenv(k, old)
			} else {
				os.Unsetenv(k)
			}
		}
	}
	defer restore("HECATE_CTOS_DUMP")()
	defer restore("HECATE_PLAN_ONLY")()
	defer restore("HECATE_CTOS_STREAM")()
	defer restore("HECATE_SCHED")()
	defer restore("HECATE_EXPECT_OUT")()
	defer restore("HECATE_PLAN_EDGES")()
	defer restore("HECATE_PUBCONST_WRITE")()
	os.Setenv("HECATE_CTOS_DUMP", dir)
	os.Setenv("HECATE_PLAN_ONLY", "1")

	// A PLAN IS THE WHOLE FAMILY, OR IT IS NOTHING. Every knob that narrows what a
	// capture proves -- a per-family cap, a single-stage focus -- would narrow the
	// PLAN when it leaks into the probe's environment, and a plan that under-declares
	// is exactly the one the verifier cannot catch: a board it never asks for is not
	// MISSING. So they are cleared for the probe (and restored after), whatever the
	// caller exported for its own profiling runs.
	for _, k := range []string{"HECATE_CTOS_MAX", "HECATE_MODUP_MAX",
		"HECATE_LINTRANS_MAX", "HECATE_PERMACCUM_MAX", "HECATE_VFHE_ONLY",
		"HECATE_VFHE_BOOTSTRAP_ONLY"} {
		defer restore(k)()
		os.Unsetenv(k)
	}
	// ...and the one knob that exists precisely to write a knowingly partial plan is
	// REFUSED here rather than honored. A setup plan is what the verifier trusts; a
	// partial one supports no soundness claim, so there is no deployment in which the
	// probe should produce one.
	if os.Getenv("HECATE_ALLOW_PARTIAL_CATALOG") != "" {
		return 0, fmt.Errorf("plan probe: HECATE_ALLOW_PARTIAL_CATALOG is set; a setup " +
			"plan must cover every chain prime and this variable is not honored here " +
			"(unset it)")
	}

	// CAPTURE THE MULTI-P SHAPE HEADERS while we are standing in a real bootstrap.
	//
	// mp_shape_load (LatticeZKSink.cpp) writes an MpHeader pubconst entry --
	// mpks__L<L>__P<nP>__k<k>, carrying N/L/nP/k and the Q[] and P[] primes -- but
	// ONLY from its TRACE path, and only when HECATE_PUBCONST_WRITE is set. Its other
	// branch (`if (g_crs_only || raw == nullptr)`) READS that entry instead, and the
	// keygen runs crs_only, so keygen can never write what it needs.
	//
	// This probe is the one place both conditions hold: it drives a real bootstrap
	// (raw != nullptr) and is not a crs_only run. Nothing else in the pipeline does,
	// which is why the store previously held 1373 constants and ZERO shapes.
	//
	// The cost of the gap was not a clean error. With no entry the shape stayed
	// empty, shape.prime(fi) returned 0, and prove_baby_combine divided by it:
	// 90 jobs died with a bare "Floating point exception (core dumped)", taking all
	// 158 baby_combine keys with them, while the job counter (passed+failed) advanced
	// through the failures so the run looked healthy for ~14 hours.
	//
	// Write into the SAME store the keygen reads (HECATE_CRS_PUBCONST). When both are
	// set mp_shape_load also cross-checks manifest-vs-trace and fails closed on drift.
	if rd := os.Getenv("HECATE_CRS_PUBCONST"); rd != "" {
		os.Setenv("HECATE_PUBCONST_WRITE", rd)
	}
	// A probe must not dispatch anything: it is deciding what WILL be proved.
	//
	// THE TWO FLAGS HAVE OPPOSITE DEFAULTS, so they cannot be disabled the same way.
	// HECATE_CTOS_STREAM is opt-in (newProverPool runs only on == "1"), so unsetting
	// it disables the pool. HECATE_SCHED is opt-OUT -- useScheduler() is
	// envOn("HECATE_SCHED", true) -- so UNSETTING IT TURNS THE SCHEDULER ON, which is
	// the reverse of what this block is for, and it overrode a caller that had
	// explicitly exported HECATE_SCHED=0.
	//
	// The cost was not just wasted servers. captureModUp then took the
	// `s.ksDir != "" && useScheduler()` branch and stood up 8 persistent
	// vfhe_prove_tool --server children; the probe never dispatches, so it never
	// drains, so ProofScheduler's shutdown (QUIT -> close cmd pipes -> join readers)
	// never runs. vfhe_crs_plan_gen then HUNG AFTER FINISHING ITS WORK -- observed
	// twice, 0 CPU jiffies, 8 threads in anon_pipe_read on the servers' reply pipes
	// and the rest in futex_do_wait, with every key already committed to disk.
	os.Unsetenv("HECATE_CTOS_STREAM")
	os.Setenv("HECATE_SCHED", "0")
	// Endpoint expectations ride along with the plan: the sub-op numbering the
	// CONSTANT net names use IS this manifest's line numbering, so the two files
	// are only meaningful as a pair and are produced by one walk (expect_gen.go).
	// The path only has to be non-empty for the sink to start collecting; the
	// records are written out below from the sink itself.
	os.Setenv("HECATE_EXPECT_OUT", outPath+".expect")
	// Inter-proof edges. A bootstrap has no SSA interior, so the compiler emits
	// none and every sub-proof's operand would resolve as a program input. The
	// probe walks the real dataflow at setup and declares it (plan_edges.go).
	os.Setenv("HECATE_PLAN_EDGES", outPath+".edges")

	if err := vm.ensureBootstrapper(); err != nil {
		return 0, fmt.Errorf("plan probe: %w", err)
	}
	// REFUSE TO WRITE AN UNDER-COVERING PLAN.
	//
	// A chain prime with no catalog slot has no prover field, so every dispatcher
	// skips its limb -- and since this plan IS the manifest those same walks write,
	// the limb never enters it. The verifier then never expects a proof there,
	// `missing` stays zero, and the run can ACCEPT with that limb computed and
	// constrained by nothing. CKKS is RNS, so one unconstrained limb is enough to
	// choose the plaintext.
	//
	// Checked HERE, before the capture, for two reasons: it is the moment the plan
	// gets authored, and it costs seconds rather than the whole bootstrap. This is
	// the only failure mode in the design that would otherwise fail OPEN.
	if gapQ, gapP := vm.catalogCoverageGap(); len(gapQ)+len(gapP) > 0 {
		return 0, fmt.Errorf(
			"plan probe: %d Q + %d P bootstrap-chain prime(s) are not catalog-bound "+
				"(first: Q=%v P=%v); their limbs would be computed but never proved, "+
				"and would not show up as MISSING because this plan is written by the "+
				"same walk that skips them. Pin the stage primes to the catalog "+
				"(ensureBootstrapper's StagePrimePool)",
			len(gapQ), len(gapP), firstOr(gapQ), firstOr(gapP))
	}
	// THE INPUT SHAPE: the program's own. ScaleDown's scale-up and ModUp's
	// message-ratio scalar are functions of the level and scale the bootstrap
	// receives, and both are pinned from this walk -- so the probe must encrypt at
	// exactly the shape the real program hands its bootstrap, which the client-setup
	// probe recorded beside the context (recordBootstrapInputShape). A probe at some
	// default shape pins constants the program never uses, and the real run's
	// (honest) ScaleDown plaintext then MISMATCHES its record. Refused, not guessed.
	shapePath := os.Getenv("HECATE_BTP_INPUT_SHAPE")
	if shapePath == "" {
		shapePath = filepath.Join(vm.dir, btpInputShapeFile)
	}
	inLevel, inScale, err := readBootstrapInputShape(shapePath)
	if err != nil {
		return 0, fmt.Errorf("plan probe: the bootstrap's input shape is unknown (%v); "+
			"run the client setup (clientSetup) against the compiled program first -- it "+
			"records the level and scale each bootstrap receives -- or name the file with "+
			"HECATE_BTP_INPUT_SHAPE", err)
	}
	if inLevel < 0 || inLevel > vm.params.MaxLevel() {
		return 0, fmt.Errorf("plan probe: recorded input level %d is outside the chain "+
			"(max %d)", inLevel, vm.params.MaxLevel())
	}
	fmt.Fprintf(os.Stderr, "[bootstrap-plan] probe input: level %d, scale 2^%.6f (%s)\n",
		inLevel, inScale.Log2(), shapePath)
	params := vm.btpEval.BootstrappingParameters
	pt := ckks.NewPlaintext(vm.params, inLevel)
	pt.Scale = inScale
	pt.LogDimensions.Cols = vm.btpEval.C2SDFTMatrix.LogSlots
	if err := vm.encoder.Encode(make([]float64, 1<<pt.LogDimensions.Cols), pt); err != nil {
		return 0, fmt.Errorf("plan probe encode: %w", err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		return 0, fmt.Errorf("plan probe encrypt: %w", err)
	}
	_ = params

	saved := vm.ciphers
	vm.ciphers = []*rlwe.Ciphertext{ct}
	// The commitment to what ENTERS, taken NOW. Bootstrap mutates its input in place
	// (ScaleDown's scale-up is Mul(ctIn, scaleUp, ctIn)), so after the call `ct`
	// holds the scaled-up value and matches nothing any proof captured.
	bootQ0 := vm.btpEval.BootstrappingParameters.Q()[0]
	inFP, haveIn := ctCommit(ct, bootQ0)
	// `btOut` is the ciphertext the family produced. Kept (it used to be discarded)
	// because it is the other half of the bootstrap's own boundary: resolveBoundary
	// matches it against the producing sub-proofs to find which one the enclosing
	// program's consumer should be wired to.
	btOut, sink, levelQ, levelP, ok := vm.captureModUp(0)
	vm.ciphers = saved
	if !ok {
		return 0, fmt.Errorf("plan probe: capture failed")
	}
	// proveBootstrap dispatches the ModUp / lintrans / permaccum families; the
	// streamed ones (key-switch, mod-down, rescale, linear ops) already drained
	// during the capture. A probe that skips it under-declares the plan.
	vm.proveBootstrap(sink, levelQ, levelP)

	if sink.pubconstBad {
		return 0, fmt.Errorf("plan probe: a multi-P shape constant disagrees with the " +
			"public-constants store (see FATAL above); the store is write-once")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ctos_proofs.manifest"))
	if err != nil {
		return 0, fmt.Errorf("plan probe produced no manifest: %w", err)
	}
	if err := os.WriteFile(outPath, raw, 0o644); err != nil {
		return 0, err
	}

	regReport()
	sink.registerBabyProducers(bootQ0,
		vm.btpEval.BootstrappingParameters.P()[0], 2)
	sink.resolvePlanEdges()
	// The structural zeros are named only now: a zero slice is an unbound input
	// exactly when no declared edge covers it, and that is known only after
	// resolution. The expectation file is written after them for that reason.
	sink.flushZeroPins()
	if err := sink.exp.flush("bootstrap plan probe"); err != nil {
		return 0, fmt.Errorf("plan probe expectations: %w", err)
	}
	// AFTER resolvePlanEdges: the entry is picked from the consumers that resolved to
	// no producer, and that set only exists once the interior has been matched.
	sink.resolveBoundary(inFP, haveIn, btOut, bootQ0)
	sink.reportStageSeams()
	sink.reportUnbound()
	// The dataflow coverage, as a diffable artifact beside the plan: every
	// distinct-unbound operand is an endpoint no --expect record can pin, i.e. a
	// verify REJECT, so it has to be trackable rather than logged.
	if err := writeEdgeCoverage(sink.edgesPath+".coverage", sink); err != nil {
		return 0, fmt.Errorf("plan probe coverage: %w", err)
	}
	if n, err := writePlanEdges(sink.edgesPath, sink.planEdges, sink); err != nil {
		return 0, fmt.Errorf("plan probe edges: %w", err)
	} else if n > 0 {
		fmt.Fprintf(os.Stderr, "[bootstrap-plan] %d inter-proof edge(s) declared -> %s\n",
			n, sink.edgesPath)
	} else {
		// Not fatal, but it is the difference between a composition check and a
		// pile of unpinnable endpoints, so it must not pass silently.
		fmt.Fprintln(os.Stderr,
			"[bootstrap-plan] WARNING: no inter-proof edges discovered; the "+
				"bootstrap's hand-offs will not be checked verifier-side")
	}

	rows := 0
	for _, line := range strings.Split(string(raw), "\n") {
		if f := strings.Fields(line); len(f) >= 6 {
			rows += (len(f) - 4) / 2
		}
	}
	return rows, nil
}
