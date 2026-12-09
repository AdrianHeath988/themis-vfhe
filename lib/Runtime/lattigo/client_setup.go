package main

// The CLIENT SIDE of the split: key generation, key publication, and the
// expectation file the verifier pins the server's proofs against.
//
// WHY THIS FILE EXISTS. Every unconstrained public wire in the proof set has to be
// pinned from outside (ConnectSpec.h's Constant / Global classes, ExpectFile.h), and
// until now BOTH halves of that pinning were produced by the proving process: it
// generated the secret key, derived the evaluation keys from it, and wrote the
// --expect records from those same objects. A verifier reading that file compares the
// server against the server. The proofs were sound; the thing they were sound ABOUT
// was whatever the prover chose.
//
// Relocating key material alone does not fix it. `evk` is a PUBLIC INPUT of the
// key-switch board by design (KeyswitchMAC_gadget: one CRS serves every deployment),
// so a prover that ignores the published keys and writes its own residues into the
// statement still produces a proof that verifies. Handing the prover a directory is a
// convention it can decline. What binds the evk is the `g:evk[...]` net being compared
// against a digest of the CLIENT's key -- so the record has to be authored here.
//
// THE FOUR STEPS.
//
//	1. generate  sk, and from it the relinearization key, one Galois key per rotation
//	             step the PROGRAM performs, and (if it bootstraps) the bootstrapping
//	             key set. Program-aware, because "which keys" is a property of the
//	             circuit, not of the parameters.
//	2. publish   write them to the context dir as evalkeys.bin / btpevk.bin. The
//	             server loads these and switches under exactly them; it has no sk to
//	             derive an alternative from.
//	3. pin       walk the program in PROBE mode and write the expectation records for
//	             everything setup-time knowledge covers: the evk digests and the
//	             plaintext constants. The ciphertext endpoints are added afterwards by
//	             clientPinIO, from the client's own encryption.
//	4. withhold  the prover never sees sk. newVM("server") reads no sec.bin, loadHEVM
//	             derives no Galois keys, ensureBootstrapper derives no bootstrapping
//	             keys, and run() writes no expectations.
//
// WHY A PROBE IS SOUND HERE. The evk records name nets whose spelling depends on the
// dispatch walk -- which boards are reached, at which limb, under which topology key
// after runtime prime rebinding, at which blueprint cap. None of that is a function of
// the DATA: the HEVM bytecode is a static schedule, CKKS levels and scales are fixed
// by the compiler, and the topology key is derived from (op kind, limb, prime slot,
// cap). So a probe on dummy inputs reaches the same boards reading the same key slices
// as the real run. This is the same argument expect_gen.go already makes for the
// bootstrap plan probe ("the EvalMod schedule is data-independent -- levels and scales
// are fixed by the parameters, so any input walks the same ops"), applied to the whole
// program.
//
// The probe therefore pins WHICH KEY each board reads, not what the data is. If the
// walk ever did diverge, the divergence is not silent: a record naming a net no proof
// presents is reported [UNKNOWN] and the net it was meant for [UNPINNED], and either
// one fails the run.

import (
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// runClientSetup is steps 1-3: generate the program's evaluation keys, publish them
// beside the context, and write the setup-time half of the expectation file.
// (Named for the cgo export in main.go, which claims the bare `clientSetup`.)
//
// `ctxDir` is the usual Hecate context directory -- it must already hold the
// parameters and sec.bin (create_context's output), because the keys generated here
// are derived from that secret key. `constPath`/`hevmPath` are the compiled program,
// which is what decides WHICH keys are needed. `expectOut` is the expectation file to
// write; empty means "publish the keys but pin nothing", which is a legitimate
// half-step while bringing a context up but never a posture to verify against.
//
// Runs entirely on client-side objects: the key generator, the encoder, and the
// program. It reads no trace buffer and no proof statement.
func runClientSetup(ctxDir, constPath, hevmPath, expectOut string) error {
	// "full", not "client": the setup needs the secret key (to DERIVE the evaluation
	// keys) and the relinearization key (to PUBLISH it inside the key set). The
	// "client" option deliberately loads no relinearization key, which is right for a
	// client that only encrypts and decrypts and wrong for the one doing key setup.
	vm, err := newVM(ctxDir, "full")
	if err != nil {
		return fmt.Errorf("client setup: context: %w", err)
	}
	if !vm.hasSecret {
		return fmt.Errorf("client setup: %s holds no secret key; run create_context first",
			ctxDir)
	}
	// The program has to be parsed before the keys, because the rotation steps are
	// what decide which Galois keys exist. loadHEVM also builds the evaluator, which
	// the probe in step 3 needs -- so the keys are generated first and loadHEVM is
	// called against the published set, exactly as the server will call it.
	bc, err := parseHEVM(hevmPath)
	if err != nil {
		return fmt.Errorf("client setup: parse program: %w", err)
	}

	// ---- step 1: generate ---------------------------------------------------
	if vm.rlk == nil {
		return fmt.Errorf("client setup: no relinearization key in %s", ctxDir)
	}
	var gks []*rlwe.GaloisKey
	if galEls := galoisElementsFor(vm.params, bc); len(galEls) > 0 {
		gks = rlwe.NewKeyGenerator(vm.params).GenGaloisKeysNew(galEls, vm.sk)
	}
	ks := rlwe.NewMemEvaluationKeySet(vm.rlk, gks...)

	// ---- step 2: publish ----------------------------------------------------
	if err := writeMarshaled(filepath.Join(ctxDir, fEvalKeys), ks); err != nil {
		return fmt.Errorf("client setup: write %s: %w", fEvalKeys, err)
	}
	fmt.Fprintf(os.Stderr, "[setup] published %s (relin + %d Galois key(s))\n",
		fEvalKeys, len(gks))

	if programBootstraps(bc) {
		btpKeys, err := vm.bootstrapKeysFor()
		if err != nil {
			return fmt.Errorf("client setup: bootstrapping keys: %w", err)
		}
		if err := writeMarshaled(filepath.Join(ctxDir, fBtpKeys), btpKeys); err != nil {
			return fmt.Errorf("client setup: write %s: %w", fBtpKeys, err)
		}
		vm.btpEvk = btpKeys
		fmt.Fprintf(os.Stderr, "[setup] published %s\n", fBtpKeys)
	}

	if expectOut == "" {
		fmt.Fprintln(os.Stderr,
			"[setup] no expectation path given; keys are published but NOTHING is pinned")
		return nil
	}

	// ---- step 3: pin --------------------------------------------------------
	// Reload AS THE SERVER WILL. Two things ride on the option being "server" rather
	// than "full":
	//
	//   - the probe pins the keys it READ BACK from disk, not the ones this process
	//     holds in memory. A serialization bug would otherwise survive setup and
	//     surface as a [MISMATCH] against every proof.
	//   - it holds no secret key, so if anything on the walk still needs one to reach
	//     a board, setup fails here rather than the server failing later. The probe is
	//     the rehearsal for the run it is pinning.
	probe, err := newVM(ctxDir, "server")
	if err != nil {
		return fmt.Errorf("client setup: reload: %w", err)
	}
	if probe.pubEvkSet == nil {
		return fmt.Errorf("client setup: %s did not read back", fEvalKeys)
	}
	probe.probe = true
	probe.exp = expectSet{path: expectOut}
	if err := probe.loadHEVM(constPath, hevmPath); err != nil {
		return fmt.Errorf("client setup: load program: %w", err)
	}
	if err := probe.preprocess(); err != nil {
		return fmt.Errorf("client setup: preprocess: %w", err)
	}
	// Dummy inputs. Their VALUES are never pinned (expectOpEndpoints returns before the
	// ciphertext nets in probe mode); they exist so the schedule has something to walk.
	for i := uint64(0); i < probe.bc.argLen; i++ {
		if err := probe.encryptInput(int(i), make([]float64, probe.slots)); err != nil {
			return fmt.Errorf("client setup: probe input %d: %w", i, err)
		}
	}
	probe.run()
	// Every result slot must have a pinned net. One without is a result whose last
	// writer produced no proof (unmarked, unprovable prime, or a family whose exit is
	// numbered elsewhere): the ciphertext the client decrypts would then be tied to
	// NO proof, and neither side could notice -- the verifier never sees a net for it.
	probe.warnUnpinnedResults()
	// The shapes the probe discovered, for clientPinIO to fill in from the client's
	// real ciphertexts. Written after run() so it covers the whole walk.
	if err := writeBoundaryShape(boundaryPath(expectOut), probe.boundary); err != nil {
		return fmt.Errorf("client setup: write boundary shape: %w", err)
	}
	fmt.Fprintf(os.Stderr, "[setup] recorded %d boundary net shape(s) -> %s\n",
		len(probe.boundary), boundaryPath(expectOut))
	return nil
}

// programBootstraps reports whether the schedule contains a bootstrap op, which is
// what decides whether the (expensive) bootstrapping key set has to be generated at
// all. Generating it unconditionally would make setup for a non-bootstrapping program
// pay for keys nothing reads.
func programBootstraps(bc *bytecode) bool {
	for _, op := range bc.ops {
		if op.Opcode == 10 {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// The boundary shape
// ---------------------------------------------------------------------------
//
// A program-boundary ciphertext net (`x<op>:<slot>` for an input, `v<op>` for an
// output) covers a specific set of limbs: the CONSUMING op's result level, because
// every board sizes its regions by the result. That is a fact about the SCHEDULE, and
// the client cannot read it off the ciphertext it encrypted -- an input feeding a
// rescale is pinned over one fewer limb than it carries.
//
// The probe knows it exactly, because it executes. So the probe records the shape and
// the client fills in the values. Nothing about this is trust-sensitive: the shape
// only decides WHICH nets get records, and a wrong shape cannot make a bad run pass --
// a record naming a net no proof presents is [UNKNOWN] and a net with no record is
// [UNPINNED], and either fails the run.

type boundaryNet struct {
	stem string // "x<op>:<slot>" or "v<op>" -- the net name up to ".<comp>@<limb>"
	// WHICH of the client's own ciphertexts this net is: an ARGUMENT it encrypted or a
	// RESULT it got back, by index. Deliberately NOT a ciphertext register.
	//
	// Registers are reused. On ToyMulcp the program's input and its result BOTH live in
	// register 0, so a shape that named a register and was read after the run pinned
	// the result under the input's net name -- residues and all. The client does not
	// see registers in a real deployment anyway; it has an argument list and a result
	// list, and those are what these nets mean.
	kind byte   // 'i' = program argument, 'o' = program result
	idx  uint32 // index into that list
	limbs []int
	// The METADATA the proofs say nothing about. Every board reads RNS residues and
	// proves relations over them; CKKS decoding then computes Dec(ct)/scale, and the
	// scale is carried alongside the ciphertext rather than being a residue. So a
	// server can return residues that are honestly f(x), pass every per-proof,
	// composition and endpoint check, and still steer the answer by a constant factor
	// by declaring a different scale -- the client's own `v` expectation is built from
	// the ciphertext it was handed, so it agrees with itself and the swap is invisible.
	//
	// Recorded by the PROBE rather than compared against the compiler's declared
	// resScale, because the declared value is nominal and the real one drifts: rescale
	// divides by the actual prime, not by a clean power of two, so an honest ToyMulcp
	// result carries 2^29.0227 where the program declares 2^30. Checking against the
	// nominal value would reject every honest run.
	//
	// The probe's value is EXACT, for the same reason the rest of the walk is sound:
	// scale evolution is a function of the schedule and the prime chain, not of the
	// data, so the probe's dummy run produces bit-identical scale arithmetic to the
	// real one.
	scaleLog2 float64
	level     int
}

// recordBoundaryShape notes the boundary nets of one op during the probe. It mirrors
// expectOpEndpoints' ciphertext half exactly -- same edge rules, same limb range --
// so the two cannot disagree about which nets exist.
func (vm *VM) recordBoundaryShape(opIndex uint32, op hevmOp, ins []*rlwe.Ciphertext,
	out *rlwe.Ciphertext) {
	if out == nil || len(vm.sidecar[opIndex]) == 0 {
		return
	}
	limbs := vm.provableLimbs(out.Level() + 1)
	if len(limbs) == 0 {
		return
	}
	bufs := opOperandBufs(op)
	for slot, ct := range ins {
		if ct == nil || slot >= len(bufs) {
			continue
		}
		if _, ok := vm.producerOf[[2]uint32{opIndex, uint32(slot) + 1}]; ok {
			continue // an interior hand-off the composition check binds
		}
		// An identity copy of an argument carries the argument's own values, and the
		// compiler bridges the dataflow through it; pin it as that argument.
		reg := bufs[slot]
		if r, ok := vm.aliasOf[uint16(reg)]; ok {
			reg = r
		}
		// An operand with no declared producer is a program ARGUMENT, and encryptInput
		// puts argument k in register k. A register at or above argLen is therefore not
		// an argument at all: it is an intermediate whose producer was never proved, and
		// nobody -- client or verifier -- can pin it. Recording it would name a
		// ciphertext the client does not have; leaving it out lets the verifier report
		// it as the UNPINNED endpoint it is.
		if uint64(reg) >= vm.bc.argLen {
			fmt.Fprintf(os.Stderr,
				"[setup] net x%d:%d reads register %d, which is not a program argument "+
					"-- an unproved intermediate nobody can pin; it will verify as "+
					"UNPINNED\n", opIndex, slot, reg)
			continue
		}
		vm.boundary = append(vm.boundary, boundaryNet{
			stem:      fmt.Sprintf("x%d:%d", opIndex, slot),
			kind:      'i',
			idx:       uint32(reg),
			limbs:     limbs,
			scaleLog2: ct.Scale.Log2(),
			level:     ct.Level(),
		})
	}
	// EVERY PROGRAM RESULT IS PINNED, consumed or not. A result some later op also
	// reads is bound to that consumer by the composition check -- but that binds the
	// proofs to EACH OTHER, not to the ciphertext the client decrypts. Leaving it out
	// (the old `!isProducer` rule) meant the returned ciphertext was compared against
	// nothing whenever the program reused its own answer, and a server could return
	// any ciphertext for it. The verifier checks a record against a net several proofs
	// share (every member must equal it), so pinning a bound net is sound.
	ri, isResult := vm.resultIndexOf(opIndex, op.Dst)
	if !isResult && !vm.isProducer[opIndex] {
		// A result nothing consumes leaves the program -- but only via a result slot.
		fmt.Fprintf(os.Stderr,
			"[setup] net v%d writes register %d, which is not a program result "+
				"-- a dangling intermediate nobody can pin; it will verify as "+
				"UNPINNED\n", opIndex, op.Dst)
		return
	}
	if isResult {
		vm.boundary = append(vm.boundary, boundaryNet{
			stem:      fmt.Sprintf("v%d", opIndex),
			kind:      'o',
			idx:       ri,
			limbs:     limbs,
			scaleLog2: out.Scale.Log2(),
			level:     out.Level(),
		})
	}
}

// warnUnpinnedResults reports every program result slot the probe recorded no
// output net for. Loud rather than fatal: the gap is a coverage fact about the
// program (its last writer is not proved), not something setup can repair, and the
// verifier cannot see it -- so it has to be said here.
func (vm *VM) warnUnpinnedResults() {
	have := map[uint32]bool{}
	for _, n := range vm.boundary {
		if n.kind == 'o' {
			have[n.idx] = true
		}
	}
	for i := range vm.bc.resDst {
		if !have[uint32(i)] {
			fmt.Fprintf(os.Stderr,
				"[setup] WARNING program result %d (register %d) has no proved "+
					"producer: the ciphertext returned for it is bound to NO proof, "+
					"and no verifier check can notice\n", i, vm.bc.resDst[i])
		}
	}
}

// resultIndexOf maps an op's destination register to the program-result slot it
// carries, per the bytecode's own resDst table -- the same mapping decrypt_result
// reads, so the client pins exactly the ciphertext it will decrypt.
//
// THE OP MUST BE THE LAST WRITER. A result register is written many times: on
// ToyAllOps op 8 and op 13 both target the register holding result 0, so keying on the
// register alone made both `v8` and `v13` claim output 0. Only op 13's value is the
// program's answer; op 8's is an intermediate that op 13 overwrites, and the client
// never sees it. Pinning it would compare the client's final ciphertext against an
// intermediate's net -- a mismatch on a completely honest run.
//
// An earlier writer is therefore NOT a program output. It is an intermediate whose
// consumer no declared edge names, which nobody can pin; leaving it out lets the
// verifier report it as the UNPINNED endpoint it is instead of pinning it wrongly.
func (vm *VM) resultIndexOf(opIndex uint32, reg uint16) (uint32, bool) {
	for i, d := range vm.bc.resDst {
		if d != uint64(reg) {
			continue
		}
		if last, ok := vm.lastWriterOf(reg); ok && last != opIndex {
			return 0, false
		}
		return uint32(i), true
	}
	return 0, false
}

// lastWriterOf is the index of the final op writing a ciphertext register, which is
// what makes that register's contents the program's answer rather than a value on the
// way to it. Read off the static schedule, so it needs no execution.
func (vm *VM) lastWriterOf(reg uint16) (uint32, bool) {
	found := false
	var last uint32
	for i, op := range vm.bc.ops {
		if op.Opcode == 0 || op.Opcode == 0xffff { // encode / deleted: no ct written
			continue
		}
		if op.Dst == reg {
			last, found = uint32(i), true
		}
	}
	return last, found
}

// opOperandBufs is opOperands' register-index twin: the ciphertext REGISTERS an op
// reads, in the same board-slot order. Kept beside it so the two switches stay in
// step -- a slot whose value and whose register came from different rules would pin
// one ciphertext under another's net name.
func opOperandBufs(op hevmOp) []uint16 {
	switch op.Opcode {
	case 1, 2, 3, 4: // rotate / negate / rescale / modswitch
		return []uint16{op.Lhs}
	case 6, 8: // addcc / mulcc
		return []uint16{op.Lhs, op.Rhs}
	case 7, 9: // addcp / mulcp
		return []uint16{op.Lhs}
	}
	return nil
}

// boundaryPath is the sidecar the probe writes beside the expectation file. Kept out
// of the manifest itself because the manifest's format is a contract with
// vfhe_verify_tool (ExpectFile.h) and this is purely an intra-client handoff.
func boundaryPath(expectPath string) string { return expectPath + ".boundary" }

// writeBoundaryShape persists the shapes as text, one
// "<stem> <buf> <limb,...> <scale_log2> <level>" line. %.17g round-trips a float64
// exactly, so the scale the client compares against is the probe's own value and not a
// re-rounding of it.
func writeBoundaryShape(path string, nets []boundaryNet) error {
	var b strings.Builder
	for _, n := range nets {
		parts := make([]string, len(n.limbs))
		for i, l := range n.limbs {
			parts[i] = strconv.Itoa(l)
		}
		fmt.Fprintf(&b, "%s %c%d %s %.17g %d\n", n.stem, n.kind, n.idx,
			strings.Join(parts, ","), n.scaleLog2, n.level)
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func readBoundaryShape(path string) ([]boundaryNet, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []boundaryNet
	for ln, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if len(f) != 5 {
			return nil, fmt.Errorf(
				"%s:%d: want '<stem> <i|o><idx> <limbs> <scale_log2> <level>'",
				path, ln+1)
		}
		if len(f[1]) < 2 || (f[1][0] != 'i' && f[1][0] != 'o') {
			return nil, fmt.Errorf("%s:%d: want i<idx> or o<idx>, got %q",
				path, ln+1, f[1])
		}
		idx, err := strconv.ParseUint(f[1][1:], 10, 32)
		if err != nil {
			return nil, fmt.Errorf("%s:%d: index: %w", path, ln+1, err)
		}
		n := boundaryNet{stem: f[0], kind: f[1][0], idx: uint32(idx)}
		for _, s := range strings.Split(f[2], ",") {
			l, err := strconv.Atoi(s)
			if err != nil {
				return nil, fmt.Errorf("%s:%d: limb: %w", path, ln+1, err)
			}
			n.limbs = append(n.limbs, l)
		}
		if n.scaleLog2, err = strconv.ParseFloat(f[3], 64); err != nil {
			return nil, fmt.Errorf("%s:%d: scale: %w", path, ln+1, err)
		}
		if n.level, err = strconv.Atoi(f[4]); err != nil {
			return nil, fmt.Errorf("%s:%d: level: %w", path, ln+1, err)
		}
		out = append(out, n)
	}
	return out, nil
}

// scaleTolLog2 is how far a ciphertext's log2 scale may sit from the probe's before it
// counts as a substitution. The two are produced by identical float64 arithmetic on
// identical parameters, so the honest gap is zero and this only absorbs the text
// round trip. It is far below the smallest substitution worth making: changing the
// scale by even one part in a thousand moves every decoded value by the same factor.
const scaleTolLog2 = 1e-9

// clientCiphertext resolves a boundary net to the client's own ciphertext: an argument
// it encrypted (kept by encryptInput, because the run overwrites the register) or a
// result it holds (via the bytecode's resDst, the same mapping decrypt_result uses).
func (vm *VM) clientCiphertext(n boundaryNet) *rlwe.Ciphertext {
	switch n.kind {
	case 'i':
		if int(n.idx) < len(vm.clientArgs) {
			return vm.clientArgs[n.idx]
		}
	case 'o':
		if int(n.idx) < len(vm.bc.resDst) {
			if d := vm.bc.resDst[n.idx]; d < uint64(len(vm.ciphers)) {
				return vm.ciphers[d]
			}
		}
	}
	return nil
}

// clientPinIO is the other half of step 3: the program's own boundary -- the
// ciphertexts the client encrypted and the ones it got back. It adds them to the
// records runClientSetup wrote and rewrites the file, so one --expect path carries the
// whole pinning and vfhe_verify_tool's single-file contract is unchanged.
//
// This CANNOT be part of the setup probe: an input is whatever the client chose to
// send, and an output is not known until the server answers. It is still client-side
// work -- it reads the client's own ciphertext registers, never a trace or a
// statement -- but it is post-run, which is why it is a separate entry point.
//
// `vm` must be a CLIENT vm holding the ciphertexts: the ones encryptInput produced for
// the program's arguments, and the results the server returned. In a real deployment
// that is the client process; in this harness it is whichever VM the caller loaded the
// answer into, and the separation is by discipline (the same compromise
// encryptInput/decryptInto already make).
func (vm *VM) clientPinIO(expectPath string) error {
	if expectPath == "" {
		return fmt.Errorf("clientPinIO: no expectation path")
	}
	if vm.bc == nil {
		return fmt.Errorf("clientPinIO: no program loaded")
	}
	shape, err := readBoundaryShape(boundaryPath(expectPath))
	if err != nil {
		return fmt.Errorf("clientPinIO: boundary shape (run the client setup first): %w",
			err)
	}
	// Start from what the setup probe already pinned, so the merged file is one
	// complete manifest. A missing file is not fatal -- pinning only the boundary is a
	// coherent, weaker posture -- but it is worth saying, because the evk records are
	// the ones that stop key substitution.
	prior, err := readExpectations(expectPath)
	if err != nil {
		fmt.Fprintf(os.Stderr,
			"[expect] no setup records at %s (%v); pinning the boundary only -- the "+
				"evaluation keys will verify as UNPINNED\n", expectPath, err)
	}
	// Seeded directly rather than through add(): these records are already deduped and
	// have already been through the negtest, so replaying them would corrupt a SECOND
	// record and make a one-record negative test read as two.
	vm.exp = expectSet{path: expectPath, recs: prior, seen: map[string]int{}}
	for i, r := range prior {
		vm.exp.seen[r.net] = i
	}

	N := 1 << vm.logN
	pinned := 0
	var meta []string
	for _, n := range shape {
		ct := vm.clientCiphertext(n)
		if ct == nil {
			// The client does not hold this one -- it never encrypted that argument, or
			// never loaded that result. It must not pass quietly, because the net simply
			// ends up [UNPINNED] and the run rejects for a reason that reads like a
			// coverage gap rather than a caller mistake.
			fmt.Fprintf(os.Stderr,
				"[expect] no client ciphertext for net %s (%c%d) -- it will verify as "+
					"UNPINNED\n", n.stem, n.kind, n.idx)
			continue
		}
		// THE METADATA CHECK. The residues about to be pinned are only half of what
		// decoding uses; the scale and level are the other half and no proof covers
		// them. Compared against the probe's values, which are the honest ones by
		// construction (see boundaryNet).
		if d := math.Abs(ct.Scale.Log2() - n.scaleLog2); d > scaleTolLog2 {
			meta = append(meta, fmt.Sprintf(
				"%s: scale 2^%.6f, the program produces 2^%.6f", n.stem,
				ct.Scale.Log2(), n.scaleLog2))
		}
		if ct.Level() != n.level {
			meta = append(meta, fmt.Sprintf("%s: level %d, the program produces %d",
				n.stem, ct.Level(), n.level))
		}
		vm.expectCTPorts(n.stem, ct, n.limbs, N)
		pinned++
	}
	// Refuse to write a manifest for a ciphertext whose metadata is wrong. Pinning it
	// anyway would produce a run that verifies perfectly and decodes to the wrong
	// answer -- the residues would agree with themselves, and nothing downstream looks
	// at the scale.
	if len(meta) > 0 {
		return fmt.Errorf("returned ciphertext metadata does not match the program:\n  %s\n"+
			"  The proofs are about RESIDUES; scale and level are not residues, so a "+
			"chain that\n  verifies perfectly still decodes to the wrong answer under "+
			"a substituted scale.\n  Refusing to pin.", strings.Join(meta, "\n  "))
	}
	fmt.Fprintf(os.Stderr, "[expect] client boundary: %d/%d net(s) pinned from the "+
		"client's own ciphertexts\n", pinned, len(shape))
	return vm.exp.flush("client setup + boundary")
}

// btpInputShapeFile is where the client-setup probe records the level and exact
// scale of the ciphertext each bootstrap receives, inside the context directory the
// bootstrap plan probe then reads (EmitBootstrapPlan).
const btpInputShapeFile = "btp_input.shape"

// recordBootstrapInputShape writes "<level> <scale>" for the ciphertext entering a
// bootstrap, the scale in big.Float's exact 'p' form at its own precision so the plan
// probe re-creates it bit for bit (Lattigo carries scales as 128-bit floats, and the
// scale-up and message-ratio scalars are rounded from them). A program with several
// bootstraps must feed them all the same shape -- the plan is one probe -- and a
// disagreement is reported rather than silently keeping the first.
func (vm *VM) recordBootstrapInputShape(ct *rlwe.Ciphertext) {
	if ct == nil || vm.dir == "" {
		return
	}
	line := fmt.Sprintf("%d %d %s\n", ct.Level(), ct.Scale.Value.Prec(),
		ct.Scale.Value.Text('p', 0))
	path := filepath.Join(vm.dir, btpInputShapeFile)
	if vm.btpShapeSeen {
		if prev, err := os.ReadFile(path); err == nil && string(prev) != line {
			fmt.Fprintf(os.Stderr, "[setup] WARNING this program bootstraps at more than "+
				"one input shape (%q vs %q); the bootstrap plan covers the first only\n",
				strings.TrimSpace(string(prev)), strings.TrimSpace(line))
		}
		return
	}
	vm.btpShapeSeen = true
	if err := os.WriteFile(path, []byte(line), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "[setup] cannot record the bootstrap input shape: %v\n", err)
		return
	}
	fmt.Fprintf(os.Stderr, "[setup] bootstrap input: level %d, scale 2^%.6f -> %s\n",
		ct.Level(), ct.Scale.Log2(), path)
}

// readBootstrapInputShape reads what recordBootstrapInputShape wrote: the level and
// the exact scale the plan probe must encrypt its ciphertext at.
func readBootstrapInputShape(path string) (int, rlwe.Scale, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return 0, rlwe.Scale{}, err
	}
	f := strings.Fields(string(raw))
	if len(f) != 3 {
		return 0, rlwe.Scale{}, fmt.Errorf("%s: want '<level> <prec> <scale>'", path)
	}
	level, err := strconv.Atoi(f[0])
	if err != nil {
		return 0, rlwe.Scale{}, fmt.Errorf("%s: level: %w", path, err)
	}
	prec, err := strconv.ParseUint(f[1], 10, 32)
	if err != nil {
		return 0, rlwe.Scale{}, fmt.Errorf("%s: precision: %w", path, err)
	}
	v, _, err := new(big.Float).SetPrec(uint(prec)).Parse(f[2], 0)
	if err != nil {
		return 0, rlwe.Scale{}, fmt.Errorf("%s: scale: %w", path, err)
	}
	return level, rlwe.Scale{Value: *v}, nil
}
