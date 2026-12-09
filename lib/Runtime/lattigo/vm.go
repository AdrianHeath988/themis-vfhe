package main

// The Lattigo-backed HEVM virtual machine: builds a CKKS context pinned to the
// catalog primes, holds the ciphertext/plaintext register files, interprets the
// frozen HEVM bytecode, and captures add/mul operand+result traces into a
// buffer laid out exactly like vfhe::layout_add / vfhe::layout_mul.

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
)

const (
	fParams = "params.bin"
	fSec    = "sec.bin"
	fPub    = "pub.bin"
	fRelin  = "relin.bin"
	// The PUBLISHED evaluation keys: everything the server switches under, written
	// by the client-side setup (client_setup.go) and read back by a server VM that
	// holds no secret key. `fEvalKeys` is the MemEvaluationKeySet (relinearization
	// key + one Galois key per rotation the PROGRAM performs); `fBtpKeys` is the
	// bootstrapping key set, present only for a program that bootstraps.
	//
	// These exist because Galois and bootstrapping keys used to be derived from
	// vm.sk at load time, which forced every proving run to hold the secret key --
	// and a prover holding sk can mint a self-consistent alternative world (its own
	// keys, its own expectations) that passes every check. Persisting them is what
	// lets the prover run with no sk at all.
	fEvalKeys = "evalkeys.bin"
	fBtpKeys  = "btpevk.bin"
)

type VM struct {
	params ckks.Parameters

	sk  *rlwe.SecretKey
	pk  *rlwe.PublicKey
	rlk *rlwe.RelinearizationKey

	encoder   *ckks.Encoder
	encryptor *rlwe.Encryptor
	decryptor *rlwe.Decryptor
	eval      *ckks.Evaluator          // built in load(), once rotation keys are known
	btpEval   *bootstrapping.Evaluator // lazily built on first bootstrap (opcode 10)

	hasSecret bool
	logN      int
	slots     int
	L         int // Q-chain length (= MaxLevel + 1)

	ciphers []*rlwe.Ciphertext
	plains  []*rlwe.Plaintext
	// The ENCODE operand behind each plaintext register, kept so addcp can
	// RE-encode at the live ciphertext scale instead of assigning over the drift.
	// See reencodeAt.
	plainSrc []plainSpec
	// The plaintext the CURRENT op's board actually bound, when that is not the
	// one sitting in plains[rhs]. addcp re-encodes its constant at the ciphertext's
	// live scale (reencodeAt) and adds the FRESH plaintext, leaving the register
	// untouched -- so the endpoint pin, which reads the register, would record the
	// pre-re-encode encoding and report a spurious [MISMATCH] against a proof that
	// is correct. Only addcp sets this, and only when it re-encoded. Cleared per op.
	ptBound *rlwe.Plaintext

	bc        *bytecode
	constData [][]float64
	sidecar   map[uint32][]traceEntry

	traceBuf  []byte
	opIndex   uint32
	debug     bool
	warnedBtp bool // bootstrap-unavailable warning emitted once

	primeToSlot map[uint64]string // catalog prime value -> slot id (lazy)

	opPool *opProverPool // round-robin per-GPU pool for per-op proofs (lazy)
	sched  *schedPool    // resident-key scheduler (HECATE_SCHED=1; lazy)

	// Region-proof accumulation (BuildVFHERegions live integration): region-member
	// ops are NOT proved per-op; their trace files are collected here by region
	// instance, and ONE region proof (per limb) fires when the last member arrives.
	regionAccums map[int64]*regionAccum
	regionFiles  []string // member trace files to delete after all proofs finish

	sidecarPath string // path of the loaded .sidecar.json (for the scheduler)

	// Endpoint expectations for this run (evk_expect.go). The CLIENT half of the
	// verifier's endpoint check: the nets nothing in the proof set can bind, and
	// the values our OWN keys and ciphertexts say they must carry.
	exp         expectSet
	producerOf  map[[2]uint32]uint32      // (consumer op, MLIR operand) -> producer op
	isProducer  map[uint32]bool           // ops some declared edge consumes the result of
	// Registers currently holding an identity copy (rotate by 0) of another register,
	// mapped to the root register they duplicate. The compiler bridges its dataflow
	// through such copies, so a copy of a program argument IS that argument to the
	// boundary pinning (recordBoundaryShape). Rebuilt on every run.
	aliasOf map[uint16]uint16
	// Per mulcp op index: the scale its plaintext is encoded at, where the load-time
	// scale plan (scale_plan.go) moved it off the compiler's to align a later add.
	ptScaleFor map[int]rlwe.Scale
	evkSet      *rlwe.MemEvaluationKeySet // the key set the evaluator switches under
	maintCaps   []uint32                  // published blueprint ladder (lazy)
	crsIDWarned map[string]bool           // crs_id derivation disagreements already reported

	// The PUBLISHED key sets, when this VM loaded them from the context dir rather
	// than deriving them from a secret key. Non-nil means "the client generated
	// these and I am switching under exactly them" -- which is the only posture a
	// server VM can be in, since it has no sk to derive anything from.
	pubEvkSet *rlwe.MemEvaluationKeySet
	btpEvk    *bootstrapping.EvaluationKeys
	// The context directory this VM was built from, kept so loadHEVM can RE-READ the
	// published keys. See the note there for why construction time is too early.
	dir string

	// Boundary net shapes discovered by the setup probe (client_setup.go): the
	// program's input and output ciphertext nets, and the exact limbs each covers.
	boundary []boundaryNet
	// The ciphertexts this VM ENCRYPTED, by argument index, kept because the run
	// overwrites their registers. Client-side only.
	clientArgs []*rlwe.Ciphertext

	// PROBE mode: walk the program for its EXPECTATIONS and dispatch no proofs.
	// This is the client-side setup pass (client_setup.go) -- it runs the same
	// interpreter over the same schedule, so the boards it reaches and the keys they
	// read are the ones a real run reaches, but it produces no proof and its
	// ciphertext values are dummies that must never be pinned.
	probe bool
	// Set once the setup probe has recorded a bootstrap's input shape
	// (recordBootstrapInputShape), so a second bootstrap is compared, not rewritten.
	btpShapeSeen bool

	lastSelfCheckOK bool // set by selfCheck (used by tests)
}

// createContext builds a fresh context+keys pinned to the catalog primes and
// serializes them into dir (mirrors SEAL_HEVM::create_context).
func createContext(dir string) error {
	cat, err := loadCatalog()
	if err != nil {
		return err
	}
	// Param regime, all from CUSTOM catalog primes (prover-bound), defaulting to
	// the small provable chain. A larger-N / more-primes regime (e.g. for
	// bootstrapping circuits) is selected via env without leaving the catalog:
	//   HECATE_LATTIGO_LOGN   (default catalog N_log2, 12)
	//   HECATE_LATTIGO_QCOUNT (default catalog q_count, 6) — number of Q primes
	//   HECATE_LATTIGO_QBITS  (default 28) — pick the 28- or 60-bit catalog slots
	//   HECATE_LATTIGO_SCALE  (default catalog rescaling_factor, 25)
	logN := envInt("HECATE_LATTIGO_LOGN", cat.Active.NLog2)
	qCount := envInt("HECATE_LATTIGO_QCOUNT", cat.Active.QCount)
	qBits := envInt("HECATE_LATTIGO_QBITS", 28)
	scale := envInt("HECATE_LATTIGO_SCALE", cat.Active.RescalingFactor)
	// Keyswitch special-prime count. The paper (§4.1.1) keeps primes ~28-bit and
	// uses MORE P primes (1-3+) for noise as the chain grows, never larger ones.
	pCount := envInt("HECATE_LATTIGO_PCOUNT", 1)
	// Bottom-prime (q0) size. For bootstrapping, q0 is the EvalMod modular-
	// reduction base and needs message-ratio headroom, so set it 60-bit while the
	// proof/computation primes stay 28-bit (q0 is unproven, above-q0 levels are).
	// Defaults to qBits (uniform chain) for the plain provable regime.
	q0Bits := envInt("HECATE_LATTIGO_Q0BITS", qBits)
	Q, P, err := provableChain(cat, qCount, qBits, pCount, q0Bits)
	if err != nil {
		return err
	}
	params, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN:            logN,
		Q:               Q,
		P:               P,
		LogDefaultScale: scale,
	})
	if err != nil {
		return fmt.Errorf("NewParametersFromLiteral: %w", err)
	}
	kgen := rlwe.NewKeyGenerator(params)
	sk := kgen.GenSecretKeyNew()
	pk := kgen.GenPublicKeyNew(sk)
	rlk := kgen.GenRelinearizationKeyNew(sk)

	if err := writeMarshaled(filepath.Join(dir, fParams), params); err != nil {
		return err
	}
	if err := writeMarshaled(filepath.Join(dir, fSec), sk); err != nil {
		return err
	}
	if err := writeMarshaled(filepath.Join(dir, fPub), pk); err != nil {
		return err
	}
	if err := writeMarshaled(filepath.Join(dir, fRelin), rlk); err != nil {
		return err
	}
	return nil
}

// newVM loads the persisted context+keys. option ∈ {"full","client","server"};
// the hc-test path is "full".
func newVM(dir string, option string) (*VM, error) {
	// NOTE: no expectation sink here. Expectations are authored by the client-side
	// setup (client_setup.go), which sets vm.exp itself; a VM built for proving must
	// collect none, because a file the prover wrote cannot pin the prover. This used
	// to read HECATE_EXPECT_OUT unconditionally, so the proving run produced the very
	// records the verifier compared it against.
	vm := &VM{dir: dir}
	pb, err := os.ReadFile(filepath.Join(dir, fParams))
	if err != nil {
		return nil, fmt.Errorf("read params: %w", err)
	}
	if err := vm.params.UnmarshalBinary(pb); err != nil {
		return nil, fmt.Errorf("unmarshal params: %w", err)
	}
	vm.logN = vm.params.LogN()
	vm.slots = 1 << (vm.logN - 1)
	vm.L = vm.params.MaxLevel() + 1
	vm.encoder = ckks.NewEncoder(vm.params)

	needSecret := option == "full" || option == "client"
	needRelin := option == "full" || option == "server"

	if b, err := os.ReadFile(filepath.Join(dir, fPub)); err == nil {
		vm.pk = rlwe.NewPublicKey(vm.params)
		if err := vm.pk.UnmarshalBinary(b); err != nil {
			return nil, fmt.Errorf("unmarshal pub: %w", err)
		}
		vm.encryptor = rlwe.NewEncryptor(vm.params, vm.pk)
	}
	if needSecret {
		b, err := os.ReadFile(filepath.Join(dir, fSec))
		if err != nil {
			return nil, fmt.Errorf("read sec: %w", err)
		}
		vm.sk = rlwe.NewSecretKey(vm.params)
		if err := vm.sk.UnmarshalBinary(b); err != nil {
			return nil, fmt.Errorf("unmarshal sec: %w", err)
		}
		vm.decryptor = rlwe.NewDecryptor(vm.params, vm.sk)
		vm.hasSecret = true
	}
	// The PUBLISHED evaluation keys, if the client-side setup wrote them. Read before
	// relin.bin because the published set carries the relinearization key too, and
	// keeping ONE published object as the authority on what the server switches under
	// is the point: two sources could disagree, and the evk expectations are derived
	// from whichever set this VM actually uses.
	//
	// ABSENT is not an error. A context predating clientSetup has none, and the legacy
	// "full" path still derives Galois keys from sk in loadHEVM. A context that HAS
	// them is the one a server VM can run against, because nothing here needs a secret
	// key.
	if b, err := os.ReadFile(filepath.Join(dir, fEvalKeys)); err == nil {
		ks := &rlwe.MemEvaluationKeySet{}
		if err := ks.UnmarshalBinary(b); err != nil {
			return nil, fmt.Errorf("unmarshal %s: %w", fEvalKeys, err)
		}
		vm.pubEvkSet = ks
		if rk, err := ks.GetRelinearizationKey(); err == nil && rk != nil {
			vm.rlk = rk
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, fBtpKeys)); err == nil {
		evk := &bootstrapping.EvaluationKeys{}
		if err := evk.UnmarshalBinary(b); err != nil {
			return nil, fmt.Errorf("unmarshal %s: %w", fBtpKeys, err)
		}
		vm.btpEvk = evk
	}
	// relin.bin is the pre-clientSetup spelling of the same key, so it is required
	// only when the published set did not supply one.
	if needRelin && vm.rlk == nil {
		b, err := os.ReadFile(filepath.Join(dir, fRelin))
		if err != nil {
			return nil, fmt.Errorf("read relin: %w", err)
		}
		vm.rlk = rlwe.NewRelinearizationKey(vm.params)
		if err := vm.rlk.UnmarshalBinary(b); err != nil {
			return nil, fmt.Errorf("unmarshal relin: %w", err)
		}
	}
	return vm, nil
}

func (vm *VM) loadHEVM(constPath, hevmPath string) error {
	cd, err := parseConstData(constPath)
	if err != nil {
		return err
	}
	vm.constData = cd

	bc, err := parseHEVM(hevmPath)
	if err != nil {
		return err
	}
	vm.bc = bc

	nCtxt := int(bc.numCtxtBuffer)
	if min := int(bc.argLen + bc.resLen); nCtxt < min {
		nCtxt = min
	}
	vm.ciphers = make([]*rlwe.Ciphertext, nCtxt)
	vm.plains = make([]*rlwe.Plaintext, bc.numPtxtBuffer)
	vm.plainSrc = make([]plainSpec, bc.numPtxtBuffer)

	vm.sidecarPath = hevmPath + ".sidecar.json"
	var edges []chainEdge
	vm.sidecar, edges = parseSidecar(vm.sidecarPath)
	// The declared dataflow, indexed the way ChainVerifier indexes it: it is what
	// decides which of this program's ports are ENDPOINTS the client must pin
	// (endpoint_expect.go).
	vm.buildEdgeIndex(edges)

	// The evaluator's key set. PUBLISHED keys win: when the client-side setup wrote
	// evalkeys.bin, this VM switches under exactly the keys the client generated and
	// pinned, and it needs no secret key to do so. That is what lets the prover run
	// with sk absent -- and it is the whole point, because a prover that can DERIVE
	// keys can derive a consistent alternative world and pin itself against it.
	//
	// Deriving from sk is the legacy "full" path, kept for contexts written before
	// clientSetup existed. It is announced, because a run that silently generated its
	// own Galois keys looks exactly like one switching under the client's.
	// RE-READ THE PUBLISHED KEYS BEFORE CHOOSING THE KEY SET.
	//
	// newVM loads evalkeys.bin at CONSTRUCTION, which is too early. The client setup
	// publishes this program's evaluation keys during LOAD -- runner.py calls
	// clientSetup from load(), after the HEVM object (and so this VM) exists -- so a
	// VM built first holds the PREVIOUS publication. The prover then key-switches
	// under the previous run's Galois key while the client pins the current one.
	//
	// The symptom is brutal to read: every coefficient of every rotate evk port
	// differs, deterministically, and it surfaces as
	//   [MISMATCH] g:evk[rotate__...] server's value differs from yours
	// which is precisely what a SUBSTITUTED KEY looks like. The check is right; the
	// key really was different.
	//
	// Relin hid it for a specific reason: vm.rlk traces back to relin.bin, which
	// create_context writes once and nothing regenerates, and clientSetup republishes
	// that same object -- so all 12 relin records matched while all 12 rotate records
	// failed, which is what made it look like a rotate-specific arithmetic bug rather
	// than staleness.
	//
	// Which keys exist is a property of the PROGRAM (the Galois elements come from
	// its rotation steps), so the published set is an input to loading a program, not
	// to constructing a VM. Reading it here makes the VM switch under whatever the
	// client published for THIS program, which is the whole point of publication.
	if vm.dir != "" {
		if b, err := os.ReadFile(filepath.Join(vm.dir, fEvalKeys)); err == nil {
			ks := &rlwe.MemEvaluationKeySet{}
			if err := ks.UnmarshalBinary(b); err != nil {
				return fmt.Errorf("unmarshal %s at load: %w", fEvalKeys, err)
			}
			vm.pubEvkSet = ks
			if rk, err := ks.GetRelinearizationKey(); err == nil && rk != nil {
				vm.rlk = rk
			}
		}
	}
	if vm.pubEvkSet != nil {
		vm.evkSet = vm.pubEvkSet
		if missing := vm.missingGaloisSteps(bc); len(missing) > 0 {
			// A rotation the published set has no key for cannot be evaluated, and
			// generating one here would defeat the publication. Fail loudly at load
			// rather than at the first rotate, where it reads as an evaluator error.
			return fmt.Errorf("published %s has no Galois key for rotation step(s) %v; "+
				"re-run the client setup against THIS program", fEvalKeys, missing)
		}
	} else if vm.hasSecret {
		// Rotation keys for exactly this program's steps — the traced key-switch path
		// proves one keyswitch per rotation (mirrors SEAL_HEVM::ensure_galois_keys_for_ops).
		var gks []*rlwe.GaloisKey
		if galEls := galoisElementsFor(vm.params, bc); len(galEls) > 0 {
			kgen := rlwe.NewKeyGenerator(vm.params)
			gks = kgen.GenGaloisKeysNew(galEls, vm.sk)
		}
		if vm.rlk != nil {
			// Kept on the VM, not just handed to the evaluator: the endpoint expectations
			// for a ROTATE board need the Galois key for that offset (evk_expect.go), and
			// the key set is the only place it lives.
			vm.evkSet = rlwe.NewMemEvaluationKeySet(vm.rlk, gks...)
		}
	}
	if vm.evkSet != nil {
		vm.eval = ckks.NewEvaluator(vm.params, vm.evkSet)
	}
	return nil
}

// galoisElementsFor is the set of Galois elements a PROGRAM needs: one per distinct
// non-zero rotation step its bytecode performs. Shared by the client-side setup that
// generates the keys and the legacy load path that derives them, so the published set
// and the derived set cover exactly the same steps by construction rather than by two
// copies of the same loop agreeing.
func galoisElementsFor(params ckks.Parameters, bc *bytecode) []uint64 {
	seen := map[int]bool{}
	var galEls []uint64
	for _, op := range bc.ops {
		if op.Opcode != 1 { // RotateC
			continue
		}
		step := int(int16(op.Rhs))
		if step != 0 && !seen[step] {
			seen[step] = true
			galEls = append(galEls, params.GaloisElementForRotation(step))
		}
	}
	return galEls
}

// missingGaloisSteps are the program's rotation steps the loaded key set cannot
// serve. A published set is generated against ONE program; running a different one
// against it is a setup mistake, and it must not degrade into a runtime failure that
// looks like a key-switch bug.
func (vm *VM) missingGaloisSteps(bc *bytecode) []int {
	var missing []int
	seen := map[int]bool{}
	for _, op := range bc.ops {
		if op.Opcode != 1 {
			continue
		}
		step := int(int16(op.Rhs))
		if step == 0 || seen[step] {
			continue
		}
		seen[step] = true
		// No key set at all means no key for any step. Answering that rather than
		// dereferencing is what makes this safe to call before the evaluator is built
		// -- and "everything is missing" is the honest answer, not a special case.
		if vm.evkSet == nil {
			missing = append(missing, step)
			continue
		}
		gk, err := vm.evkSet.GetGaloisKey(vm.params.GaloisElementForRotation(step))
		if err != nil || gk == nil {
			missing = append(missing, step)
		}
	}
	return missing
}

func (vm *VM) resetResDst() {
	for i := uint64(0); i < vm.bc.resLen; i++ {
		vm.bc.resDst[i] = i + vm.bc.argLen
	}
}

// encode tiles values across the slots and encodes at the given Hecate level
// (which equals the Lattigo level: both run 0..L-1 with L-1 = top) and scale.
// plainSpec remembers what an ENCODE op was given, so the same plaintext can be
// re-encoded later at a scale that is not a power of two.
type plainSpec struct {
	values []float64
	level  int
	known  bool
}

// reencodeAt re-encodes plaintext register `rhs` at ciphertext `ct`'s LIVE scale.
//
// WHY. The compiler emits every ENCODE at `scale = <waterline>`, i.e. exactly
// 2^wl, but a rescale divides by the chain's actual prime, which is never a power
// of two (this chain's Q primes are 30.04-31.43 bits). So by the time a ciphertext
// reaches an addcp its true scale has drifted from the label -- 0.98 bits after one
// rescale, ~5 bits deep into a two-layer circuit -- and adding a 2^wl plaintext to
// it adds the wrong number. This used to be papered over by assigning the
// plaintext's scale onto the ciphertext, which silently discarded the drift.
//
// The ciphertext's scale is public: it rides along in rlwe.MetaData, is a
// deterministic function of the program and the parameters, and is independent of
// the encrypted values. Lattigo's own Add takes this exact route when handed raw
// values (schemes/ckks/evaluator.go: "pt.MetaData = op0.MetaData ... notably
// matches scales").
//
// Proof-safety: this changes only the plaintext OPERAND's encoding, never the op
// -- the add stays a plain add, so no unproven arithmetic is introduced, and
// tracePlainop dumps the plaintext actually used. The client-side probe
// (client_setup.go) runs this same interpreter, so the expectation the verifier
// pins is recomputed independently rather than taken from the prover.
//
// Returns nil when there is nothing to do (scales already equal) or when the
// source values were not recorded, in which case the caller keeps the old
// behaviour.
func (vm *VM) reencodeAt(rhs uint16, ct *rlwe.Ciphertext) *rlwe.Plaintext {
	if int(rhs) >= len(vm.plainSrc) {
		return nil
	}
	spec := vm.plainSrc[rhs]
	if !spec.known {
		return nil
	}
	if vm.plains[rhs] != nil && vm.plains[rhs].Scale.Cmp(ct.Scale) == 0 {
		return nil
	}
	pt, err := vm.encodeScale(spec.values, spec.level, ct.Scale)
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] addcp re-encode failed:", err)
		return nil
	}
	return pt
}

// encodeScale is encode with an exact (not necessarily power-of-two) scale.
func (vm *VM) encodeScale(values []float64, level int, scale rlwe.Scale) (*rlwe.Plaintext, error) {
	if len(values) == 0 {
		values = []float64{0.0}
	}
	data := make([]float64, vm.slots)
	for i := range data {
		data[i] = values[i%len(values)]
	}
	if max := vm.params.MaxLevel(); level > max {
		level = max
	}
	if level < 0 {
		level = 0
	}
	pt := ckks.NewPlaintext(vm.params, level)
	pt.Scale = scale
	if err := vm.encoder.Encode(data, pt); err != nil {
		return nil, fmt.Errorf("encodeScale: %w", err)
	}
	return pt, nil
}

func (vm *VM) encode(values []float64, level int, scale uint64) (*rlwe.Plaintext, error) {
	if len(values) == 0 {
		values = []float64{0.0}
	}
	data := make([]float64, vm.slots)
	for i := range data {
		data[i] = values[i%len(values)]
	}
	// Match SEAL's encode_internal: its `for(i=L-1; i>level; i--) modswitch`
	// loop leaves the plaintext at min(level, L-1) — i.e. the compiler's level
	// numbering can exceed the chain length and simply means "top". Clamp so
	// NewPlaintext (which rejects level > MaxLevel) sees a valid level.
	if max := vm.params.MaxLevel(); level > max {
		level = max
	}
	if level < 0 {
		level = 0
	}
	pt := ckks.NewPlaintext(vm.params, level)
	pt.Scale = rlwe.NewScale(math.Exp2(float64(scale)))
	if err := vm.encoder.Encode(data, pt); err != nil {
		return nil, fmt.Errorf("encode: %w", err)
	}
	return pt, nil
}

func (vm *VM) preprocess() error {
	for _, op := range vm.bc.ops {
		if op.Opcode != 0 { // ENCODE
			continue
		}
		var src []float64
		if op.Lhs == 0xFFFF { // identity
			src = []float64{1.0}
		} else if int(op.Lhs) < len(vm.constData) {
			src = vm.constData[op.Lhs]
		}
		level := int(op.Rhs >> 10)
		scale := uint64(op.Rhs & 0x3FF)
		pt, err := vm.encode(src, level, scale)
		if err != nil {
			return err
		}
		vm.plains[op.Dst] = pt
		if int(op.Dst) < len(vm.plainSrc) {
			vm.plainSrc[op.Dst] = plainSpec{values: src, level: level, known: true}
		}
	}
	vm.planPlainScales()
	return nil
}

func (vm *VM) encryptInput(i int, values []float64) error {
	pt, err := vm.encode(values, int(vm.bc.argLevel[i]), vm.bc.argScale[i])
	if err != nil {
		return err
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		return fmt.Errorf("encrypt: %w", err)
	}
	vm.ciphers[i] = ct
	// KEPT for the client's boundary pinning. Ciphertext registers are reused: on
	// ToyMulcp the program's input and its result both live in register 0, so reading
	// the register after the run yields the RESULT where the input net expects the
	// input. The client pins what it ENCRYPTED, which is this, and registers are a
	// server-side detail it should not have to reason about.
	if len(vm.clientArgs) < len(vm.ciphers) {
		grown := make([]*rlwe.Ciphertext, len(vm.ciphers))
		copy(grown, vm.clientArgs)
		vm.clientArgs = grown
	}
	if i < len(vm.clientArgs) {
		vm.clientArgs[i] = ct
	}
	return nil
}

func (vm *VM) decryptInto(i int, dat []float64) error {
	pt := vm.decryptor.DecryptNew(vm.ciphers[i])
	vals := make([]float64, vm.slots)
	if err := vm.encoder.Decode(pt, vals); err != nil {
		return fmt.Errorf("decode: %w", err)
	}
	copy(dat, vals)
	return nil
}

func (vm *VM) run() {
	vm.opIndex = 0
	vm.aliasOf = map[uint16]uint16{}
	var fheNs int64 // cumulative FHE-execution + trace-capture wall time (CPU)
	runT0 := time.Now()
	for _, op := range vm.bc.ops {
		opT0 := time.Now()
		if vm.debug {
			fmt.Fprintf(os.Stderr, "op[%d] opcode=%d dst=%d lhs=%d rhs=%d\n",
				vm.opIndex, op.Opcode, op.Dst, op.Lhs, op.Rhs)
		}
		// The op's ciphertext operands in BOARD SLOT order, and its plaintext one,
		// read BEFORE it runs: `dst` may be one of them, and the endpoint
		// expectations (endpoint_expect.go) are about the values the board saw.
		// Lattigo writes results into fresh polys, so holding the pointers is
		// enough -- the register entry is replaced, the object is not mutated.
		ins, pt := vm.opOperands(op)
		vm.ptBound = nil
		switch op.Opcode {
		case 0: // Encode (done in preprocess)
		case 1:
			vm.rotate(op.Dst, op.Lhs, int16(op.Rhs))
		case 2:
			vm.negate(op.Dst, op.Lhs)
		case 3:
			vm.rescale(op.Dst, op.Lhs)
		case 4:
			vm.modswitch(op.Dst, op.Lhs, int16(op.Rhs))
		case 6:
			vm.addcc(op.Dst, op.Lhs, op.Rhs)
		case 7:
			vm.addcp(op.Dst, op.Lhs, op.Rhs)
		case 8:
			vm.mulcc(op.Dst, op.Lhs, op.Rhs)
		case 9:
			vm.mulcp(op.Dst, op.Lhs, op.Rhs)
		case 10:
			vm.bootstrap(op.Dst, op.Lhs, int(op.Rhs))
		case 0xffff: // sentinel / deleted op (SEAL ignores it)
		default:
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] unsupported opcode %d\n", op.Opcode)
		}
		if ins != nil || pt != nil {
			if vm.ptBound != nil {
				pt = vm.ptBound
			}
			vm.expectOpEndpoints(vm.opIndex, op.Dst, ins, pt, vm.ciphers[op.Dst])
			// PROBE: record the SHAPE of the boundary ciphertext nets -- which net
			// name, which ciphertext register, which limbs. The probe is the only
			// thing that knows it exactly, because the limb range is the consuming
			// op's RESULT level and that is a fact about the schedule, not one the
			// client can read off the ciphertext it encrypted. The client fills in the
			// values afterwards (clientPinIO); this records only where they go.
			if vm.probe {
				vm.recordBoundaryShape(vm.opIndex, op, ins, vm.ciphers[op.Dst])
			}
		}
		// After the op's operands were recorded: an identity copy (rotate by 0) makes
		// dst an alias of its source's root; any other write ends dst's alias.
		if op.Opcode == 1 && int16(op.Rhs) == 0 {
			root := op.Lhs
			if r, ok := vm.aliasOf[root]; ok {
				root = r
			}
			vm.aliasOf[op.Dst] = root
		} else {
			delete(vm.aliasOf, op.Dst)
		}
		fheNs += time.Since(opT0).Nanoseconds()
		vm.opIndex++
	}
	// fheNs = FHE execution + trace capture + (any proof-submit backpressure wait);
	// runT0..now also covers proofs that overlapped execution.
	fmt.Fprintf(os.Stderr, "[timing] lattigo_fhe+capture+submit = %.2fs (run loop %.2fs)\n",
		float64(fheNs)/1e9, time.Since(runT0).Seconds())
	// Block until every per-op proof dispatched during the run has finished, so
	// the process doesn't exit with proofs still in flight.
	poolT0 := time.Now()
	vm.waitProofs()
	fmt.Fprintf(os.Stderr, "[timing] proof drain after run loop = %.2fs\n",
		time.Since(poolT0).Seconds())
	// The endpoint expectations collected while the ops ran. Written here rather
	// than as each op finishes so the file is either complete or absent -- a
	// partial manifest reports the missing nets as [UNPINNED], which reads like a
	// gap in the check rather than an interrupted run.
	//
	// ONLY IN PROBE MODE. A proving run must not author the file that judges it: the
	// values would come from the same process that produced the proofs, so every net
	// would be compared against the prover's own account of itself. The expectations
	// are written by the client-side setup pass instead (client_setup.go), and a
	// proving run collects nothing because newVM leaves vm.exp.path empty for it.
	if vm.probe {
		if err := vm.exp.flush("client setup probe"); err != nil {
			fmt.Fprintln(os.Stderr, "[expect] writing expectations:", err)
		}
	}
}

func chk(err error, what string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] %s: %v\n", what, err)
	}
}

func (vm *VM) rotate(dst, src uint16, offset int16) {
	if offset == 0 {
		vm.ciphers[dst] = vm.ciphers[src].CopyNew()
		return
	}
	in := vm.ciphers[src]

	// SEAL-style instrumented rotate: when traced, ckks.AutomorphismTraced both
	// produces the rotated result and emits the engine's real Galois key-switch +
	// output-automorphism internals (no replay). Reuses the relin sink path (the
	// ROTATE_ topology keys select the rotate circuit in the C++ dispatch).
	entries := vm.sidecar[vm.opIndex]
	if len(entries) == 0 {
		out, err := vm.eval.RotateNew(in, int(offset))
		chk(err, "rotate")
		vm.ciphers[dst] = out
		return
	}
	out, modCount, pPrime, buf, ok := vm.captureRotateTrace(in, offset)
	if !ok {
		o, err := vm.eval.RotateNew(in, int(offset))
		chk(err, "rotate")
		vm.ciphers[dst] = o
		return
	}
	vm.ciphers[dst] = out
	if os.Getenv("HECATE_VFHE_SINK") == "selfcheck" {
		vm.selfCheckRotate(buf, int(modCount))
	}
	if vm.debug {
		for _, e := range entries {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] trace rotate op=%d limb=%d key=%s P=%d bytes=%d\n",
				e.OpIndex, e.LimbIndex, e.TopologyKey, pPrime, len(buf))
		}
	}
	vm.proveLattigoRelin(entries, buf, int(modCount), pPrime)
}

func (vm *VM) negate(dst, src uint16) {
	in := vm.ciphers[src]
	out, err := vm.eval.MulNew(in, -1)
	chk(err, "negate")
	vm.ciphers[dst] = out
	if entries := vm.sidecar[vm.opIndex]; len(entries) > 0 {
		vm.traceNegate(in, out, entries)
	}
}

// traceNegate dumps [operand ct][result ct] per vfhe::layout_negate. Negation is
// pointwise per limb, so the board is c = -a over ctSize*N columns.
func (vm *VM) traceNegate(a, c *rlwe.Ciphertext, entries []traceEntry) {
	N := 1 << vm.logN
	modCount := a.Level() + 1
	perOperand := len(a.Value) * bytesPerPoly(N, modCount)
	total := 2 * perOperand
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, a)
	vm.dumpCT(perOperand, modCount, c)
	vm.fireSink(entries, modCount, total, "negate")
}

func (vm *VM) rescale(dst, src uint16) {
	in := vm.ciphers[src]
	if in.Level() < 1 {
		// No prime left to drop — happens only when an upstream op (e.g. a
		// failed bootstrap on too-small params) left the ciphertext exhausted.
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] rescale skipped: ciphertext at level 0")
		vm.ciphers[dst] = in.CopyNew()
		return
	}
	inLimbs := in.Level() + 1
	out := ckks.NewCiphertext(vm.params, in.Degree(), in.Level()-1)

	// SEAL-style instrumented rescale: when this op is traced, ckks.RescaleTraced
	// both produces the result and emits the engine's REAL divide-and-round
	// internals (no replay). Otherwise run the plain (faster) Rescale.
	entries := vm.sidecar[vm.opIndex]
	if len(entries) == 0 {
		chk(vm.eval.Rescale(in, out), "rescale")
		vm.ciphers[dst] = out
		return
	}
	buf, modCount, qLast, ok := vm.captureRescale(in, out)
	if !ok {
		// Instrumentation unavailable (e.g. multi-rescale) — fall back so the
		// circuit still runs, just without this op's proof.
		chk(vm.eval.Rescale(in, out), "rescale")
		vm.ciphers[dst] = out
		return
	}
	vm.ciphers[dst] = out
	vm.fireRescaleSink(entries, buf, int(modCount), inLimbs, qLast)
}

// fireRescaleSink runs the selfcheck (layout/math validation) and the prover
// seam for a captured rescale trace. Counterpart of fireSink for add/mul, but
// rescale also carries q_last (aux_prime) and the full in-limb count the layout
// needs.
func (vm *VM) fireRescaleSink(entries []traceEntry, buf []byte, modCount, inLimbs int, qLast uint64) {
	if os.Getenv("HECATE_VFHE_SINK") == "selfcheck" {
		vm.selfCheckRescale(buf, inLimbs)
	}
	if vm.debug {
		for _, e := range entries {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] trace rescale op=%d limb=%d key=%s qLast=%d bytes=%d\n",
				e.OpIndex, e.LimbIndex, e.TopologyKey, qLast, len(buf))
		}
	}
	vm.proveLattigoRescale(entries, buf, modCount, qLast)
}

func (vm *VM) modswitch(dst, src uint16, downFactor int16) {
	in := vm.ciphers[src]
	out := in.CopyNew()
	drop := int(downFactor)
	if drop > out.Level() { // never drop past level 0
		drop = out.Level()
	}
	if drop > 0 {
		vm.eval.DropLevel(out, drop)
	}
	vm.ciphers[dst] = out
	if entries := vm.sidecar[vm.opIndex]; len(entries) > 0 {
		vm.traceModswitch(in, out, entries)
	}
}

// traceModswitch dumps [operand][result] per vfhe::layout_modswitch, BOTH at the
// RESULT (surviving) limb count. dumpCT writes only the first modCount limbs, so
// passing the post-drop count truncates the operand to exactly the limbs the board
// binds; the dropped ones have no consumer and nothing provable about them.
func (vm *VM) traceModswitch(a, c *rlwe.Ciphertext, entries []traceEntry) {
	N := 1 << vm.logN
	modCount := c.Level() + 1 // surviving limbs
	perOperand := len(c.Value) * bytesPerPoly(N, modCount)
	total := 2 * perOperand
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, a)
	vm.dumpCT(perOperand, modCount, c)
	vm.fireSink(entries, modCount, total, "modswitch")
}

// bootstrap (opcode 10) refreshes a ciphertext. We do the REAL Lattigo CKKS
// bootstrapping (not SEAL's decrypt/re-encrypt cheat) — the whole point of
// using a library that supports it. The catch: real bootstrapping needs
// bootstrappable params (N>=2^15, a long modulus chain ~768+ bits); the small
// provable params (N=4096, ~7x 28-bit primes) the prover requires CANNOT
// bootstrap. With those params this reports an honest error rather than
// silently decrypting. For shallow provable circuits the bootstrap op is a
// management artifact — recompile with a non-bootstrapping management so it
// never appears. A clearly-insecure decrypt/re-encrypt shim remains available
// behind HECATE_INSECURE_REFRESH=1 purely for test continuity.
func (vm *VM) bootstrap(dst, src uint16, targetLevel int) {
	if os.Getenv("HECATE_INSECURE_REFRESH") == "1" {
		vm.insecureRefresh(dst, src, targetLevel)
		return
	}
	out, err := vm.realBootstrap(src)
	if err != nil {
		vm.warnBootstrapOnce(err)
		// Can't refresh; leave the ciphertext as-is. Downstream ops that needed
		// the refresh will degrade — this circuit isn't runnable on these params.
		vm.ciphers[dst] = vm.ciphers[src].CopyNew()
		return
	}
	vm.ciphers[dst] = out
}

func (vm *VM) realBootstrap(src uint16) (*rlwe.Ciphertext, error) {
	if err := vm.ensureBootstrapper(); err != nil {
		return nil, err
	}
	// HECATE_BTP_DEBUG: report the ACTUAL level/scale of the ciphertext entering
	// bootstrap. Lattigo requires an exact-power-of-two scale when the input is at
	// level 0, and the bootstrap's output precision is (fixed circuit noise)/scale —
	// so a scale that has drifted below the compiler's nominal model shows up here
	// as lost bits, not as an error.
	if os.Getenv("HECATE_BTP_DEBUG") != "" {
		ct := vm.ciphers[src]
		fmt.Fprintf(os.Stderr,
			"[btp-debug] IN  level=%d scale=2^%.3f  (params default 2^%.3f, minInputLevel=%d)\n",
			ct.Level(), ct.Scale.Log2(), vm.params.DefaultScale().Log2(),
			vm.btpEval.MinimumInputLevel())
	}
	// THE SETUP PROBE RECORDS THE BOOTSTRAP'S INPUT SHAPE. The bootstrap plan probe
	// (EmitBootstrapPlan) runs one bootstrap on its own ciphertext, and two of the
	// constants it pins -- ScaleDown's scale-up and ModUp's message-ratio scalar --
	// are functions of the INPUT's level and scale. A probe at some default shape
	// pins constants the real program never uses. The client-setup probe walks the
	// real program's schedule, so it knows the exact (level, scale) each bootstrap
	// sees; it writes them beside the context for the plan probe to encrypt at.
	if vm.probe && vm.exp.want() {
		vm.recordBootstrapInputShape(vm.ciphers[src])
	}
	// When vFHE proof capture is on, route through captureModUp so the whole
	// bootstrap (ScaleDown, ModUp, CoeffsToSlots, EvalMod, SlotsToCoeffs) is
	// captured from the real engine, then run the 5-gadget proveBootstrap over it.
	if sink := os.Getenv("HECATE_VFHE_SINK"); sink == "selfcheck" || sink == "lattice" {
		out, ms, levelQ, levelP, ok := vm.captureModUp(src)
		if ok {
			vm.proveBootstrap(ms, levelQ, levelP)
			if vm.debug {
				fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] bootstrap captured: levelQ=%d levelP=%d\n", levelQ, levelP)
			}
			return out, nil
		}
		// captureModUp failed (e.g. bootstrap error) — fall through to plain path.
	}
	return vm.btpEval.Bootstrap(vm.ciphers[src])
}

func (vm *VM) warnBootstrapOnce(err error) {
	if vm.warnedBtp {
		return
	}
	vm.warnedBtp = true
	fmt.Fprintf(os.Stderr,
		"[LATTIGO_HEVM] real CKKS bootstrapping failed: %v\n"+
			"  Bootstrapping needs N>=2^15 + a long modulus chain; the provable params "+
			"(N=%d, %d primes) are too small. This circuit's bootstrap ops come from a "+
			"bootstrapping management policy — recompile with a non-bootstrapping "+
			"management so they don't appear, or set HECATE_INSECURE_REFRESH=1 for an "+
			"insecure decrypt/re-encrypt test shim.\n", err, 1<<vm.logN, vm.L)
}

// ensureBootstrapper lazily builds Lattigo's bootstrapping evaluator. MIXED
// CHAIN: vm.params is the 28-bit custom prover-bound RESIDUAL (where the proven
// computation lives); the default btpLit makes Lattigo EXTEND it with its own
// ~60-bit primes for the (unproven) CoeffsToSlots/EvalMod/SlotsToCoeffs stages.
// So proofs stay 28-bit and bootstrapping uses 60-bit — the zk-SNARK never
// touches the 60-bit stages. Needs LogN>=15 (bootstrapping is infeasible at
// N=4096) and a residual small enough to fit the budget alongside the stages.
func (vm *VM) ensureBootstrapper() error {
	if vm.btpEval != nil {
		return nil
	}
	// A PUBLISHED bootstrapping key set needs no secret key. Only the derive-it-here
	// fallback does, which is why this guard moved below the published check: a server
	// VM bootstraps under the client's keys, and requiring sk to do so is exactly the
	// coupling this change removes.
	if vm.btpEvk == nil && !vm.hasSecret {
		return fmt.Errorf("bootstrapping needs either published %s or the secret key",
			fBtpKeys)
	}
	btpParams, err := vm.bootstrapParams()
	if err != nil {
		return err
	}
	// The PUBLISHED set wins, for the same reason the Galois keys do: bootstrapping is
	// a key-switch under keys the client generated, and a prover that mints its own
	// can bootstrap into whatever it likes and pin itself against it.
	evk := vm.btpEvk
	if evk == nil {
		if evk, _, err = btpParams.GenEvaluationKeys(vm.sk); err != nil {
			return fmt.Errorf("bootstrapping key generation: %w", err)
		}
	}
	eval, err := bootstrapping.NewEvaluator(btpParams, evk)
	if err != nil {
		return fmt.Errorf("bootstrapping evaluator: %w", err)
	}
	vm.btpEval = eval
	return nil
}

// bootstrapParams derives the bootstrapping parameters for this VM. Split out of
// ensureBootstrapper so the client-side setup can generate the key set against
// EXACTLY the parameters a run will bootstrap under -- a second copy of this literal
// would be free to drift, and a key set generated under drifted parameters fails as
// an evaluator error rather than as the setup mistake it is.
func (vm *VM) bootstrapParams() (bootstrapping.Parameters, error) {
	// Default btpLit => 60-bit bootstrap stages (EvalMod LogScale 60, etc.), but
	// PIN those stage primes to the catalog so every
	// bootstrap-chain prime is catalog-bound (hence SNARK-provable) rather than
	// auto-generated. The stage pool groups catalog primes by bit-size; Lattigo
	// draws the sizes its circuit needs (39/56/57/60/61/62) from it.
	cat, err := loadCatalog()
	if err != nil {
		return bootstrapping.Parameters{}, fmt.Errorf("bootstrapping catalog load: %w", err)
	}
	pool, err := stagePrimePool(cat)
	if err != nil {
		return bootstrapping.Parameters{}, fmt.Errorf("bootstrapping stage pool: %w", err)
	}
	btpLit := bootstrapping.ParametersLiteral{
		LogN:           utils.Pointy(vm.logN),
		StagePrimePool: pool,
	}
	// SPARSE PACKING (HECATE_LATTIGO_BTP_LOGSLOTS). With the default LogSlots the
	// bootstrap is densely packed, and three of its operations reduce to nothing:
	// Trace's gap is 1 so the SubSum ladder is the identity, CoeffsToSlots produces
	// a separate ctImag rather than repacking, and SlotsToCoeffs recombines instead
	// of consuming ctReal directly. Those paths are captured but never execute, so
	// nothing exercises them. Setting LogSlots below LogN-1 turns them all on.
	if ls := envInt("HECATE_LATTIGO_BTP_LOGSLOTS", 0); ls > 0 {
		btpLit.LogSlots = utils.Pointy(ls)
	}
	// BOOTSTRAP CIRCUIT DEPTH. The default chain (CoeffsToSlots 4x56, SlotsToCoeffs
	// 3x39, EvalMod deg 30 / double-angle 3) consumes ~1002 bits of Q, which puts
	// log2(Q*P) at ~1246 -- above the 128-bit ceiling for every ring below 2^16.
	// Cutting the factorization depth trades modulus for ROTATIONS: a shallower
	// linear transform is one wider matrix, so its BSGS decomposition needs more
	// baby/giant steps, and every one of those is a proof. These knobs exist to
	// make that trade measurable rather than assumed.
	if d := envInt("HECATE_LATTIGO_BTP_C2S_DEPTH", 0); d > 0 {
		f := make([][]int, d)
		for i := range f {
			f[i] = []int{1, envInt("HECATE_LATTIGO_BTP_C2S_LOGSCALE", 56)}
		}
		btpLit.CoeffsToSlotsFactorizationDepthAndLogScales = f
	}
	if d := envInt("HECATE_LATTIGO_BTP_S2C_DEPTH", 0); d > 0 {
		f := make([][]int, d)
		for i := range f {
			f[i] = []int{1, envInt("HECATE_LATTIGO_BTP_S2C_LOGSCALE", 39)}
		}
		btpLit.SlotsToCoeffsFactorizationDepthAndLogScales = f
	}
	if v := envInt("HECATE_LATTIGO_BTP_MOD1_DEGREE", 0); v > 0 {
		btpLit.Mod1Degree = utils.Pointy(v)
	}
	if v := envInt("HECATE_LATTIGO_BTP_DOUBLE_ANGLE", 0); v > 0 {
		btpLit.DoubleAngle = utils.Pointy(v)
	}
	btpParams, err := bootstrapping.NewParametersFromLiteral(vm.params, btpLit)
	if err != nil {
		return bootstrapping.Parameters{}, fmt.Errorf("bootstrapping parameters: %w", err)
	}
	return btpParams, nil
}

// bootstrapKeysFor generates the bootstrapping key set for THIS VM's parameters, for
// the client-side setup to publish. It reuses ensureBootstrapper's parameter
// derivation by building the evaluator and asking for the keys alongside it, so the
// published set is the one a run would have generated -- two independent spellings of
// the same literal would be free to drift.
func (vm *VM) bootstrapKeysFor() (*bootstrapping.EvaluationKeys, error) {
	if !vm.hasSecret {
		return nil, fmt.Errorf("generating %s needs the secret key", fBtpKeys)
	}
	if vm.btpEvk != nil {
		return vm.btpEvk, nil
	}
	btpParams, err := vm.bootstrapParams()
	if err != nil {
		return nil, err
	}
	evk, _, err := btpParams.GenEvaluationKeys(vm.sk)
	if err != nil {
		return nil, fmt.Errorf("bootstrapping key generation: %w", err)
	}
	return evk, nil
}

// insecureRefresh is the SEAL-style decrypt -> re-encode -> re-encrypt shim.
// INSECURE (the evaluator uses the secret key) — test-only, gated by env.
func (vm *VM) insecureRefresh(dst, src uint16, targetLevel int) {
	if !vm.hasSecret {
		vm.ciphers[dst] = vm.ciphers[src].CopyNew()
		return
	}
	pt := vm.decryptor.DecryptNew(vm.ciphers[src])
	vals := make([]float64, vm.slots)
	chk(vm.encoder.Decode(pt, vals), "refresh decode")
	scaleExp := uint64(math.Round(vm.ciphers[src].Scale.Log2()))
	npt, err := vm.encode(vals, targetLevel, scaleExp)
	if err != nil {
		chk(err, "refresh encode")
		return
	}
	ct, err := vm.encryptor.EncryptNew(npt)
	chk(err, "refresh encrypt")
	vm.ciphers[dst] = ct
}


// SCALE DRIFT DIAGNOSTIC (HECATE_SCALE_DEBUG=1).
//
// A rescale divides the ciphertext by the REAL prime q_i, so the scale after
// mul+rescale is Delta^2/q_i -- not Delta. The catalog's chain spans 2^30.04..2^31.21
// against rescaling_factor 30, so every rescale shrinks the true scale by up to ~1.2
// bits and the loss COMPOUNDS. Nothing reported that, and the ops below then align
// scales by ASSIGNMENT (a.Scale = b.Scale), which relabels a ciphertext without
// touching its coefficients: the drift is silently absorbed into the result and
// surfaces only as an attenuated answer at the end.
//
// Measured on ToyAllOps: three rescales, output = 0.125*expected + noise, i.e. 2^-3
// -- one bit per rescale, exactly the model above. This print is what makes that
// visible at the op that causes it rather than in an RMS at the end.
func (vm *VM) scaleDrift(op string, ctScale, otherScale rlwe.Scale) {
	if os.Getenv("HECATE_SCALE_DEBUG") == "" {
		return
	}
	d := ctScale.Log2() - otherScale.Log2()
	if d < 0 {
		d = -d
	}
	if d < 1e-6 {
		return
	}
	fmt.Fprintf(os.Stderr,
		"[scale] op%d %s: ct=2^%.4f other=2^%.4f  drift=%.4f bits — aligning by "+
			"ASSIGNMENT discards this\n",
		vm.opIndex, op, ctScale.Log2(), otherScale.Log2(), ctScale.Log2()-otherScale.Log2())
}

func (vm *VM) addcc(dst, lhs, rhs uint16) {
	a, b := vm.ciphers[lhs], vm.ciphers[rhs]
	vm.scaleDrift("addcc", a.Scale, b.Scale)
	// DO NOT align by assignment. `a.Scale = b.Scale` relabels the left operand
	// without touching its values, so a ciphertext carrying a drifted scale is read
	// at the wrong one and the sum is off by exactly the drift. Measured on the
	// degree-8 sigmoid: op46 reports drift=1.0620 bits and the answer comes back
	// 2.0891x too large -- 2^1.0620 = 2.0876. It is order-dependent, because only
	// the LEFT operand is relabelled: writing the same add the other way round put
	// the error on a 1e-6 term and looked correct.
	//
	// Lattigo's evaluateInPlace already compares the two scales and multiplies the
	// smaller-scaled operand up before adding, so the fix is to let it see the real
	// scales rather than pre-flattening them.
	out, err := vm.eval.AddNew(a, b)
	chk(err, "addcc")
	vm.ciphers[dst] = out
	if entries := vm.sidecar[vm.opIndex]; len(entries) > 0 {
		vm.traceAdd(a, b, out, entries)
	}
}

func (vm *VM) addcp(dst, lhs, rhs uint16) {
	a := vm.ciphers[lhs]
	p := vm.plains[rhs]
	vm.scaleDrift("addcp", a.Scale, p.Scale)
	// Re-encode the constant at the ciphertext's LIVE scale. Falls back to the old
	// align-by-assignment only when the ENCODE source was not recorded.
	if fresh := vm.reencodeAt(rhs, a); fresh != nil {
		p = fresh
		vm.ptBound = p // pin the encoding the board binds, not the register's
	} else {
		a.Scale = p.Scale
	}
	out, err := vm.eval.AddNew(a, p)
	chk(err, "addcp")
	vm.ciphers[dst] = out
	if entries := vm.sidecar[vm.opIndex]; len(entries) > 0 {
		vm.tracePlainop(a, p, out, entries, false)
	}
}

func (vm *VM) mulcc(dst, lhs, rhs uint16) {
	a, b := vm.ciphers[lhs], vm.ciphers[rhs]
	entries := vm.sidecar[vm.opIndex]
	if len(entries) == 0 {
		out, err := vm.eval.MulRelinNew(a, b)
		chk(err, "mulcc")
		vm.ciphers[dst] = out
		return
	}
	// Split the op's marks: multiply marks read the size-3 product; relin marks
	// read the (fused) key-switch of c2 back into c0/c1.
	var mulEntries, relinEntries []traceEntry
	multiP := false
	for _, e := range entries {
		if e.OpKind == "relin" || isMultiPRelinKind(e.OpKind) {
			relinEntries = append(relinEntries, e)
			multiP = multiP || isMultiPRelinKind(e.OpKind)
		} else {
			mulEntries = append(mulEntries, e)
		}
	}
	// Capture the size-3 PRE-relinearization product (matches mul_traced /
	// layout_mul + prove_multiplication).
	prod, err := vm.eval.MulNew(a, b)
	chk(err, "mulcc(no-relin)")
	if len(mulEntries) > 0 {
		vm.traceMul(a, b, prod, mulEntries)
	}
	if len(relinEntries) == 0 {
		relinned, err := vm.eval.RelinearizeNew(prod)
		chk(err, "relinearize")
		vm.ciphers[dst] = relinned
		return
	}
	// nP >= 2 special primes: the split multi-P key-switch the compiler planned
	// (program_relin_multip.go). A single-P RELIN_ plan under a multi-P chain (or
	// the reverse) cannot be traced; it falls through and its boards go MISSING.
	if multiP && len(vm.params.P()) >= 2 {
		if r := vm.relinMultiPProgram(prod, relinEntries); r != nil {
			vm.ciphers[dst] = r
			return
		}
		r, err := vm.eval.RelinearizeNew(prod)
		chk(err, "relinearize")
		vm.ciphers[dst] = r
		return
	}
	if multiP {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] op %d: the plan is a multi-P relin but "+
			"the chain has nP=%d; its boards will be MISSING\n", vm.opIndex, len(vm.params.P()))
		r, err := vm.eval.RelinearizeNew(prod)
		chk(err, "relinearize")
		vm.ciphers[dst] = r
		return
	}
	// Instrumented relinearization: captureRelinTrace produces the result AND the
	// real key-switch trace in one pass.
	relinned, buf, modCount, pPrime, ok := vm.captureRelinTrace(prod)
	if !ok {
		r, err := vm.eval.RelinearizeNew(prod)
		chk(err, "relinearize")
		vm.ciphers[dst] = r
		return
	}
	vm.ciphers[dst] = relinned
	vm.fireRelinSink(relinEntries, buf, int(modCount), pPrime)
}

// fireRelinSink runs the selfcheck (layout/math validation) and the prover seam
// for a captured relin (key-switch) trace, carrying the special prime P as
// aux_prime (mirrors fireRescaleSink for the rescale producing side).
func (vm *VM) fireRelinSink(entries []traceEntry, buf []byte, modCount int, pPrime uint64) {
	if os.Getenv("HECATE_VFHE_SINK") == "selfcheck" {
		vm.selfCheckRelin(buf, modCount)
	}
	if vm.debug {
		for _, e := range entries {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] trace relin op=%d limb=%d key=%s P=%d bytes=%d\n",
				e.OpIndex, e.LimbIndex, e.TopologyKey, pPrime, len(buf))
		}
	}
	vm.proveLattigoRelin(entries, buf, modCount, pPrime)
}

func (vm *VM) mulcp(dst, lhs, rhs uint16) {
	a := vm.ciphers[lhs]
	pt := vm.plains[rhs]
	if s, ok := vm.ptScaleFor[int(vm.opIndex)]; ok {
		spec := vm.plainSrc[rhs]
		p, err := vm.encodeScale(spec.values, spec.level, s)
		chk(err, "mulcp re-encode")
		if err == nil {
			pt = p
			vm.ptBound = p // pin the encoding the board binds, not the register's
		}
	}
	vm.scaleDrift("mulcp", a.Scale, pt.Scale)
	out, err := vm.eval.MulNew(a, pt)
	chk(err, "mulcp")
	vm.ciphers[dst] = out
	if entries := vm.sidecar[vm.opIndex]; len(entries) > 0 {
		vm.tracePlainop(a, pt, out, entries, true)
	}
}

// ---- trace extraction ----
//
// Buffer layout matches vfhe::layout_add / layout_mul: contiguous regions of
// whole ciphertexts; within a region, poly-major then limb-major then coeff
// (u64), i.e. data[poly][limb][coeff]. The values are Lattigo's NTT-form
// residues mod the catalog primes — directly what prove_addition /
// prove_multiplication read.

func bytesPerPoly(N, modCount int) int { return N * modCount * 8 }

// dumpCT writes one ciphertext's polynomials at byteOff in [poly][limb][coeff] order.
func (vm *VM) dumpCT(byteOff, modCount int, ct *rlwe.Ciphertext) {
	N := 1 << vm.logN
	bpp := bytesPerPoly(N, modCount)
	for p := 0; p < len(ct.Value); p++ {
		coeffs := ct.Value[p].Coeffs // [limb][coeff]
		for l := 0; l < modCount; l++ {
			base := byteOff + p*bpp + l*N*8
			row := coeffs[l]
			for k := 0; k < N; k++ {
				binary.LittleEndian.PutUint64(vm.traceBuf[base+k*8:], row[k])
			}
		}
	}
}

func (vm *VM) ensureBuf(n int) {
	if len(vm.traceBuf) < n {
		vm.traceBuf = make([]byte, n)
	}
}

func (vm *VM) traceAdd(a, b, c *rlwe.Ciphertext, entries []traceEntry) {
	N := 1 << vm.logN
	modCount := a.Level() + 1
	ctSize := len(a.Value) // typically 2
	perOperand := ctSize * bytesPerPoly(N, modCount)
	total := 3 * perOperand
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, a)
	vm.dumpCT(perOperand, modCount, b)
	vm.dumpCT(2*perOperand, modCount, c)
	vm.fireSink(entries, modCount, total, "add")
}

func (vm *VM) traceMul(a, b, c *rlwe.Ciphertext, entries []traceEntry) {
	N := 1 << vm.logN
	// LIMB COUNT COMES FROM THE RESULT, not from operand `a`.
	//
	// It used to be a.Level()+1, which silently assumed both operands sit at the same
	// level. They do not have to: `t * a` where t is post-rescale and a is still at the
	// top of the chain is an ordinary CROSS-LEVEL multiply, and dumpCT then indexed
	// operand b past its last limb --
	//
	//   panic: runtime error: index out of range [3] with length 3   (vm.go dumpCT)
	//
	// which killed the ToyBoot bootstrap circuit at its second multiply, every run.
	//
	// c.Level() is the right authority: Lattigo's MulRelin drops the higher operand to
	// the lower level before multiplying, so the limbs the operation ACTUALLY used are
	// 0..min(a,b)-1, and the result carries exactly those. Dumping all three at that
	// count truncates the taller operand to the limbs that took part -- which is what
	// the mul board proves over, so the trace now describes the real operation rather
	// than a wider one that never happened.
	modCount := c.Level() + 1
	bpp := bytesPerPoly(N, modCount)
	op0Bytes := len(a.Value) * bpp // 2
	op1Bytes := len(b.Value) * bpp // 2
	resBytes := len(c.Value) * bpp // 3
	total := op0Bytes + op1Bytes + resBytes
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, a)
	vm.dumpCT(op0Bytes, modCount, b)
	vm.dumpCT(op0Bytes+op1Bytes, modCount, c)
	vm.fireSink(entries, modCount, total, "mul")
}

// dumpPolyCoeffs writes a single polynomial's limbs at byteOff in [limb][coeff]
// order (modCount limbs). Used for the plaintext region of mulcp/addcp.
func (vm *VM) dumpPolyCoeffs(byteOff, modCount int, coeffs [][]uint64) {
	N := 1 << vm.logN
	for l := 0; l < modCount; l++ {
		base := byteOff + l*N*8
		row := coeffs[l]
		for k := 0; k < N; k++ {
			binary.LittleEndian.PutUint64(vm.traceBuf[base+k*8:], row[k])
		}
	}
}

// tracePlainop captures a plaintext op (mulcp/addcp) per vfhe::layout_plainop:
// operand ct (ctSize polys), the plaintext (1 poly), result ct (ctSize polys).
// Values are Lattigo's NTT-form residues, exactly what prove_plainop reads.
func (vm *VM) tracePlainop(a *rlwe.Ciphertext, pt *rlwe.Plaintext,
	c *rlwe.Ciphertext, entries []traceEntry, isMul bool) {
	N := 1 << vm.logN
	// The op runs at the RESULT level: c = a (op) pt sits at min(a.Level, pt.Level),
	// and the plaintext may carry fewer RNS limbs than the ciphertext (it was
	// encoded at its own compile-time level). Size every region by the result's
	// limb count so neither the plaintext nor the (lower-level) result dump overruns.
	modCount := c.Level() + 1
	ctSize := len(a.Value) // 2
	bpp := bytesPerPoly(N, modCount)
	operandBytes := ctSize * bpp
	total := (2*ctSize + 1) * bpp
	vm.ensureBuf(total)
	vm.dumpCT(0, modCount, a)
	vm.dumpPolyCoeffs(operandBytes, modCount, pt.Value.Coeffs)
	vm.dumpCT(operandBytes+bpp, modCount, c)
	kind := "padd"
	if isMul {
		kind = "pmul"
	}
	if vm.debug {
		for _, e := range entries {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] trace %s op=%d limb=%d key=%s bytes=%d (have %d)\n",
				e.OpKind, e.OpIndex, e.LimbIndex, e.TopologyKey, e.TraceBufferBytes, total)
		}
	}
	vm.proveLattigo(entries, modCount, total, kind)
}

// fireSink is where the prover binding hands the buffer off. The default is a
// no-op (NullSink). HECATE_VFHE_SINK=selfcheck recomputes the op from the buffer
// modulo each limb's catalog prime to validate extraction — our stand-in for
// SEAL's "byte-identical region" tests, runnable without the C++ prover.
func (vm *VM) fireSink(entries []traceEntry, modCount, total int, kind string) {
	if os.Getenv("HECATE_VFHE_SINK") == "selfcheck" {
		vm.selfCheck(modCount, kind)
	}
	if vm.debug {
		for _, e := range entries {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] trace %s op=%d limb=%d key=%s bytes=%d (have %d)\n",
				e.OpKind, e.OpIndex, e.LimbIndex, e.TopologyKey, e.TraceBufferBytes, total)
		}
	}
	// Lattigo prover seam — the backend-specific proof path for Lattigo traces.
	// Counterpart of the C++ LatticeZKSink Lattigo branch (BackendKind::Lattigo).
	vm.proveLattigo(entries, modCount, total, kind)
}

// proveLattigo is the seam to the ONE shared prover. The design (see
// LatticeZKSink::on_trace_complete) is a single lattice-zksnark prover used by
// every backend: this should hand the trace buffer + topology_key + limb to the
// C++ LatticeZKSink via cgo with BackendKind::Lattigo, NOT reimplement proving in
// Go. There, add/mul prove via the shared (backend-invariant) gadgets; Lattigo's
// rescale/relin/rotate are skipped until their trace-layout branch is written.
// EMPTY until the cgo bridge (link lattice-zksnark into this c-shared lib) lands.
// ensurePrimeToSlot lazily builds the catalog prime-value -> slot-id map used to
// rebind proofs to the actual runtime chain. The catalog is the SAME contract the
// compiler and prover share (include/vfhe/prime_catalog.json); first id wins on
// the (not expected) chance two slots share a value.
func (vm *VM) ensurePrimeToSlot() {
	if vm.primeToSlot != nil {
		return
	}
	vm.primeToSlot = map[uint64]string{}
	cat, err := loadCatalog()
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] prime->slot map:", err)
		return
	}
	for _, s := range cat.Slots {
		v, e := strconv.ParseUint(s.Value, 10, 64)
		if e != nil {
			continue
		}
		if _, ok := vm.primeToSlot[v]; !ok {
			vm.primeToSlot[v] = s.ID
		}
	}
	// RING DEGREE vs the COMPILED PROVER.
	//
	// The circuit families (add/mul/rescale/relin/rotate) size their board, their
	// trace layout and their CRS from the catalog's ActiveConfig.kPolyDegree -- a
	// COMPILE-TIME constant on the prover side, because a different ring degree is a
	// different circuit and therefore a different key. Only the bootstrap families
	// read N from the trace header.
	//
	// So a context at some other degree dispatches buffers the prover reads at the
	// wrong offsets. What that looked like was a psi mismatch ("convention error")
	// followed by an unsatisfied R1CS -- psi is the 2N-th root, so the wrong N is the
	// first thing to disagree, and it points at the NTT convention rather than at the
	// degree. Said plainly here, once, where the two numbers are both in hand.
	if cat.Active.NLog2 != 0 && vm.logN != cat.Active.NLog2 {
		fmt.Fprintf(os.Stderr,
			"[LATTIGO_HEVM] NOTE ring degree 2^%d != the prime catalog's active 2^%d. "+
				"The BOOTSTRAP families are fine -- they size every board from the "+
				"trace header -- but the CIRCUIT families (add/mul/rescale/relin/"+
				"rotate) are compiled for 2^%d, so if this context dispatches one its "+
				"trace is read at the wrong offsets: a psi \"convention error\" and "+
				"then an unsatisfied R1CS. Rebuild the catalog for this degree, or run "+
				"circuit proofs at 2^%d.\n",
			vm.logN, cat.Active.NLog2, cat.Active.NLog2, cat.Active.NLog2)
	}
}

// remapTopologyKey swaps the slot-id suffix of a topology key for newSlot,
// preserving the "<PREFIX>_LIMB_<n>_" prefix the C++ sink parses. Anchors on
// "_LIMB_" (like slot_id_from_topology_key in the C++ sink), NOT a fixed '_'
// count, so extra prefix segments — e.g. ROTATE's OFF<k> or LINTRANS's STEP/N —
// don't shift the parse.
func remapTopologyKey(orig, newSlot string) string {
	idx := strings.Index(orig, "_LIMB_")
	if idx < 0 {
		return orig
	}
	i := idx + len("_LIMB_")
	for i < len(orig) && orig[i] != '_' { // skip the limb number
		i++
	}
	if i >= len(orig) {
		return orig
	}
	return orig[:i+1] + newSlot
}

// ensureOpPool lazily starts the round-robin per-GPU pool that runs the per-op
// proofs concurrently across all GPUs (see op_prove_pool.go).
func (vm *VM) ensureOpPool() *opProverPool {
	if vm.opPool == nil {
		tool := filepath.Join(os.Getenv("HECATE"), "build", "bin", "vfhe_prove_tool")
		vm.opPool = newOpProverPool(tool)
	}
	return vm.opPool
}

// Per-op proofs go through the resident-key scheduler (sched_pool.go) by DEFAULT;
// HECATE_SCHED=0 selects the older spawn-per-trace pool instead.
//
// The scheduler keeps N persistent prover servers alive, so a CRS touched once
// stays resident and later proofs sharing that key skip the disk load entirely --
// crs_load measured ~30% of a prover process's wall clock on the pool path, and
// that is what this removes. dispatchProof falls back to the pool automatically
// if the servers cannot start (newSchedPool returns nil), so on-by-default cannot
// wedge a run that would otherwise have worked.
//
// NOTE for benchmarking: every measurement taken before this default flipped used
// the pool. Set HECATE_SCHED=0 to reproduce those numbers.
func useScheduler() bool { return envOn("HECATE_SCHED", true) }

// ensureSched lazily starts the resident-key scheduler: N persistent prover servers
// + the sidecar-driven CrsKeySlot map. Falls back to the pool if it can't start.
func (vm *VM) ensureSched() *schedPool {
	if vm.sched == nil {
		tool := filepath.Join(os.Getenv("HECATE"), "build", "bin", "vfhe_prove_tool")
		n := envInt("HECATE_PROVE_GPUS", 0)
		if n <= 0 {
			n = countGPUs()
		}
		if n <= 0 {
			n = 1
		}
		// HECATE_SCHED_INHERIT_LOGS=1 -> servers inherit our stdout/stderr (all logs,
		// incl. per-proof [proof-timing], stream to one place) instead of per-server files.
		logDir := ""
		if os.Getenv("HECATE_SCHED_INHERIT_LOGS") != "1" {
			if d := os.Getenv("HECATE_CTOS_DUMP"); d != "" {
				logDir = filepath.Join(d, "sched_logs")
			}
		}
		vm.sched = newSchedPool(tool, "lattigo", logDir, vm.sidecarPath, n,
			envInt("HECATE_SCHED_KEYS", 0), envInt("HECATE_SCHED_EVICT_OPS", 0))
	}
	return vm.sched
}

// dispatchProof routes one proof to the scheduler or the pool.
//
// ONLY per-op jobs may go to the scheduler. schedPool.submit parses the per-op argv
// layout ["lattigo", file, bytes, mod_count, aux, (limb, topo)...] positionally, but
// region/universal jobs use a different one:
//
//	["lattigo", "--prove-region", mod_count, limb, topo, nmembers, file, bytes, ...]
//
// Feeding a region job to that parser reads mod_count as `bytes`, the topology string
// as `aux` (ParseUint -> 0) and a FILE PATH as the topology, with job.file empty --
// silently proving the wrong thing rather than failing. Region jobs also carry N member
// files, which the on_trace API (one file per call) cannot express at all. So they stay
// on the pool until the scheduler learns the region protocol.
//
// This mattered once HECATE_SCHED began defaulting ON: previously a region job could
// only reach schedPool.submit if someone had explicitly opted in.
func (vm *VM) dispatchProof(job opJob) {
	// PROBE: the client-side setup walks the program to learn which boards it reaches
	// and which key slices they read, and produces no proof. Suppressing here rather
	// than earlier is deliberate -- everything upstream (trace capture, topology-key
	// rebinding, expectKeySwitchEvk) must run, because those are exactly the steps
	// that decide which nets the real run will present.
	if vm.probe {
		os.Remove(job.file)
		return
	}
	if useScheduler() {
		if sp := vm.ensureSched(); sp != nil {
			// Region/universal jobs use a DIFFERENT argv layout and must not go
			// through submit(), which parses the per-op layout positionally (it
			// would read a file path as the topology). They now have their own
			// entry point rather than being excluded from the scheduler: routing
			// them to the spawn-per-proof pool meant re-loading the CRS in a fresh
			// process for EVERY proof, which penalised shared-key plans worst --
			// alpha=0.5 amortised 1.97 proofs per CRS load against alpha=2.0's 4.05,
			// i.e. the plan whose whole premise is one key serving many ops got the
			// worst reuse. submitRegion returns false if the argv is not the region
			// layout, in which case we fall through to the per-op path.
			if isRegionJob(job) {
				if sp.submitRegion(job) {
					return
				}
			} else {
				sp.submit(job)
				return
			}
		}
	}
	// THE OP INDEX TRAVELS WITH THE JOB. The scheduler hands job.op to the server
	// per trace, but the spawn-per-proof pool only forwards argv -- and argv never
	// carried it, so every artifact from that path was written with op UINT32_MAX:
	// a per-op proof unattributable (UNDECLARED at verify, its ports on no net), a
	// region board filed under region UINT32_MAX (the prover takes the region id
	// from the same index). vfhe_prove_tool strips `--op <n>` wherever it appears,
	// so it rides at the end of either argv layout.
	has := false
	for _, a := range job.args {
		if a == "--op" {
			has = true
			break
		}
	}
	if !has {
		job.args = append(job.args, "--op", strconv.Itoa(job.op))
	}
	vm.ensureOpPool().submit(job)
}

// isRegionJob reports whether job uses the --prove-region argv layout (many member
// files, one bundled key) rather than the per-op one. Checked by kind AND by argv so a
// new call site cannot silently acquire the wrong route by forgetting the kind tag.
func isRegionJob(job opJob) bool {
	if job.kind == "region" || job.kind == "universal" {
		return true
	}
	for _, a := range job.args {
		if a == "--prove-region" {
			return true
		}
	}
	return false
}

// waitProofs blocks until every dispatched per-op proof has finished, on whichever
// backend was used.
func (vm *VM) waitProofs() {
	if vm.sched != nil {
		vm.sched.wait()
	} else if vm.opPool != nil {
		vm.opPool.wait()
	}
	// All region proofs have now finished; drop the shared member trace files.
	for _, f := range vm.regionFiles {
		os.Remove(f)
	}
	vm.regionFiles = nil
}

// One accumulated region member: its per-op trace file + board position.
type regionMemberTrace struct {
	idx   int
	kind  string
	src   string // ct-operand source map; "" = every operand enters from outside
	file  string
	bytes int
}

// In-flight accumulation for one region instance, keyed by region_id.
type regionAccum struct {
	crsID    string
	count    int // REAL members of this instance -- what we wait for
	modCount int
	// The concatenated board this instance sits on, its length, and where this
	// instance's segment starts. board == "" means ungrouped, in which case the
	// board is just this region and the _K_ token is rebuilt from the members.
	board     string
	boardLen  int
	segOffset int
	// Keyed by position WITHIN the segment (0..count), not by absolute board
	// position: the absolute index is segOffset + this.
	got map[int]regionMemberTrace
}

// accumulateRegion buffers one region member's trace; when the last member of the
// instance arrives it fires ONE region proof (per limb) instead of per-op proofs.
func (vm *VM) accumulateRegion(e traceEntry, file string, bytes, modCount int) {
	if vm.regionAccums == nil {
		vm.regionAccums = map[int64]*regionAccum{}
	}
	acc := vm.regionAccums[e.RegionID]
	if acc == nil {
		acc = &regionAccum{crsID: e.RegionCrsID, count: int(e.RegionMemberCnt),
			modCount: modCount, board: e.RegionGroupSpec,
			boardLen: int(e.RegionBoardMembers), segOffset: int(e.RegionSegOffset),
			got: map[int]regionMemberTrace{}}
		if acc.boardLen < acc.count {
			acc.boardLen = acc.count // pre-grouping sidecar: the board IS the region
		}
		vm.regionAccums[e.RegionID] = acc
	}
	// RegionMemberIdx is the ABSOLUTE board position, so a grouped instance at
	// segment offset 2 reports 2 and 3 for its two members. Store by position
	// WITHIN the segment; indexing by the absolute value would leave got[0..count)
	// empty and the completeness test below would never fire, silently dropping
	// every proof of that region.
	local := int(e.RegionMemberIdx) - acc.segOffset
	if local < 0 || local >= acc.count {
		fmt.Fprintf(os.Stderr,
			"[LATTIGO_HEVM] region %d: member index %d outside segment [%d,%d); skipped\n",
			e.RegionID, e.RegionMemberIdx, acc.segOffset, acc.segOffset+acc.count)
		return
	}
	acc.got[local] = regionMemberTrace{
		idx: local, kind: e.OpKind, src: e.RegionMemberSrc,
		file: file, bytes: bytes}
	vm.regionFiles = append(vm.regionFiles, file)
	if len(acc.got) == acc.count {
		vm.dispatchRegionProof(e.RegionID, acc)
		delete(vm.regionAccums, e.RegionID)
	}
}

// dispatchRegionProof builds the REGION topology from the accumulated members (in
// board order) and dispatches one --prove-region job per limb. Member trace files
// are shared across the per-limb jobs and cleaned up in waitProofs.
func (vm *VM) dispatchRegionProof(regionID int64, acc *regionAccum) {
	ordered := make([]regionMemberTrace, acc.count)
	kinds := make([]string, acc.count)
	for i := 0; i < acc.count; i++ {
		m, ok := acc.got[i]
		if !ok {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] region %d missing member %d (of %d); skipped\n",
				regionID, i, acc.count)
			return
		}
		ordered[i] = m
		// "<kind>[:<src>]" -- the member token pbgen::parse_region_spec reads. A
		// member with no internal operand stays a bare kind, so an edge-free region
		// produces the historical key (and reuses its already-baked CRS).
		kinds[i] = m.kind
		if m.src != "" {
			kinds[i] += ":" + m.src
		}
	}
	// The _K_ token must name the WHOLE board, not this instance's segment: the
	// crs_id hashes the board, and the prover rebuilds the R1CS by parsing this
	// token. When shapes are grouped the compiler ships the board string with every
	// member (acc.board), because the traces gathered here only ever cover one
	// segment. Ungrouped -- and any pre-grouping sidecar -- has no board string, and
	// there the members ARE the board, so join them exactly as before.
	kindStr := acc.board
	if kindStr == "" {
		kindStr = strings.Join(kinds, "-")
	}
	hash := strings.TrimPrefix(acc.crsID, "region_")
	vm.ensurePrimeToSlot()
	Q := vm.params.Q()
	for li := 0; li < acc.modCount && li < len(Q); li++ {
		slot, ok := vm.primeToSlot[Q[li]]
		if !ok {
			continue // non-prover-bound prime (e.g. the 60-bit q0's own slot maps, others skip)
		}
		topo := fmt.Sprintf("REGION_%s_K_%s_LIMB_%d_%s", hash, kindStr, li, slot)
		args := []string{"lattigo", "--prove-region", strconv.Itoa(acc.modCount),
			strconv.Itoa(li), topo, strconv.Itoa(acc.count)}
		for _, m := range ordered {
			args = append(args, m.file, strconv.Itoa(m.bytes))
		}
		// Where these buffers sit on the board. Appended as a NAMED trailing token
		// rather than a positional field so the pairs above keep their layout: the
		// scheduler forwards args[2:] verbatim (sched_pool.submitRegion) and an older
		// prove tool simply ignores the tail. That is safe to be silent about because
		// the real mismatch is caught anyway -- a grouped key names more members than
		// the buffers sent, and prove_region rejects that count mismatch outright.
		if acc.segOffset != 0 {
			args = append(args, "--seg", strconv.Itoa(acc.segOffset))
		}
		vm.dispatchProof(opJob{file: "", args: args, kind: "region", op: int(regionID)})
	}
}

func (vm *VM) proveLattigo(entries []traceEntry, modCount, total int, kind string) {
	if os.Getenv("HECATE_VFHE_SINK") != "lattice" || len(entries) == 0 ||
		os.Getenv("HECATE_VFHE_BOOTSTRAP_ONLY") == "1" {
		return
	}
	// Bind each proof to the ACTUAL runtime prime at its limb, not the compiler's
	// assumed pure-28-bit prover chain. A bootstrap chain prepends a 60-bit q0 at
	// level 0, which BOTH shifts the limb->prime mapping AND is itself unprovable;
	// the sidecar (emitted for the 28-bit chain) would then mislabel limb 0 as a
	// 28-bit slot and the proof would falsely FAIL on the prime mismatch. Looking
	// up vm.params.Q()[limb] in the catalog makes the binding chain-agnostic: the
	// 60-bit q0 resolves to its (non-prover-bound) catalog slot and is skipped,
	// while the 28-bit levels map to their real slots and prove.
	vm.ensurePrimeToSlot()
	Q := vm.params.Q()
	tf, err := os.CreateTemp("", "vfhe_trace_*.bin")
	if err != nil {
		chk(err, "prove: temp file")
		return
	}
	if _, err := tf.Write(vm.traceBuf[:total]); err != nil {
		chk(err, "prove: write trace")
		tf.Close()
		os.Remove(tf.Name())
		return
	}
	tf.Close()

	// Region members are NOT proved per-op: buffer this member's trace and let the
	// region proof fire once the instance is complete. (region_crs_id set by the
	// region-builder.)
	if e0 := entries[0]; strings.HasPrefix(e0.RegionCrsID, "region_") {
		vm.accumulateRegion(e0, tf.Name(), total, modCount)
		return
	}

	// UNIVERSAL fallback: the region-builder could not admit a dedicated region key
	// for these ops (e.g. VRAM budget too small), so prove each op with the SHARED
	// universal superset key {add,mul,mulcp,addcp} instead of a per-op key. The
	// prover zero-fills the sub-boards this op does not use. One --prove-region job
	// per prover-bound limb; the op's trace file is shared and cleaned in waitProofs.
	if e0 := entries[0]; e0.RegionCrsID == "universal" {
		vm.regionFiles = append(vm.regionFiles, tf.Name())
		for _, e := range entries {
			li := int(e.LimbIndex)
			if li >= modCount || li >= len(Q) {
				continue
			}
			slot, ok := vm.primeToSlot[Q[li]]
			if !ok {
				continue
			}
			topo := fmt.Sprintf("UNIVERSAL_%s_LIMB_%d_%s", e0.OpKind, li, slot)
			args := []string{"lattigo", "--prove-region", strconv.Itoa(modCount),
				strconv.Itoa(li), topo, "1", tf.Name(), strconv.Itoa(total)}
			vm.dispatchProof(opJob{file: "", args: args, kind: "universal",
				op: int(e.OpIndex)})
		}
		return
	}

	// vfhe_prove_tool lattigo <trace> <bytes> <mod_count> <aux_prime> <limb> <topo> ...
	// add/mul gadgets are backend-invariant, so the shared prover proves the
	// Lattigo trace; aux_prime is 0 (only rescale/key-switch use it).
	args := []string{"lattigo", tf.Name(), strconv.Itoa(total), strconv.Itoa(modCount), "0"}
	for _, e := range entries {
		li := int(e.LimbIndex)
		key := e.TopologyKey
		// Only the present limbs (li < modCount) are proved; rebind those to the
		// real runtime prime. Over-emitted entries (li >= modCount) keep their key
		// and are skipped by the prover's limb_index >= mod_count guard.
		if li < modCount && li < len(Q) {
			slot, ok := vm.primeToSlot[Q[li]]
			if !ok {
				// Prime absent from the catalog: cannot bind a slot id, so the
				// prover couldn't resolve a field for it -- drop this limb.
				continue
			}
			key = remapTopologyKey(key, slot)
		}
		args = append(args, strconv.Itoa(li), key)
	}
	// Dispatch to the round-robin per-GPU pool; the worker removes tf after.
	vm.dispatchProof(opJob{
		file: tf.Name(), args: args, kind: kind, op: int(entries[0].OpIndex)})
}

// proveLattigoRescale hands a captured rescale trace to the out-of-process
// prover. Same prime-rebinding as proveLattigo, but the trace lives in `buf`
// (not vm.traceBuf) and the dropped prime q_last is passed as aux_prime — the
// C++ dispatch switches on it for the producing-side binding. CLI:
//
//	vfhe_prove_tool lattigo <trace> <bytes> <mod_count> <aux_prime> <limb> <topo> ...
func (vm *VM) proveLattigoRescale(entries []traceEntry, buf []byte, modCount int, qLast uint64) {
	if os.Getenv("HECATE_VFHE_SINK") != "lattice" || len(entries) == 0 ||
		os.Getenv("HECATE_VFHE_BOOTSTRAP_ONLY") == "1" {
		return
	}
	vm.ensurePrimeToSlot()
	Q := vm.params.Q()
	tf, err := os.CreateTemp("", "vfhe_rescale_*.bin")
	if err != nil {
		chk(err, "prove rescale: temp file")
		return
	}
	if _, err := tf.Write(buf); err != nil {
		chk(err, "prove rescale: write trace")
		tf.Close()
		os.Remove(tf.Name())
		return
	}
	tf.Close()

	args := []string{"lattigo", tf.Name(), strconv.Itoa(len(buf)),
		strconv.Itoa(modCount), strconv.FormatUint(qLast, 10)}
	for _, e := range entries {
		li := int(e.LimbIndex)
		key := e.TopologyKey
		if li < modCount && li < len(Q) {
			slot, ok := vm.primeToSlot[Q[li]]
			if !ok {
				continue
			}
			key = remapTopologyKey(key, slot)
		}
		args = append(args, strconv.Itoa(li), key)
	}
	vm.dispatchProof(opJob{
		file: tf.Name(), args: args, kind: "rescale", op: int(entries[0].OpIndex)})
}

// slotIdOf returns the slot-id suffix of a topology key, mirroring the C++ sink's
// slot_id_from_topology_key: anchor on "_LIMB_", skip the limb number, and take
// what follows. Robust to extra prefix segments (ROTATE's OFF<k>, LINTRANS's
// STEP/N) that a fixed '_' count would miscount. Empty if not parseable.
func slotIdOf(key string) string {
	idx := strings.Index(key, "_LIMB_")
	if idx < 0 {
		return ""
	}
	i := idx + len("_LIMB_")
	for i < len(key) && key[i] != '_' { // skip the limb number
		i++
	}
	if i >= len(key) {
		return ""
	}
	return key[i+1:]
}

// proveLattigoRelin hands a captured relin (key-switch) trace to the prover. Like
// proveLattigoRescale but the special prime P is the aux_prime, and the entry set
// includes the P-factor mark (slot id "P..."): base-limb marks rebind to the
// runtime Q prime at their limb, the P mark rebinds to the runtime P prime.
func (vm *VM) proveLattigoRelin(entries []traceEntry, buf []byte, modCount int, pPrime uint64) {
	if os.Getenv("HECATE_VFHE_SINK") != "lattice" || len(entries) == 0 ||
		os.Getenv("HECATE_VFHE_BOOTSTRAP_ONLY") == "1" {
		return
	}
	vm.ensurePrimeToSlot()
	Q := vm.params.Q()
	tf, err := os.CreateTemp("", "vfhe_relin_*.bin")
	if err != nil {
		chk(err, "prove relin: temp file")
		return
	}
	if _, err := tf.Write(buf); err != nil {
		chk(err, "prove relin: write trace")
		tf.Close()
		os.Remove(tf.Name())
		return
	}
	tf.Close()

	args := []string{"lattigo", tf.Name(), strconv.Itoa(len(buf)),
		strconv.Itoa(modCount), strconv.FormatUint(pPrime, 10)}
	for _, e := range entries {
		li := int(e.LimbIndex)
		key := e.TopologyKey
		sid := slotIdOf(key)
		isP := len(sid) > 0 && sid[0] == 'P'
		if isP {
			// Special-prime factor: rebind to the runtime P prime's slot.
			if slot, ok := vm.primeToSlot[pPrime]; ok {
				key = remapTopologyKey(key, slot)
			}
		} else if li < modCount && li < len(Q) {
			slot, ok := vm.primeToSlot[Q[li]]
			if !ok {
				continue
			}
			key = remapTopologyKey(key, slot)
		}
		// Pin this factor's evaluation-key slices against the client's own key,
		// from the REBOUND key -- the crs_id the board embeds in its evk port name
		// is derived from exactly this string (LatticeZKSink sets g_current_crs_id
		// from the topology key it is handed).
		vm.expectKeySwitchEvk(e, key, li, modCount, isP)
		args = append(args, strconv.Itoa(li), key)
	}
	vm.dispatchProof(opJob{
		file: tf.Name(), args: args, kind: "relin", op: int(entries[0].OpIndex)})
}

// selfCheck reconstructs the op from the just-dumped buffer and checks it holds
// modulo each limb's prime, proving the extraction layout is correct.
func (vm *VM) selfCheck(modCount int, kind string) {
	N := 1 << vm.logN
	Q := vm.params.Q() // ordered moduli, index = limb
	get := func(byteOff, poly, limb, k int) uint64 {
		bpp := bytesPerPoly(N, modCount)
		return binary.LittleEndian.Uint64(vm.traceBuf[byteOff+poly*bpp+limb*N*8+k*8:])
	}
	bad := 0
	switch kind {
	case "add":
		per := 2 * bytesPerPoly(N, modCount)
		for l := 0; l < modCount; l++ {
			q := Q[l]
			for p := 0; p < 2; p++ {
				for k := 0; k < N; k++ {
					a := get(0, p, l, k)
					b := get(per, p, l, k)
					c := get(2*per, p, l, k)
					if (a+b)%q != c%q {
						bad++
					}
				}
			}
		}
	case "mul":
		bpp := bytesPerPoly(N, modCount)
		o0, o1, rOff := 0, 2*bpp, 4*bpp
		for l := 0; l < modCount; l++ {
			q := Q[l]
			for k := 0; k < N; k++ {
				a0 := get(o0, 0, l, k)
				a1 := get(o0, 1, l, k)
				b0 := get(o1, 0, l, k)
				b1 := get(o1, 1, l, k)
				c0 := get(rOff, 0, l, k)
				c1 := get(rOff, 1, l, k)
				c2 := get(rOff, 2, l, k)
				if mulmod(a0, b0, q) != c0%q {
					bad++
				}
				if mulmod(a1, b1, q) != c2%q {
					bad++
				}
				if addmod(mulmod(a0, b1, q), mulmod(a1, b0, q), q) != c1%q {
					bad++
				}
			}
		}
	}
	vm.lastSelfCheckOK = bad == 0
	if bad == 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck %s: PASS (%d limbs)\n", kind, modCount)
	} else {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] selfcheck %s: FAIL (%d mismatches)\n", kind, bad)
	}
}

func (vm *VM) ciphersDummy() []int { return nil }

func addmod(a, b, q uint64) uint64 { return (a%q + b%q) % q }

func mulmod(a, b, q uint64) uint64 {
	// Full 128-bit intermediate: the 60-bit q0 chain has primes up to ~2^60, so
	// the product overflows uint64. (mulModU in ntt_trace.go does the same.)
	return mulModU(a, b, q)
}

func writeMarshaled(path string, m interface{ MarshalBinary() ([]byte, error) }) error {
	b, err := m.MarshalBinary()
	if err != nil {
		return fmt.Errorf("marshal %s: %w", path, err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}
