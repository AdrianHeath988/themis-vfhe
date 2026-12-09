package main

// The property the client/server split exists for: a PROVING vm holds no secret key,
// derives no evaluation keys, and authors no expectations -- and still runs.
//
// Before the split, loadHEVM generated the program's Galois keys from vm.sk and the
// run wrote its own --expect file, so a proving process necessarily held the secret
// key and necessarily produced the records the verifier compared it against. These
// tests pin both halves of the fix: that a "server" VM can evaluate under PUBLISHED
// keys with no sk at all, and that it collects nothing to pin itself with.

import (
	"os"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// rotProgram is a one-rotation schedule: enough to need a Galois key, which is the
// key class that used to force the prover to hold sk.
func rotProgram(step int16) *bytecode {
	return &bytecode{
		argLen: 1, resLen: 1, numCtxtBuffer: 4, numPtxtBuffer: 1,
		argScale: []uint64{25}, argLevel: []uint64{1},
		resScale: []uint64{25}, resLevel: []uint64{1}, resDst: []uint64{1},
		ops: []hevmOp{{Opcode: 1, Dst: 1, Lhs: 0, Rhs: uint16(step)}},
	}
}

// setupCtx makes a context dir and publishes the evaluation keys a program needs,
// the way runClientSetup's steps 1-2 do. Returns the dir.
func setupCtx(t *testing.T, bc *bytecode) string {
	t.Helper()
	t.Setenv("HECATE", repoRoot())
	dir := t.TempDir()
	if err := createContext(dir); err != nil {
		t.Fatalf("createContext: %v", err)
	}
	client, err := newVM(dir, "client")
	if err != nil {
		t.Fatalf("client newVM: %v", err)
	}
	// "client" does not load relin.bin, but publishing needs the relinearization key.
	rb, err := os.ReadFile(filepath.Join(dir, fRelin))
	if err != nil {
		t.Fatalf("read relin: %v", err)
	}
	client.rlk = rlwe.NewRelinearizationKey(client.params)
	if err := client.rlk.UnmarshalBinary(rb); err != nil {
		t.Fatalf("unmarshal relin: %v", err)
	}
	gks := rlwe.NewKeyGenerator(client.params).
		GenGaloisKeysNew(galoisElementsFor(client.params, bc), client.sk)
	ks := rlwe.NewMemEvaluationKeySet(client.rlk, gks...)
	if err := writeMarshaled(filepath.Join(dir, fEvalKeys), ks); err != nil {
		t.Fatalf("publish %s: %v", fEvalKeys, err)
	}
	return dir
}

// A server VM must load the published keys, hold no secret key, and rotate under them.
func TestServerVMEvaluatesWithoutSecretKey(t *testing.T) {
	bc := rotProgram(1)
	dir := setupCtx(t, bc)

	// Remove the secret key outright: the server must not merely decline to read it,
	// it must not NEED it. If anything on this path still derives a key from sk, the
	// test cannot pass by accident.
	if err := os.Remove(filepath.Join(dir, fSec)); err != nil {
		t.Fatalf("remove %s: %v", fSec, err)
	}

	srv, err := newVM(dir, "server")
	if err != nil {
		t.Fatalf("server newVM: %v", err)
	}
	if srv.hasSecret || srv.sk != nil {
		t.Fatal("a server VM must hold no secret key")
	}
	if srv.pubEvkSet == nil {
		t.Fatalf("server did not load the published %s", fEvalKeys)
	}
	if srv.rlk == nil {
		t.Fatal("the published key set should have supplied the relinearization key")
	}

	// The load path that used to call GenGaloisKeysNew(vm.sk).
	srv.bc = bc
	srv.ciphers = make([]*rlwe.Ciphertext, bc.numCtxtBuffer)
	srv.plains = make([]*rlwe.Plaintext, bc.numPtxtBuffer)
	srv.evkSet = srv.pubEvkSet
	if missing := srv.missingGaloisSteps(bc); missing != nil {
		t.Fatalf("published set is missing Galois key(s) for %v", missing)
	}
	srv.eval = ckks.NewEvaluator(srv.params, srv.evkSet)

	// And it can actually rotate: a key set that loads but does not evaluate would
	// pass every structural check above and fail at the first real op. The plaintext
	// is encrypted under the PUBLIC key, which is all a server has.
	in := encParts(t, srv, []float64{1, 2, 3, 4}, 1, 25)
	if _, err := srv.eval.RotateNew(in, 1); err != nil {
		t.Fatalf("rotate under published keys: %v", err)
	}
}

// A proving VM must not collect expectations: the file that judges the prover cannot
// be one the prover wrote.
func TestProvingVMCollectsNoExpectations(t *testing.T) {
	bc := rotProgram(1)
	dir := setupCtx(t, bc)
	// Set the variable the old code read unconditionally. It must now have no effect.
	t.Setenv("HECATE_EXPECT_OUT", filepath.Join(t.TempDir(), "should-not-appear.bin"))

	srv, err := newVM(dir, "server")
	if err != nil {
		t.Fatalf("server newVM: %v", err)
	}
	if srv.exp.want() {
		t.Fatal("a proving VM must collect no expectations (HECATE_EXPECT_OUT leaked in)")
	}
	if srv.probe {
		t.Fatal("a proving VM must not be in probe mode")
	}
}

// Running a program the published keys were not generated for must fail at LOAD, with
// a reason -- not silently, and not later as an evaluator error.
func TestUnpublishedRotationIsRejected(t *testing.T) {
	dir := setupCtx(t, rotProgram(1))
	srv, err := newVM(dir, "server")
	if err != nil {
		t.Fatalf("server newVM: %v", err)
	}
	srv.evkSet = srv.pubEvkSet
	if missing := srv.missingGaloisSteps(rotProgram(5)); len(missing) != 1 ||
		missing[0] != 5 {
		t.Fatalf("expected step 5 to be reported missing, got %v", missing)
	}
}

// The boundary shape sidecar has to survive the round trip the two client passes make
// through it: the probe writes it, clientPinIO reads it back.
func TestBoundaryShapeRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "e.bin.boundary")
	// A scale that is NOT a clean power of two, because that is the honest case: a
	// rescale divides by the actual prime, so a computed result carries something like
	// 2^29.0227 where the program nominally declares 2^30. The file has to carry it
	// exactly or the client's comparison rejects every honest run.
	want := []boundaryNet{
		{stem: "x0:0", kind: 'i', idx: 0, limbs: []int{0, 1}, scaleLog2: 30, level: 2},
		{stem: "v7", kind: 'o', idx: 1, limbs: []int{0}, scaleLog2: 29.022673974267581, level: 0},
	}
	if err := writeBoundaryShape(path, want); err != nil {
		t.Fatalf("write: %v", err)
	}
	got, err := readBoundaryShape(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d nets, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].stem != want[i].stem || got[i].kind != want[i].kind || got[i].idx != want[i].idx ||
			len(got[i].limbs) != len(want[i].limbs) || got[i].level != want[i].level {
			t.Fatalf("net %d: got %+v, want %+v", i, got[i], want[i])
		}
		// EXACT, not approximate: %.17g round-trips a float64 without loss, and the
		// client compares at 1e-9, so a lossy round trip would be a false reject.
		if got[i].scaleLog2 != want[i].scaleLog2 {
			t.Fatalf("net %d scale: got %.17g, want %.17g (must round-trip exactly)",
				i, got[i].scaleLog2, want[i].scaleLog2)
		}
		for j := range want[i].limbs {
			if got[i].limbs[j] != want[i].limbs[j] {
				t.Fatalf("net %d limb %d: got %d, want %d", i, j,
					got[i].limbs[j], want[i].limbs[j])
			}
		}
	}
}

// THE SCALE SUBSTITUTION. The proofs are about RNS residues; decoding divides by the
// scale, which is metadata no board reads. A server returning honest residues with a
// tampered scale steers every decoded value by that factor, and the client's own `v`
// expectation -- built from the ciphertext it was handed -- agrees with itself.
//
// End to end: run the program honestly, pin the boundary (must succeed), then tamper
// ONLY the scale and pin again (must be refused).
func TestClientPinIORejectsSubstitutedScale(t *testing.T) {
	root := repoRoot()
	hevm := filepath.Join(root,
		"examples/optimized/dacapo/ToyMulcp.30._hecate_ToyMulcp.hevm")
	cst := filepath.Join(root, "examples/traced/_hecate_ToyMulcp.cst")
	for _, p := range []string{hevm, cst} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("fixture missing: %v", err)
		}
	}
	t.Setenv("HECATE", root)
	dir := t.TempDir()
	if err := createContext(dir); err != nil {
		t.Fatalf("createContext: %v", err)
	}
	exp := filepath.Join(t.TempDir(), "expect.bin")
	if err := runClientSetup(dir, cst, hevm, exp); err != nil {
		t.Fatalf("runClientSetup: %v", err)
	}

	// An honest run, on a VM holding the client's own ciphertexts.
	vm, err := newVM(dir, "full")
	if err != nil {
		t.Fatalf("newVM: %v", err)
	}
	if err := vm.loadHEVM(cst, hevm); err != nil {
		t.Fatalf("loadHEVM: %v", err)
	}
	if err := vm.preprocess(); err != nil {
		t.Fatalf("preprocess: %v", err)
	}
	for i := uint64(0); i < vm.bc.argLen; i++ {
		vals := make([]float64, vm.slots)
		for j := range vals {
			vals[j] = 0.5
		}
		if err := vm.encryptInput(int(i), vals); err != nil {
			t.Fatalf("encrypt %d: %v", i, err)
		}
	}
	vm.run()

	// Honest metadata must PASS. If this fails the check is a false-reject, which is
	// worse than not having it.
	if err := vm.clientPinIO(exp); err != nil {
		t.Fatalf("honest run must pin cleanly, got: %v", err)
	}

	// Now the attack: the residues are untouched and still verify; only the declared
	// scale moves.
	shape, err := readBoundaryShape(boundaryPath(exp))
	if err != nil {
		t.Fatalf("read shape: %v", err)
	}
	var tampered bool
	for _, n := range shape {
		if !strings.HasPrefix(n.stem, "v") {
			continue
		}
		ct := vm.clientCiphertext(n)
		if ct == nil {
			continue
		}
		ct.Scale = rlwe.NewScale(math.Exp2(n.scaleLog2 + 1)) // one bit: a 2x error
		tampered = true
		break
	}
	if !tampered {
		t.Skip("no output net to tamper")
	}
	err = vm.clientPinIO(exp)
	if err == nil {
		t.Fatal("a substituted scale must be REFUSED: the chain would verify and the " +
			"client would decode every value off by a factor of two")
	}
	if !strings.Contains(err.Error(), "scale") {
		t.Fatalf("refused, but not for the scale: %v", err)
	}
	t.Logf("correctly refused: %v", err)
}

// The expectation manifest reader must agree with the writer, since the second client
// pass starts from the first pass's records.
func TestExpectationsRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "e.bin")
	want := []expectRec{
		{net: "g:evk[k__g1].0.1@2", vals: []uint64{1, 2, 3, 4, 5, 6, 7, 8}},
		{net: "k3:pt@0", vals: []uint64{9, 10}},
		{net: "empty", vals: nil},
	}
	if err := writeExpectations(path, want); err != nil {
		t.Fatalf("write: %v", err)
	}
	got, err := readExpectations(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("got %d records, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].net != want[i].net {
			t.Fatalf("record %d: net %q, want %q", i, got[i].net, want[i].net)
		}
		if len(got[i].vals) != len(want[i].vals) {
			t.Fatalf("record %d (%s): %d vals, want %d", i, got[i].net,
				len(got[i].vals), len(want[i].vals))
		}
		for j := range want[i].vals {
			if got[i].vals[j] != want[i].vals[j] {
				t.Fatalf("record %d val %d: got %d, want %d", i, j,
					got[i].vals[j], want[i].vals[j])
			}
		}
	}
}

// END TO END, against a real compiled program: setup publishes the program's keys and
// pins the evaluation-key digests and plaintext constants, and the whole walk happens
// on a VM holding NO SECRET KEY (runClientSetup probes as "server").
//
// The evk records are the point. They are what stops a server key-switching under a
// key of its own choosing -- relin is what makes a multiply's result decryptable, so a
// substituted key steers the answer while every per-proof, composition and endpoint
// check still passes. Before this split they were derived from keys the proving
// process generated for itself.
func TestClientSetupPinsEvkAndConstants(t *testing.T) {
	root := repoRoot()
	hevm := filepath.Join(root,
		"examples/optimized/dacapo/ToyAllOps.30._hecate_ToyAllOps.hevm")
	cst := filepath.Join(root, "examples/traced/_hecate_ToyAllOps.cst")
	for _, p := range []string{hevm, cst} {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("fixture missing: %v", err)
		}
	}
	t.Setenv("HECATE", root)
	// The evk ports only exist on the lattice sink's boards; with any other sink the
	// walk reaches no key-switch proof and there is nothing to pin.
	t.Setenv("HECATE_VFHE_SINK", "lattice")

	dir := t.TempDir()
	if err := createContext(dir); err != nil {
		t.Fatalf("createContext: %v", err)
	}
	exp := filepath.Join(t.TempDir(), "expect.bin")
	if err := runClientSetup(dir, cst, hevm, exp); err != nil {
		t.Fatalf("runClientSetup: %v", err)
	}
	// The keys the server will switch under, published.
	if _, err := os.Stat(filepath.Join(dir, fEvalKeys)); err != nil {
		t.Fatalf("%s not published: %v", fEvalKeys, err)
	}
	recs, err := readExpectations(exp)
	if err != nil {
		t.Fatalf("read expectations: %v", err)
	}
	var evk, pad, consts int
	for _, r := range recs {
		switch {
		case strings.HasPrefix(r.net, "g:evk["):
			evk++
		case strings.HasPrefix(r.net, "g:evkpad["):
			pad++
		case strings.HasPrefix(r.net, "k"):
			consts++
		}
	}
	if evk == 0 {
		t.Fatalf("no evaluation-key digests pinned (of %d records) -- a server could "+
			"key-switch under a key of its own choosing", len(recs))
	}
	if pad == 0 {
		t.Error("no evkpad records: blueprint padding must be pinned to zero, not left out")
	}
	if consts == 0 {
		t.Error("no plaintext constants pinned")
	}
	// Digests, not values: an evk slice is N field elements per (digit, component,
	// factor), and a net only ever asks "same value?".
	for _, r := range recs {
		if strings.HasPrefix(r.net, "g:evk") && len(r.vals) != 4 {
			t.Fatalf("%s carries %d words, want a 4-word digest", r.net, len(r.vals))
		}
	}
	// And the boundary shapes the client pass fills in.
	shape, err := readBoundaryShape(boundaryPath(exp))
	if err != nil {
		t.Fatalf("read boundary shape: %v", err)
	}
	if len(shape) == 0 {
		t.Fatal("no boundary shapes recorded: the program's inputs and outputs would " +
			"verify as UNPINNED")
	}
	t.Logf("pinned %d evk + %d evkpad + %d constant record(s), %d boundary shape(s)",
		evk, pad, consts, len(shape))
}

// A truncated manifest must be an ERROR, not a short read: silently returning the
// records that happened to parse would drop pins and report them as UNPINNED.
func TestTruncatedExpectationsRejected(t *testing.T) {
	path := filepath.Join(t.TempDir(), "e.bin")
	if err := writeExpectations(path, []expectRec{
		{net: "a", vals: []uint64{1, 2}}}); err != nil {
		t.Fatalf("write: %v", err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b[:len(b)-4], 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readExpectations(path); err == nil {
		t.Fatal("a truncated manifest must be rejected")
	}
}
