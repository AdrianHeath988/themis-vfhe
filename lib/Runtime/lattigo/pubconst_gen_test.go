package main

// The public-constants manifest is written here (pubConstWrite) and read by
// vfhe::pubconst_read (include/vfhe/PublicConstants.h) — two independent
// implementations of one binary layout, in two languages, with no shared
// declaration. Nothing but a test keeps them in step, and a silent drift is
// unusually nasty here: a header the reader rejects degrades to "no manifest
// entry", which the crs_only path reports as a missing constant rather than as
// corruption, and the prove path treats as "no transition guard configured" —
// i.e. it fails open, back to trusting the trace.
//
// So this pins the bytes against the C++ struct, field by field:
//
//     struct PubConstHeader {            // #pragma pack(1)
//       std::uint32_t magic;             // 0x50554243 "PUBC"
//       std::uint32_t version;           // 1
//       std::uint32_t kind;              // PubConstKind
//       std::uint32_t count;             // K / G / 1
//       std::uint32_t N;                 // row length
//       std::uint32_t reserved;          // 0
//     };                                 // then count*N little-endian uint64

import (
	"fmt"
	"encoding/binary"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestPubConstWriteLayout(t *testing.T) {
	dir := t.TempDir()
	data := []uint64{1, 2, 3, 4, 5, 6}
	if err := pubConstWrite(dir, "unit__7__step3__n2", pcLinTransDiagonals, 2, 3, data); err != nil {
		t.Fatalf("pubConstWrite: %v", err)
	}

	path := filepath.Join(dir, pcBackend, "unit__7__step3__n2.pubconst")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read back: %v", err)
	}

	const hdrBytes = 24 // 6 packed uint32
	if want := hdrBytes + 8*len(data); len(raw) != want {
		t.Fatalf("file is %d bytes, want %d (%d header + %d payload)",
			len(raw), want, hdrBytes, 8*len(data))
	}
	for i, want := range []uint32{pcMagic, pcVersion, pcLinTransDiagonals, 2, 3, 0} {
		if got := binary.LittleEndian.Uint32(raw[i*4:]); got != want {
			t.Errorf("header word %d = %#x, want %#x", i, got, want)
		}
	}
	for i, want := range data {
		if got := binary.LittleEndian.Uint64(raw[hdrBytes+i*8:]); got != want {
			t.Errorf("payload[%d] = %d, want %d", i, got, want)
		}
	}
}

// A count/N that disagrees with the payload would produce a header the C++ side
// trusts and then over-read against, so it is rejected at the source.
func TestPubConstWriteRejectsShapeMismatch(t *testing.T) {
	if err := pubConstWrite(t.TempDir(), "unit__7__step0__n2", pcLinTransDiagonals,
		2, 3, []uint64{1, 2, 3}); err == nil {
		t.Fatal("accepted 3 values for a declared 2x3 payload")
	}
}

// The manifest key is the only thing tying an entry the generator writes to the
// entry the prover looks up; it is assembled independently on both sides
// (vfhe::pubconst_key). The field slot is the PRIME in decimal, which is what the
// prover gets from Params::p_int.
func TestPubConstKeyMatchesProverFormat(t *testing.T) {
	got := pubConstKey("lineartransform", 1107296257, 0x10203, 5)
	want := "lineartransform__1107296257__step66051__n5" // 0x10203 == 66051
	if got != want {
		t.Errorf("pubConstKey = %q, want %q", got, want)
	}
}

// The structural step keys are what make an entry addressable from the parameter
// side. They must be injective over the positions they encode — a collision would
// silently make two giant steps share one set of baked diagonals.
func TestStructuralStepKeysAreInjective(t *testing.T) {
	seen := map[uint32]string{}
	for _, pfx := range []string{"c2s", "s2c"} {
		for step := 0; step < 16; step++ {
			for gs := 0; gs < 64; gs++ {
				k := pcLinTransStepKey(pfx, step, gs)
				at := pfx + "/" + string(rune('a'+step)) + "/" + string(rune('a'+gs))
				if prev, dup := seen[k]; dup {
					t.Fatalf("lintrans step key %d collides: %s and %s", k, prev, at)
				}
				seen[k] = at
			}
		}
	}

	seen = map[uint32]string{}
	for _, pfx := range []string{"c2s", "s2c"} {
		for step := 0; step < 256; step++ {
			k := pcPermAccumStepKey(pfx, step)
			at := pfx + "/" + string(rune('a'+step%26))
			if prev, dup := seen[k]; dup {
				t.Fatalf("permaccum step key %d collides: %s and %s", k, prev, at)
			}
			seen[k] = at
		}
	}

	seen = map[uint32]string{}
	for call := 0; call < 2; call++ {
		for op := 0; op < 256; op++ {
			k := pcEvalModStepKey(call, op)
			at := string(rune('a'+call)) + "/" + string(rune('a'+op%26))
			if prev, dup := seen[k]; dup {
				t.Fatalf("evalmod step key %d collides: %s and %s", k, prev, at)
			}
			seen[k] = at
		}
	}
}

// The step key the prover puts on the wire is packed into aux as (key<<16 | count)
// and unpacked by the C++ dispatch as aux>>16. Keys must survive that round trip,
// including the widest one the packing can produce.
func TestStepKeySurvivesAuxPacking(t *testing.T) {
	for _, k := range []uint32{
		pcLinTransStepKey("c2s", 0, 0),
		pcLinTransStepKey("s2c", 255, 255),
		pcPermAccumStepKey("s2c", 255),
		pcEvalModStepKey(1, 0xFFFF),
	} {
		aux := uint64(k)<<16 | 0xFFFF
		if got := uint32(aux >> 16); got != k {
			t.Errorf("step key %d did not survive aux packing (got %d)", k, got)
		}
	}
}

// TestBootstrapPlanProbeEndToEnd exercises the whole plan path: probe -> manifest
// -> the (limb, topology_key, mod_count) rows the CRS plan and the sidecar are
// both built from.
//
// The two consumers must agree, and they only do because they read the same rows.
// A plan that declares a key no artifact claims is `missing`; an artifact whose
// (op, limb) no plan row declares is `undeclared`; `verify` rejects on either. So
// the property under test is not "the probe produced something" but "every row is
// well formed enough for both consumers" -- a row whose topology key resolves to
// no crs_id would be planned as nothing and proved as an unplanned op.
func TestBootstrapPlanProbeEndToEnd(t *testing.T) {
	if testing.Short() {
		t.Skip("runs a real bootstrap; skipped under -short")
	}
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_Q0BITS", "60")
	t.Setenv("HECATE_LATTIGO_SCALE", "26")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	vm := newTestVM(t)

	// The probe encrypts at the program's recorded bootstrap-input shape; this test
	// has no program, so it names one explicitly (level 0, the default scale).
	shape := filepath.Join(t.TempDir(), btpInputShapeFile)
	ds := vm.params.DefaultScale()
	if err := os.WriteFile(shape, []byte(fmt.Sprintf("0 %d %s\n", ds.Value.Prec(),
		ds.Value.Text('p', 0))), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HECATE_BTP_INPUT_SHAPE", shape)

	path := filepath.Join(t.TempDir(), "plan.manifest")
	rows, err := EmitBootstrapPlan(vm, path)
	if err != nil {
		t.Fatalf("EmitBootstrapPlan: %v", err)
	}
	if rows == 0 {
		t.Fatal("probe declared no proofs")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Every row must carry a limb and a topology key with a parseable field slot;
	// without one the C++ side can assign no crs_id and the row is unusable to both
	// consumers.
	parsed, bad := 0, 0
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		for i := 4; i+1 < len(f); i += 2 {
			topo := f[i+1]
			parsed++
			if !strings.Contains(topo, "_LIMB_") {
				bad++
				if bad < 5 {
					t.Errorf("row %q has no _LIMB_ token: no field slot, no crs_id", topo)
				}
			}
		}
	}
	if parsed != rows {
		t.Errorf("counted %d rows, EmitBootstrapPlan reported %d", parsed, rows)
	}
	t.Logf("probe -> %d plan rows, all with a parseable field slot", parsed)

	// THE BIG-FIELD RANGE CLOSERS, ONE ROW PER BOARD.
	//
	// A key-switch runs d+1 of them at d+1 different widths (bits(P) for the X<P
	// bound, bits(each digit's group product) for the rest). They used to share one
	// "MPRANGE" topology key, hence one crs_id, so under crs-plan addressing the
	// first minted the key and every later one aborted on ensure_crs's fnv check.
	// Asserted from the PROBE because this is where the rows are minted: the crs_id
	// derivation can be right and still never be exercised if the manifest only ever
	// names one of them.
	nx, nd, stale := 0, 0, 0
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		for i := 4; i+1 < len(f); i += 2 {
			topo := f[i+1]
			switch {
			case strings.HasPrefix(topo, "MPRANGEX"):
				nx++
			case strings.HasPrefix(topo, "MPRANGED"):
				nd++
				if !strings.Contains(topo, "_I") {
					t.Errorf("MPRANGED row %q carries no _I digit token -- every digit "+
						"would collapse onto one crs_id", topo)
				}
			case strings.HasPrefix(topo, "MPRANGE"):
				// Neither X nor D: the old undifferentiated key.
				stale++
			}
			// The range board bakes only (n, B) and M-1, so a Galois token on its key
			// mints one identical big-field key per rotation.
			if strings.HasPrefix(topo, "MPRANGE") && strings.Contains(topo, "_G") {
				t.Errorf("range row %q carries a Galois token: one key per rotation", topo)
			}
		}
	}
	if stale > 0 {
		t.Errorf("%d undifferentiated MPRANGE row(s): the X<P and per-digit closers "+
			"are different constraint systems and cannot share a key", stale)
	}
	if nx == 0 || nd == 0 {
		t.Errorf("range closers missing from the plan (X<P rows=%d, digit rows=%d) -- "+
			"nothing would bound the shared CRT integers", nx, nd)
	}
	t.Logf("range closers: %d X<P + %d per-digit rows", nx, nd)

	// THE BOOTSTRAP'S OWN BOUNDARY (plan_edges.go: resolveBoundary).
	//
	// Every sub-proof is numbered in a synthetic band, so no edge crosses it: the
	// compiler's "op P feeds the bootstrap" names an index no sub-proof carries, and
	// the family's input/output resolve as program endpoints that no --expect record
	// can ever pin (they are server-side intermediates). The probe is the only party
	// that can say WHICH sub-proof reads the incoming ciphertext and which produces
	// the outgoing one; expand_bootstrap_sidecar rewrites the compiler's two edges
	// onto them. Without these lines that rewrite cannot happen and verify REJECTS.
	edges, err := os.ReadFile(path + ".edges")
	if err != nil {
		t.Fatalf("probe wrote no edges file: %v", err)
	}
	entry, exit, interior := 0, 0, 0
	for _, line := range strings.Split(string(edges), "\n") {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "entry":
			entry++
			if len(f) != 4 {
				t.Errorf("entry line %q: want `entry <sub_op> <operand> <limbs>`", line)
			}
		case "exit":
			exit++
			if len(f) != 3 {
				t.Errorf("exit line %q: want `exit <sub_op> <limbs>`", line)
			}
		default:
			interior++
		}
	}
	if entry != 1 || exit != 1 {
		t.Errorf("boundary not declared exactly once (entry=%d exit=%d): the "+
			"bootstrap's input/output stay unpinnable endpoints", entry, exit)
	}
	if interior == 0 {
		t.Error("no interior edges: every hand-off inside the bootstrap would resolve " +
			"as a program input")
	}
	t.Logf("edges: %d interior + entry/exit boundary", interior)

	// DATAFLOW COVERAGE, per consumer region.
	//
	// Every operand with no producing proof becomes a dangling endpoint, and for an
	// interior value of the bootstrap that endpoint can never be pinned -- the client
	// never saw it -- so each one is a verify REJECT. The counts that matter are the
	// DISTINCT ones: a consumer is registered once per limb with the same limb-0
	// fingerprint, so raw registrations overstate the gap by the limb count (the same
	// state reads 646 raw and 62 distinct).
	cov, err := os.ReadFile(path + ".edges.coverage")
	if err != nil {
		t.Fatalf("probe wrote no coverage artifact: %v", err)
	}
	type covRow struct{ bound, unbound, distB, distUB, self, zero int }
	covRows := map[string]covRow{}
	for _, line := range strings.Split(string(cov), "\n") {
		f := strings.Fields(line)
		if len(f) != 7 {
			continue
		}
		n := make([]int, 6)
		for i := 0; i < 6; i++ {
			n[i], _ = strconv.Atoi(f[i+1])
		}
		covRows[f[0]] = covRow{n[0], n[1], n[2], n[3], n[4], n[5]}
	}
	if len(covRows) == 0 {
		t.Fatal("coverage artifact is empty")
	}

	// The inner sum's ÷P mod-down: its operand is the inner sum's component 1, but
	// the producer registration published only component 0, so every one of these
	// resolved to no producing proof -- 37 distinct, the largest single hole in the
	// bootstrap's declared dataflow, with the value sitting in the component the
	// registration did not publish. Regression guard, because the failure mode is
	// silent: the plan simply declares fewer edges and the gap shows up much later as
	// unpinnable endpoints.
	if r, ok := covRows["mdp_prod"]; !ok {
		t.Error("no mdp_prod coverage row: the ÷P mod-downs declared no operand at all")
	} else if r.distUB != 0 {
		t.Errorf("mdp_prod: %d distinct operand(s) with no producing proof (want 0) -- "+
			"the inner sum must register BOTH components as producers, since the "+
			"mod-down consumes component 1", r.distUB)
	}

	// The BSGS inner sum's diagonal-0 operand, P*c. For i != 0 the operand is a baby
	// rotation, published by its BABYC board; rotation by zero is the identity so
	// ctPreRot[0] never exists and nothing published P*c -- one hand-off per matrix
	// step (measured 4 in c2s + 3 in s2c) that the inner sum could claim freely. The
	// scaling is now emitted as the plaintext multiply it is, so it lands on the
	// existing plainop board and its output is a registered producer.
	for _, r := range []string{"ltc2s_in", "lts2c_in"} {
		if row, ok := covRows[r]; !ok {
			t.Errorf("no %s coverage row: the inner sums declared no operand at all", r)
		} else if row.distUB != 0 {
			t.Errorf("%s: %d distinct operand(s) with no producing proof (want 0) -- "+
				"the diagonal-0 operand P*c must be emitted as a plainop so a board "+
				"publishes it", r, row.distUB)
		}
	}

	// MulThenAdd -- the Paterson-Stockmeyer baby step, res += coeff*X -- dumps TWO
	// boards and used to declare edges for neither, so its result (the polynomial
	// evaluation's running accumulator) was never registered as a producer and
	// everything reading it was unbound: 6 EvalMod operands and 6 rescale operands.
	if row, ok := covRows["lo_b"]; ok && row.distUB != 0 {
		t.Errorf("lo_b: %d distinct operand(s) with no producing proof (want 0) -- "+
			"the MTA split must register its ADD half's result as a producer",
			row.distUB)
	}

	// A self-edge means the value IS produced and the producing side just was not
	// registered separately -- a wiring gap that is always fixable here, unlike a
	// missing board. Any nonzero count is a bug in the edge declarations.
	for region, r := range covRows {
		if r.self != 0 {
			t.Errorf("%s: %d operand(s) unbound only because their sole producer is "+
				"the consumer -- a missing producer registration", region, r.self)
		}
	}

	// THE WHOLE-FAMILY INVARIANT. Every hand-off inside the bootstrap must resolve to
	// a producing proof, because an unbound one is a value the prover can choose.
	// Exactly two regions may carry one, and both for a stated reason:
	//
	//   scaledown_operand  the family's own INPUT, bound by the BOUNDARY declaration
	//                      rather than an interior edge.
	//
	// That is the whole allowlist, and it is the point: a NEW unbound region fails
	// here, so the next gap cannot arrive quietly.
	allowed := map[string]int{"scaledown_operand": 1}
	totalUB := 0
	for region, r := range covRows {
		if r.distUB == 0 {
			continue
		}
		totalUB += r.distUB
		if cap, ok := allowed[region]; !ok || r.distUB > cap {
			t.Errorf("%s: %d distinct operand(s) with no producing proof (allowed %d) "+
				"-- a hand-off nothing produces is a value the prover chooses",
				region, r.distUB, cap)
		}
	}
	t.Logf("dataflow coverage: %d distinct hand-off(s) with no producing proof "+
		"(the family's own input, bound by the boundary declaration)", totalUB)
}

// TestEmitBootstrapPlanRefusesAnUnknownInputShape: the probe pins ScaleDown's
// scale-up and ModUp's message-ratio scalar, both functions of the bootstrap's INPUT
// shape, so it must not guess one -- a plan at a default shape pins constants the
// real program never uses. And the "knowingly partial plan" override is refused,
// not honored.
func TestEmitBootstrapPlanRefusesAnUnknownInputShape(t *testing.T) {
	vm := newTestVM(t)
	vm.dir = t.TempDir() // a context with no recorded shape
	t.Setenv("HECATE_BTP_INPUT_SHAPE", "")
	os.Unsetenv("HECATE_BTP_INPUT_SHAPE")
	if _, err := EmitBootstrapPlan(vm, filepath.Join(t.TempDir(), "p.manifest")); err == nil ||
		!strings.Contains(err.Error(), "input shape") {
		t.Fatalf("probe ran without the program's bootstrap input shape (err=%v)", err)
	}
	t.Setenv("HECATE_ALLOW_PARTIAL_CATALOG", "1")
	if _, err := EmitBootstrapPlan(vm, filepath.Join(t.TempDir(), "p.manifest")); err == nil ||
		!strings.Contains(err.Error(), "HECATE_ALLOW_PARTIAL_CATALOG") {
		t.Fatalf("probe honored HECATE_ALLOW_PARTIAL_CATALOG (err=%v)", err)
	}
}
