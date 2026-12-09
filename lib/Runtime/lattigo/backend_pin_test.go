package main

// BACKEND PIN.
//
// threshold_probe_test.go MEASURES the backend's centering decisions and compares
// them against what the boards bake. That is a complete check of the transcription
// -- on the day it runs. It says nothing about tomorrow: `external/v-lattigo` is a
// submodule, the circuit is a second implementation of several of its routines, and
// a bump can change a rounding rule under a passing test suite. The failure would
// then be an unsatisfiable board at ~1e-4 per run, which §4d shows is rare enough
// to survive for years.
//
// So the mirrored routines are pinned. Not the whole file -- an unrelated comment
// edit tripping this would train people to re-bless it without looking, which is
// worse than no pin. The AST of each named function is printed and hashed, so the
// check fires exactly when the mirrored logic changes.
//
// WHAT A BLESSED HASH MEANS -- and does not. It means "this routine has not
// changed since we started watching it". It does NOT mean the board mirroring it is
// correct: that is threshold_probe_test's job, and its registry names the mirrors
// still unmeasured. The two are deliberately separate, because a pin is useful from
// the moment it exists whereas a probe has to be written per routine; conflating
// them would leave the backend unwatched until every probe was done.
//
// WHEN THIS FAILS: do not just update the hash. Re-run the mirror probes
// (`go test -run TestMirror`), confirm each board's threshold still matches the
// measured boundary, and only then re-bless. The hash is a prompt to redo the
// measurement, not the measurement itself.

import (
	"crypto/sha256"
	"encoding/hex"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// Every backend routine some board transcribes, with the `mirrors` name(s) that
// claim to follow it. Adding a mirrored site means adding a row.
var pinnedRoutines = []struct {
	file    string   // relative to external/v-lattigo
	fn      string   // function or method name
	mirrors []string // the `mirrors` strings that depend on it
}{
	{"ring/basis_extension.go", "DecomposeAndSplit", []string{"lattigo:DecomposeAndSplit.alpha1"}},
	{"ring/basis_extension.go", "ModDownQPtoQ", []string{"lattigo:ModDownQPtoQ"}},
	{"ring/basis_extension.go", "ModDownQPtoQNTT", []string{"lattigo:ModDownQPtoQ"}},
	{"ring/modup_traced.go", "ModUpCentered", []string{"lattigo:ModUpCentered.V0", "lattigo:ModUpCentered.V1"}},
	{"ring/scaling.go", "DivRoundByLastModulusNTT", []string{"lattigo:DivRoundByLastModulusNTT"}},
}

// The blessed hashes. Empty => the test prints what it found and fails, which is
// how a new row gets its value; see the WHEN THIS FAILS note above for why that is
// the only step that should ever be done by copying.
var pinnedHashes = map[string]string{
	// MEASURED: threshold_probe_test confirms the board's threshold equals this
	// routine's boundary.
	"ring/basis_extension.go:DecomposeAndSplit": "c05aeee258a84d38d93639f84a3351779fb35ac9f14a4ff95f8474210ca2dda1",
	// WATCHED BUT NOT MEASURED: no probe exists for these yet, so the hash records
	// only that they have not moved. TestMirrorRegistryComplete is what stays red
	// until the transcriptions are actually checked.
	"ring/basis_extension.go:ModDownQPtoQ":     "26dedc2226d6cea98ecc3493a3abcbe1f17388e2d63c8f6373c89adf663f5e2e",
	"ring/basis_extension.go:ModDownQPtoQNTT":  "5befe36d2c7e65905f994c5fd9de6a400cab6cacb6286dbbbe8beaf0de244049",
	"ring/modup_traced.go:ModUpCentered":       "c881fea40f14cac2dabaf1ac2a2cd15c79f184944d289712fc35e87898c4c51d",
	"ring/scaling.go:DivRoundByLastModulusNTT": "d818fdfa96f0b395fa1e67df780bed9b172e102cbe8c07f8fe357822f1ca66a1",
}

func lattigoRoot(t *testing.T) string {
	t.Helper()
	// The test runs in lib/Runtime/lattigo.
	root, err := filepath.Abs(filepath.Join("..", "..", "..", "external", "v-lattigo"))
	if err != nil {
		t.Fatalf("resolve v-lattigo: %v", err)
	}
	if _, err := os.Stat(root); err != nil {
		t.Skipf("v-lattigo submodule not present at %s: %v", root, err)
	}
	return root
}

// hashFunc returns the SHA-256 of the printed AST of the named function or method.
// Printing the AST rather than the raw bytes is what makes this insensitive to
// formatting and comments while staying sensitive to every change in the logic.
func hashFunc(t *testing.T, path, name string) (string, bool) {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, nil, 0) // 0 => drop comments
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Name.Name != name {
			continue
		}
		var sb strings.Builder
		if err := printer.Fprint(&sb, fset, fn); err != nil {
			t.Fatalf("print %s.%s: %v", path, name, err)
		}
		sum := sha256.Sum256([]byte(sb.String()))
		return hex.EncodeToString(sum[:]), true
	}
	return "", false
}

func TestBackendPin(t *testing.T) {
	root := lattigoRoot(t)

	var unblessed []string
	for _, r := range pinnedRoutines {
		key := r.file + ":" + r.fn
		got, found := hashFunc(t, filepath.Join(root, r.file), r.fn)
		if !found {
			t.Errorf("MIRRORED ROUTINE GONE: %s no longer defines %s — the boards "+
				"claiming to mirror it (%v) are transcribing something that does not "+
				"exist. Re-measure with `go test -run TestMirror` before touching this.",
				r.file, r.fn, r.mirrors)
			continue
		}
		want := pinnedHashes[key]
		if want == "" {
			unblessed = append(unblessed, "\t"+key+": "+got)
			continue
		}
		if got != want {
			t.Errorf("BACKEND DRIFT: %s changed.\n"+
				"  pinned : %s\n  actual : %s\n"+
				"  mirrors depending on it: %v\n"+
				"  The circuit transcribes this routine's centering decision. Re-run "+
				"`go test -run TestMirror` and confirm each board's threshold still "+
				"matches the measured boundary BEFORE re-blessing the hash.",
				key, want, got, r.mirrors)
		}
	}
	if len(unblessed) > 0 {
		sort.Strings(unblessed)
		t.Errorf("UNPINNED mirrored routines — paste these into pinnedHashes only "+
			"after running the mirror probes:\n%s", strings.Join(unblessed, "\n"))
	}
}

// TestBackendPinCoversEveryMirror keeps the two registries honest with respect to
// each other: every `mirrors` name a board can emit must be produced by some pinned
// routine, or a bump could change a rule nothing is watching.
func TestBackendPinCoversEveryMirror(t *testing.T) {
	covered := map[string]bool{"test:synthetic": true}
	for _, r := range pinnedRoutines {
		for _, m := range r.mirrors {
			covered[m] = true
		}
	}
	declared := []string{
		// Lattigo boards
		"lattigo:DecomposeAndSplit.alpha1",
		"lattigo:ModUpCentered.V0",
		"lattigo:ModUpCentered.V1",
		"lattigo:ModDownQPtoQ",
		"lattigo:DivRoundByLastModulusNTT",
		// SEAL boards. The rescale and key-switch cores are SHARED between backends,
		// so the mirror name is a parameter supplied by the seal::/lattigo:: wrapper.
		// Before that, a SEAL board declared a Lattigo routine -- which is worse than
		// declaring nothing, because the probe would then measure a function that
		// board never executes and report agreement.
		"seal:divide_and_round_q_last_ntt_inplace",
		"seal:switch_key_inplace.qk_half",
		"seal:switch_key_inplace.decompose",
	}
	var uncovered []string
	for _, m := range declared {
		if !covered[m] {
			uncovered = append(uncovered, m)
		}
	}
	if len(uncovered) > 0 {
		t.Errorf("mirrors with no pinned routine — a backend bump would change these "+
			"silently: %v", uncovered)
	}
}
