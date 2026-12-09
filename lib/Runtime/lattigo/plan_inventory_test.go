package main

// TestPlanKeyInventory answers "can we bake every key for this configuration?"
// without baking any of them.
//
// It runs the SETUP probe (plan-only: every board is declared, no trace buffer is
// written) and reports the distinct keys the plan needs, grouped by family and by
// prover field. That grouping is the thing that decides feasibility: a key's size is
// FIXED[field] + K*domain(constraints) (CrsSizeModel.h), the big-int 60/61-bit fields
// carry a ~2.2 GB fixed term against ~0.35 GB for the 28-bit native ones, and every
// gadget here is per-coefficient, so constraints -- and therefore bytes above the
// fixed term -- scale linearly in the ring degree.
//
// Unlike TestPlanOnlyProbeYieldsExactPlan this one takes its parameters from the
// AMBIENT environment rather than pinning them, so the same probe can sweep ring
// degrees and chain depths. Gated on RUN_PLAN_INVENTORY=1.

import (
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// envDefault sets k only when the caller's environment leaves it unset (a DEFAULT,
// not an override), and through t.Setenv so it is restored when the test ends --
// os.Setenv leaked PCOUNT=2 into every later test of the package, which then
// failed the single-P relin/rotate traces for a regime they never asked for.
func envDefault(t *testing.T, k, v string) {
	if os.Getenv(k) == "" {
		t.Setenv(k, v)
	}
}

func TestPlanKeyInventory(t *testing.T) {
	if os.Getenv("RUN_PLAN_INVENTORY") != "1" {
		t.Skip("set RUN_PLAN_INVENTORY=1 to run the plan key inventory probe")
	}
	// The gate's regime as the default; any of these can be overridden to sweep.
	envDefault(t, "HECATE_LATTIGO_LOGN", "15")
	envDefault(t, "HECATE_LATTIGO_QCOUNT", "4")
	envDefault(t, "HECATE_LATTIGO_QBITS", "28")
	envDefault(t, "HECATE_LATTIGO_Q0BITS", "60")
	envDefault(t, "HECATE_LATTIGO_SCALE", "26")
	envDefault(t, "HECATE_LATTIGO_PCOUNT", "2")
	t.Setenv("HECATE_VFHE_SINK", "selfcheck")
	t.Setenv("HECATE_PLAN_ONLY", "1")

	dir := os.Getenv("PLAN_INVENTORY_DIR")
	if dir == "" {
		dir = t.TempDir()
	} else if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HECATE_CTOS_DUMP", dir)

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper: %v", err)
	}
	pt := ckks.NewPlaintext(vm.params, 0)
	if err := vm.encoder.Encode(make([]float64, vm.slots), pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	vm.ciphers = []*rlwe.Ciphertext{ct}
	_, sink, levelQ, levelP, ok := vm.captureModUp(0)
	if !ok {
		t.Fatal("captureModUp failed")
	}
	// proveBootstrap declares the families captureModUp does not stream; a probe
	// that skips it under-declares the plan.
	vm.proveBootstrap(sink, levelQ, levelP)

	raw, err := os.ReadFile(filepath.Join(dir, "ctos_proofs.manifest"))
	if err != nil {
		t.Fatalf("no manifest: %v", err)
	}
	// One DISPATCH per (limb, topology) pair; one KEY per distinct topology key
	// (crs_bootstrap_variant folds several keys together -- e.g. it drops the Galois
	// token -- so distinct topology keys is an upper bound on distinct CRS).
	type stat struct{ dispatches, keys int }
	byFam := map[string]*stat{}
	byField := map[string]*stat{}
	seen := map[string]bool{}
	dispatches, lines := 0, 0
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		lines++
		for i := 4; i+1 < len(f); i += 2 {
			topo := f[i+1]
			fam := topo
			if j := strings.Index(fam, "_"); j > 0 {
				fam = fam[:j]
			}
			// Trailing catalog slot: everything after "_LIMB_<n>_".
			field := "?"
			if p := strings.Index(topo, "_LIMB_"); p >= 0 {
				rest := topo[p+6:]
				if q := strings.Index(rest, "_"); q >= 0 {
					field = rest[q+1:]
				}
			}
			if byFam[fam] == nil {
				byFam[fam] = &stat{}
			}
			if byField[field] == nil {
				byField[field] = &stat{}
			}
			byFam[fam].dispatches++
			byField[field].dispatches++
			dispatches++
			if !seen[topo] {
				seen[topo] = true
				byFam[fam].keys++
				byField[field].keys++
			}
		}
	}
	if dispatches == 0 {
		t.Fatal("probe declared no proofs")
	}
	logN, _ := strconv.Atoi(os.Getenv("HECATE_LATTIGO_LOGN"))
	t.Logf("logN=%s qcount=%s pcount=%s: %d manifest lines, %d dispatches, "+
		"%d DISTINCT KEYS", os.Getenv("HECATE_LATTIGO_LOGN"),
		os.Getenv("HECATE_LATTIGO_QCOUNT"), os.Getenv("HECATE_LATTIGO_PCOUNT"),
		lines, dispatches, len(seen))

	dump := func(title string, m map[string]*stat) {
		ks := make([]string, 0, len(m))
		for k := range m {
			ks = append(ks, k)
		}
		sort.Slice(ks, func(i, j int) bool { return m[ks[i]].keys > m[ks[j]].keys })
		t.Logf("  %s:", title)
		for _, k := range ks {
			t.Logf("    %-14s keys=%-5d dispatches=%d", k, m[k].keys, m[k].dispatches)
		}
	}
	dump("by family", byFam)
	dump("by prover field", byField)

	// Write the distinct keys out so the crs_id folding (CrsPlan.h) can be applied
	// by the C++ derivation rather than re-implemented here.
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	kf := filepath.Join(dir, "distinct_topology_keys.txt")
	if err := os.WriteFile(kf, []byte(strings.Join(out, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("  distinct topology keys -> %s (N=2^%d)", kf, logN)
}
