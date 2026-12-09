package main

// Catalog coverage is a PRECONDITION of the bootstrap plan, not a statistic.
//
// A chain prime with no catalog slot has no prover field, so every dispatcher skips
// its limb. That alone is unavoidable. What makes it dangerous is that the plan is
// the manifest those same walks write: a skipped limb never enters the plan, the
// verifier never expects a proof for it, `missing` stays zero, and the run can
// ACCEPT with that limb computed and constrained by nothing. CKKS is RNS, so one
// unconstrained limb is enough to choose the plaintext.
//
// It is the one failure mode in this design that fails OPEN. These tests are what
// keep it closed: the gap is reported exactly, and EmitBootstrapPlan refuses.

import (
	"os"
	"strings"
	"testing"
)

func TestCatalogCoverageGapIsEmptyForTheGateRegime(t *testing.T) {
	envDefault(t, "HECATE_LATTIGO_LOGN", "13")
	envDefault(t, "HECATE_LATTIGO_QCOUNT", "4")
	envDefault(t, "HECATE_LATTIGO_QBITS", "28")
	envDefault(t, "HECATE_LATTIGO_Q0BITS", "60")
	envDefault(t, "HECATE_LATTIGO_SCALE", "26")
	envDefault(t, "HECATE_LATTIGO_PCOUNT", "2")

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Skipf("no bootstrapper in this configuration: %v", err)
	}
	gapQ, gapP := vm.catalogCoverageGap()
	// The whole point of pinning the stage primes to the catalog (ensureBootstrapper's
	// StagePrimePool) is that this is empty. If it ever is not, the configuration --
	// not the checker -- is what changed.
	if len(gapQ)+len(gapP) != 0 {
		t.Errorf("catalog gap is not empty: %d Q + %d P prime(s) unbound (Q=%v P=%v); "+
			"their limbs would be computed but never proved",
			len(gapQ), len(gapP), gapQ, gapP)
	}
}

// The gap is computed from the live prime->slot map, so removing a binding is the
// faithful way to simulate a chain prime the catalog does not cover.
func TestCatalogCoverageGapNamesTheUnboundPrime(t *testing.T) {
	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Skipf("no bootstrapper in this configuration: %v", err)
	}
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	if len(Q) < 2 {
		t.Skip("chain too short to drop a prime")
	}
	victim := Q[1]
	if _, ok := vm.primeToSlot[victim]; !ok {
		t.Skip("that prime was already unbound")
	}
	delete(vm.primeToSlot, victim)

	gapQ, _ := vm.catalogCoverageGap()
	found := false
	for _, q := range gapQ {
		if q == victim {
			found = true
		}
	}
	if !found {
		t.Fatalf("the unbound prime %d is not reported in the gap %v", victim, gapQ)
	}
}

// ...and the refusal, which is the part that actually closes the hole: a plan that
// omits a limb must not be written at all.
func TestEmitBootstrapPlanRefusesAPartialCatalog(t *testing.T) {
	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Skipf("no bootstrapper in this configuration: %v", err)
	}
	vm.ensurePrimeToSlot()
	Q := vm.btpEval.BootstrappingParameters.Q()
	if len(Q) < 2 {
		t.Skip("chain too short to drop a prime")
	}
	delete(vm.primeToSlot, Q[1])
	// Leave the override unset: the default posture must be refusal.
	t.Setenv("HECATE_ALLOW_PARTIAL_CATALOG", "")
	os.Unsetenv("HECATE_ALLOW_PARTIAL_CATALOG")

	out := t.TempDir() + "/plan.manifest"
	n, err := EmitBootstrapPlan(vm, out)
	if err == nil {
		t.Fatalf("EmitBootstrapPlan wrote a plan (%d rows) despite an unbound chain "+
			"prime; that plan would omit a limb the verifier never learns to ask for", n)
	}
	if !strings.Contains(err.Error(), "catalog-bound") {
		t.Errorf("refusal does not name the reason: %v", err)
	}
	if _, statErr := os.Stat(out); statErr == nil {
		t.Error("a partial plan was written to disk despite the refusal")
	}
}
