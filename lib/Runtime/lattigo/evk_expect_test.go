package main

// The evk expectation emitter names its nets from a crs_id it DERIVES, and the
// verifier names the same nets from a crs_id the PROVER derives (in C++). Nothing
// in either build catches a drift between the two -- it surfaces at verify time as
// [UNKNOWN] plus [UNPINNED], which reads like a coverage gap rather than a naming
// bug. So both derivations carry the same fixtures: the cases below are exactly
// tools/crs_id_test.cpp's, and the net grammar is ChainVerifier.h's.

import (
	"os"
	"testing"
)

// The key-switch rows of tools/crs_id_test.cpp, asserted against the Go mirror.
// The C++ side is called with mod_count = 5 and a one-rung ladder, so no bucket
// token appears.
func TestCrsIDForKeySwitchMatchesCxx(t *testing.T) {
	caps := []uint32{5}
	cases := []struct{ tk, want string }{
		{"RELIN_LIMB_1_Q14_28", "relin__Q14_28__g1"},
		{"RELIN_LIMB_2_P0_28", "relin__P0_28__g1"},
		{"ROTATE_OFF3_LIMB_0_Q14_28", "rotate__Q14_28__off3__g1"},
		{"ROTATE_OFFm3_LIMB_0_Q14_28", "rotate__Q14_28__offm3__g1"},
	}
	for _, c := range cases {
		if got := crsIDForKeySwitch(c.tk, 5, caps); got != c.want {
			t.Errorf("crsIDForKeySwitch(%q) = %q, want %q", c.tk, got, c.want)
		}
	}
	// Nothing outside the key-switch family has a Global evk port; a plausible id
	// for one of those ops would name a net no proof presents.
	for _, tk := range []string{"ADD_LIMB_0_Q14_28", "MPKSD_L4_P2_D2_LIMB_0_Q14_28"} {
		if got := crsIDForKeySwitch(tk, 5, caps); got != "" {
			t.Errorf("crsIDForKeySwitch(%q) = %q, want empty", tk, got)
		}
	}
}

// With more than one blueprint rung the bucket cap IS a shape determinant and
// enters the id (crs_blueprint_cap), before rotate's offset variant.
func TestCrsIDCarriesBlueprintBucket(t *testing.T) {
	caps := []uint32{3, 6}
	if got := crsIDForKeySwitch("RELIN_LIMB_1_Q14_28", 2, caps); got != "relin__Q14_28__B3__g1" {
		t.Errorf("mod_count 2 -> %q", got)
	}
	if got := crsIDForKeySwitch("RELIN_LIMB_1_Q14_28", 5, caps); got != "relin__Q14_28__B6__g1" {
		t.Errorf("mod_count 5 -> %q", got)
	}
	if got := crsIDForKeySwitch("ROTATE_OFFm3_LIMB_0_Q14_28", 2, caps); got != "rotate__Q14_28__B3__offm3__g1" {
		t.Errorf("rotate -> %q", got)
	}
}

// A one-rung ladder must leave the id byte-identical to the pre-bucketing one, or
// every existing CRS file is orphaned and every net renamed.
func TestSingleRungLadderCarriesNoBucket(t *testing.T) {
	if got := crsIDForKeySwitch("RELIN_LIMB_1_Q14_28", 4, []uint32{5}); got != "relin__Q14_28__g1" {
		t.Errorf("one rung -> %q", got)
	}
}

func TestMaintenanceCapsFromEnv(t *testing.T) {
	t.Setenv("HECATE_VFHE_MAINT_CAPS", "6,3,3")
	got := maintenanceCapsFromEnv()
	if len(got) != 2 || got[0] != 3 || got[1] != 6 {
		t.Fatalf("caps = %v, want [3 6] (sorted, deduped)", got)
	}
	os.Unsetenv("HECATE_VFHE_MAINT_CAPS")
	if got := maintenanceCapsFromEnv(); len(got) != 0 {
		t.Fatalf("unset -> %v, want empty (caller falls back to one blueprint)", got)
	}
}

func TestMaintenanceCapFor(t *testing.T) {
	caps := []uint32{3, 6}
	for _, c := range []struct{ mc, want uint32 }{{1, 3}, {3, 3}, {4, 6}, {6, 6}, {9, 9}} {
		if got := maintenanceCapFor(c.mc, caps); got != c.want {
			t.Errorf("cap for mod_count %d = %d, want %d", c.mc, got, c.want)
		}
	}
}

// The P-factor mark carries its factor index (== mod_count) in the LIMB token,
// which is what the P board's ports land under; a Q mark carries its own limb.
func TestLimbOfTopologyKey(t *testing.T) {
	for _, c := range []struct {
		key  string
		want int
	}{
		{"RELIN_LIMB_0_Q14_28", 0},
		{"RELIN_LIMB_2_P0_28", 2},
		{"ROTATE_OFFm3_LIMB_11_Q15_28", 11},
	} {
		got, ok := limbOfTopologyKey(c.key)
		if !ok || got != c.want {
			t.Errorf("limbOfTopologyKey(%q) = %d,%v; want %d,true", c.key, got, ok, c.want)
		}
	}
	if _, ok := limbOfTopologyKey("NOLIMBTOKEN_Q14_28"); ok {
		t.Error("a key with no _LIMB_ token must not report a limb")
	}
}

// A blueprint-padded digit is a DIFFERENT net from a real one at the same
// (key, digit): one bucketed key serves several levels, so digit J is key material
// at one and zero at another, and merging them would be a conflict on a completely
// honest run. This is ChainVerifier::evk_pad_split, mirrored.
func TestEvkNetNamePadSplit(t *testing.T) {
	const id = "relin__Q14_28__g1"
	if got := evkNetName(id, 1, 0, 0, 2); got != "g:evk[relin__Q14_28__g1].1.0@0" {
		t.Errorf("real digit -> %q", got)
	}
	if got := evkNetName(id, 2, 1, 0, 2); got != "g:evkpad[relin__Q14_28__g1].2.1@0" {
		t.Errorf("padding digit -> %q", got)
	}
}
