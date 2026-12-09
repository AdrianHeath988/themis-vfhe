package main

// E2E prover test for the ModUp SINGLE-P key-switch board (flushKS1).
//
// This one is deliberately NOT synthetic. The board itself is the ordinary single-P
// key-switch -- vfhe::layout_relin, the same circuit TestProveRelinE2E already
// proves -- so a hand-built buffer would re-test the board and miss the part that is
// actually new: the map->buffer ASSEMBLY in flushKS1.
//
// That assembly exists because the sink collects regions into a map (the streaming
// capture needs to, to stay bounded) while relinSink fills a layout_relin buffer
// directly as regions arrive. flushKS1 applies the same mapping on the flush, and a
// wrong offset there produces a buffer that only the prover can reject. selfCheckRelinAt
// catches most of it by recomputing the relation from the buffer; this closes the
// rest by proving the artifact the capture actually wrote.
//
// The op under test had no board at all until recently: the dense->sparse
// encapsulation key is generated at one Q prime and one P prime, so the multi-P
// traced gadget product rejected it and the switch fell back to an UNTRACED call --
// changing the ciphertext with no proof and leaving ModUp's INTT operand bound to
// nothing.

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ks1ManifestLine finds the manifest line the ks1 flush wrote, and returns the
// prover argv it fully specifies. The manifest is the contract between capture and
// prover, so driving the prover from it (rather than from a key this test composes)
// is what makes this a test of the capture.
func ks1ManifestLine(t *testing.T, dir string) (string, []string) {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, "ctos_proofs.manifest"))
	if err != nil {
		t.Fatalf("no dump manifest: %v", err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	var seen []string
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) == 0 || !strings.HasPrefix(fields[0], "btp_ks1_") {
			continue
		}
		// "<name> <bytes> <mod_count> <aux> [<limb> <topo>]..." -- at least one
		// limb/topology pair is what makes the line dispatchable. A pair-less line
		// means every per-digit prime missed vm.primeToSlot, so no crs_id can be
		// derived and the buffer is unprovable however sound it is.
		seen = append(seen, sc.Text())
		if len(fields) < 6 {
			continue
		}
		// The tool takes the path in place of the name and the rest verbatim.
		args := append([]string{"lattigo", filepath.Join(dir, fields[0])}, fields[1:]...)
		return fields[0], args
	}
	if len(seen) > 0 {
		t.Fatalf("btp_ks1_* is captured but carries no limb/topology pair, so it "+
			"cannot be dispatched:\n  %s", strings.Join(seen, "\n  "))
	}
	t.Fatal("no btp_ks1_* line in the dump manifest at all: the single-P ModUp " +
		"key-switch was not captured (it used to fall back to an untraced call)")
	return "", nil
}

// TestKS1SNARK captures a real bootstrap, then proves the single-P key-switch
// buffer that capture wrote. Guarded by RUN_KS1_SNARK=1 (real CRS).
func TestKS1SNARK(t *testing.T) {
	if os.Getenv("RUN_KS1_SNARK") != "1" {
		t.Skip("set RUN_KS1_SNARK=1 to run the single-P ModUp key-switch prover")
	}
	tool := filepath.Join(repoRoot(), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		t.Fatalf("vfhe_prove_tool not built: %v", err)
	}
	t.Setenv("HECATE_LATTIGO_LOGN", "15")
	t.Setenv("HECATE_LATTIGO_QCOUNT", "4")
	t.Setenv("HECATE_LATTIGO_QBITS", "28")
	t.Setenv("HECATE_LATTIGO_Q0BITS", "60")
	t.Setenv("HECATE_LATTIGO_SCALE", "26")
	t.Setenv("HECATE_LATTIGO_PCOUNT", "2")
	// The capture only needs to self-check and write; the proving is the tool's job
	// below, so the in-process sink must not try to prove anything itself.
	t.Setenv("HECATE_VFHE_SINK", "selfcheck")
	dir := t.TempDir()
	t.Setenv("HECATE_CTOS_DUMP", dir)
	// The ks1 flush happens once, at ModUp's head, before any rotation. Capping the
	// rotations keeps the dump to a few hundred MB instead of tens of GB without
	// touching the buffer under test.
	t.Setenv("HECATE_CTOS_MAX", "1")

	vm := newTestVM(t)
	if err := vm.ensureBootstrapper(); err != nil {
		t.Fatalf("ensureBootstrapper: %v", err)
	}
	pt := ckks.NewPlaintext(vm.params, 0)
	data := make([]float64, vm.slots)
	for i := range data {
		data[i] = 0.1 + float64(i%7)*0.011
	}
	if err := vm.encoder.Encode(data, pt); err != nil {
		t.Fatal(err)
	}
	ct, err := vm.encryptor.EncryptNew(pt)
	if err != nil {
		t.Fatal(err)
	}
	vm.ciphers = []*rlwe.Ciphertext{ct}
	if _, _, _, _, ok := vm.captureModUp(0); !ok {
		t.Fatal("captureModUp failed")
	}

	name, args := ks1ManifestLine(t, dir)
	// One dispatch per limb/topology pair. A key-switch is only proved when EVERY
	// factor is -- the Q limbs carry the MAC and the mod-down residues, the special
	// prime carries the c_P roundtrip -- so the count is part of the assertion below.
	factors := (len(args) - 5) / 2
	t.Logf("proving the capture's own buffer: %s, %d factors (%v)", name, factors, args[2:])
	cmd := exec.Command(tool, args...)
	cmd.Env = append(os.Environ(), "HECATE="+repoRoot(), "HECATE_PROVER_SELFCHECK=1")
	out, _ := cmd.CombinedOutput()
	s := string(out)
	if os.Getenv("HECATE_CRS_GENONLY") == "1" {
		// Bake pass: the tool stops after keygen, so there is no verdict to assert.
		t.Logf("crs bake pass only:\n%s", tailLines(s, 6))
		return
	}
	if strings.Contains(s, "R1CS not satisfied") {
		t.Fatalf("ks1: R1CS NOT satisfied -- the flushKS1 buffer assembly disagrees "+
			"with layout_relin\n%s", tailLines(s, 30))
	}
	// Assert the TALLY, not merely that some line said OK. "contains proof=OK"
	// is satisfied by one factor out of two, and a half-proved key-switch is exactly
	// the shape this whole exercise keeps finding: the P factor was being dropped
	// silently by the dispatch's limb_index >= mod_count gate and reported as a skip.
	want := fmt.Sprintf("passed=%d failed=0 skipped=0", factors)
	if !strings.Contains(s, want) {
		t.Fatalf("ks1: expected every factor proved (%q), got:\n%s",
			want, tailLines(s, 30))
	}
	t.Logf("ks1 proved, all %d factors:\n%s", factors, tailLines(s, 8))
}

func tailLines(s string, n int) string {
	l := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(l) > n {
		l = l[len(l)-n:]
	}
	return strings.Join(l, "\n")
}
