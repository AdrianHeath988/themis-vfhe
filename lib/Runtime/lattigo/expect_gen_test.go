package main

// The expectation file is read by a DIFFERENT language (vfhe_verify_tool.cpp's
// load_expectations_binary), so nothing in the Go build catches a layout drift.
// These tests assert the bytes against the format as that reader documents it:
//
//	magic "VFHEXPC\1" | u32 count | { u32 name_len, name, u64 nvals, u64[2*nvals] }*

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestWriteExpectationsLayout(t *testing.T) {
	path := filepath.Join(t.TempDir(), "e.bin")
	recs := []expectRec{
		// A plaintext port: three residues, each with a zero high word.
		{net: "k16777216:pt@0", vals: pairsOf([]uint64{1, 2, 3}, 3)},
		// A digested (Global) net: four words that are not elements at all, which
		// the file carries as two (lo, hi) "elements".
		{net: "g:evk[K].d0.0@2", vals: []uint64{1, 2, 3, 0xdeadbeefcafef00d}},
	}
	if err := writeExpectations(path, recs); err != nil {
		t.Fatalf("write: %v", err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	if got := string(b[:8]); got != "VFHEXPC\x01" {
		t.Fatalf("magic = %q", got)
	}
	if n := binary.LittleEndian.Uint32(b[8:]); n != 2 {
		t.Fatalf("count = %d, want 2", n)
	}
	off := 12
	for i, want := range recs {
		nl := int(binary.LittleEndian.Uint32(b[off:]))
		off += 4
		if got := string(b[off : off+nl]); got != want.net {
			t.Fatalf("rec %d net = %q, want %q", i, got, want.net)
		}
		off += nl
		// nvals counts ELEMENTS; the stream that follows is two words each.
		nv := int(binary.LittleEndian.Uint64(b[off:]))
		off += 8
		if nv != len(want.vals)/2 {
			t.Fatalf("rec %d nvals = %d, want %d", i, nv, len(want.vals)/2)
		}
		for j, v := range want.vals {
			if got := binary.LittleEndian.Uint64(b[off:]); got != v {
				t.Fatalf("rec %d word %d = %d, want %d", i, j, got, v)
			}
			off += 8
		}
	}
	if off != len(b) {
		t.Fatalf("trailing %d byte(s)", len(b)-off)
	}
}

// The net names must be exactly what ChainVerifier renders for a CONSTANT port
// ("k<owner>:<role>@<limb>"), or every record lands as [UNKNOWN] and every
// endpoint as [UNPINNED] -- a verify run that reports two kinds of failure for
// one naming slip.
func TestExpectPlaintextNetNames(t *testing.T) {
	s := &modupSink{exp: expectSet{path: "x"}}
	pt := [][]uint64{{7, 8}, {9, 10}, nil}
	s.expectPlaintext(3, []int{0, 2}, pt, 2)

	if len(s.exp.recs) != 1 {
		t.Fatalf("got %d records, want 1 (limb 2 has no plaintext)", len(s.exp.recs))
	}
	want := fmt.Sprintf("k%d:pt@0", bootstrapSubOp(3))
	if s.exp.recs[0].net != want {
		t.Fatalf("net = %q, want %q", s.exp.recs[0].net, want)
	}
	// (lo, hi) per residue: 7 and 8 with zero high words.
	if got := s.exp.recs[0].vals; len(got) != 4 ||
		got[0] != 7 || got[1] != 0 || got[2] != 8 || got[3] != 0 {
		t.Fatalf("vals = %v", got)
	}
}

// Collecting costs a full plaintext copy per proof; without HECATE_EXPECT_OUT the
// probe must not pay it.
func TestExpectPlaintextOffByDefault(t *testing.T) {
	s := &modupSink{}
	s.expectPlaintext(0, []int{0}, [][]uint64{{1}}, 1)
	if len(s.exp.recs) != 0 {
		t.Fatalf("collected %d records with no output path", len(s.exp.recs))
	}
}

// The sub-op band must clear anything the compiler can emit as an op index, or a
// bootstrap sub-proof would collide with a real program op.
func TestBootstrapSubOpBand(t *testing.T) {
	if bootstrapSubOp(0) != 1<<24 {
		t.Fatalf("base = %d", bootstrapSubOp(0))
	}
	if bootstrapSubOp(1) != bootstrapSubOp(0)+1 {
		t.Fatal("sub-op indices must be consecutive in manifest-line order")
	}
}

// digestOf must agree with vfhe::digest_values (include/vfhe/Sha256.h) word for
// word. These vectors were produced by the C++ side; tools/sha256_test.cpp asserts
// the same ones. A drift here makes every evk endpoint report MISMATCH -- which
// reads like a substituted key, i.e. exactly the alarm the mechanism exists to
// raise, for a reason that is really a hashing bug.
func TestDigestMatchesCxx(t *testing.T) {
	cases := []struct {
		name string
		raw  []uint64
		want [4]uint64
	}{
		// The empty input: an evk region that never arrived hashes to this, and it
		// is the case a live run would never produce and an implementation is most
		// likely to get wrong (SHA-256 of zero bytes still has padding).
		{"empty", nil,
			[4]uint64{0x141cfc9842c4b0e3, 0x24b96f99c8f4fb9a, 0x4c939b64e441ae27, 0x55b852781b9995a4}},
		{"pairs(1,2,3)", pairsOf([]uint64{1, 2, 3}, 3),
			[4]uint64{0x21e5efbc804eb604, 0xbceeb665654d8c67, 0xb5cc00a6301179e2, 0x10511538551b3ed2}},
	}
	for _, c := range cases {
		got := digestOf(c.raw)
		for i := 0; i < 4; i++ {
			if got[i] != c.want[i] {
				t.Errorf("%s: word %d = %#x, want %#x", c.name, i, got[i], c.want[i])
			}
		}
	}
	// A longer stream, to cross SHA-256 block boundaries the way a real N-coefficient
	// evk slice does.
	res := make([]uint64, 1024)
	for i := range res {
		res[i] = uint64(i) * 2654435761
	}
	want := [4]uint64{0x13b6af3919ac8aae, 0x841fdc251bdfe761, 0x4f8646472560d9fc, 0x2f7780a76f0732e6}
	got := digestOf(pairsOf(res, 1024))
	for i := 0; i < 4; i++ {
		if got[i] != want[i] {
			t.Errorf("1024 residues: word %d = %#x, want %#x", i, got[i], want[i])
		}
	}
}

// The soundness self-test must corrupt exactly ONE record, and only one matching
// the pattern -- a knob that quietly does nothing turns "REJECT" into evidence the
// check works when it does not, and one that corrupts everything says nothing
// about which net carries the pin.
func TestExpectNegtestCorruptsOneMatchingRecord(t *testing.T) {
	t.Setenv("HECATE_EXPECT_NEGTEST", "g:evk[")
	e := expectSet{path: "x"}
	e.add("k4:m0.pt@0", []uint64{7, 0})
	e.add("g:evk[K].0.0@0", []uint64{1, 2, 3, 4})
	e.add("g:evk[K].0.1@0", []uint64{5, 6, 7, 8})

	if got := e.recs[0].vals[0]; got != 7 {
		t.Errorf("a non-matching record was corrupted: %d", got)
	}
	if got := e.recs[1].vals[0]; got != 1^1 {
		t.Errorf("the first matching record was not corrupted: %d", got)
	}
	if got := e.recs[2].vals[0]; got != 5 {
		t.Errorf("a second matching record was corrupted too: %d", got)
	}
}

// Off by default: an unset (or "0") knob must leave every value untouched, or
// every honest run reports a MISMATCH nobody asked for.
func TestExpectNegtestOffByDefault(t *testing.T) {
	t.Setenv("HECATE_EXPECT_NEGTEST", "")
	e := expectSet{path: "x"}
	e.add("g:evk[K].0.0@0", []uint64{1, 2, 3, 4})
	if e.recs[0].vals[0] != 1 || e.bad {
		t.Fatalf("negtest fired with no knob set: %v", e.recs[0].vals)
	}
}

// The same evk slice is read by thousands of proofs; the file must carry it once.
func TestAddExpectDedupes(t *testing.T) {
	s := &modupSink{exp: expectSet{path: "x"}}
	s.addExpect("g:evk[K].d0.0@0", []uint64{1, 2, 3, 4})
	s.addExpect("g:evk[K].d0.0@0", []uint64{1, 2, 3, 4})
	s.addExpect("g:evk[K].d0.1@0", []uint64{5, 6, 7, 8})
	if len(s.exp.recs) != 2 {
		t.Fatalf("got %d records, want 2", len(s.exp.recs))
	}
}
