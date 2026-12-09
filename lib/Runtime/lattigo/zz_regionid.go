package main

// TEMPORARY region identification (HECATE_REGION_ID).
//
// Five consumed values have no producing proof even though a proof exists on both
// ends -- meaning the two ends read different CAPTURES of the same logical value.
// Rather than guess region names (which has been wrong three times), index every
// polynomial the capture ever writes and ask, for each unbound operand, where else
// that exact polynomial appears. The answer names the producer's region directly.
//
// Poly() is the single entry point for every region write, so one hook sees all of
// them. Limb-0 slices are already the q0 residues, so the raw hash is the same
// commitment ctLimb0 uses, one component at a time.

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

var regIndex = map[uint64][]string{}
var regAsked = map[string]map[string]int{}

func regionIDOn() bool { return os.Getenv("HECATE_REGION_ID") != "" }

func polyHash(v []uint64) uint64 {
	h := uint64(1469598103934665603)
	for _, x := range v {
		h = (h ^ x) * 1099511628211
	}
	return h
}

// regIndexPoly records where a polynomial was seen. Called for every write.
func regIndexPoly(region string, idx int, vals []uint64) {
	if !regionIDOn() || len(vals) == 0 {
		return
	}
	h := polyHash(vals)
	key := fmt.Sprintf("%s[%d]", region, idx)
	for _, e := range regIndex[h] {
		if e == key {
			return
		}
	}
	regIndex[h] = append(regIndex[h], key)
}

// regAsk reports every region this exact polynomial also lives in.
func regAsk(who string, vals []uint64, selfRegion string) {
	if !regionIDOn() || len(vals) == 0 {
		return
	}
	if regAsked[who] == nil {
		regAsked[who] = map[string]int{}
	}
	var hits []string
	for _, e := range regIndex[polyHash(vals)] {
		if !strings.HasPrefix(e, selfRegion+"[") {
			// strip the index: the REGION is the answer, not which slice of it
			if i := strings.IndexByte(e, '['); i > 0 {
				hits = append(hits, e[:i])
			}
		}
	}
	sort.Strings(hits)
	uniq := hits[:0]
	for i, h := range hits {
		if i == 0 || h != hits[i-1] {
			uniq = append(uniq, h)
		}
	}
	if len(uniq) == 0 {
		regAsked[who]["<appears nowhere else>"]++
	} else {
		regAsked[who][strings.Join(uniq, ", ")]++
	}
}

// regWhere is regAsk's query half, by FINGERPRINT rather than by value: the
// unbound consumers are resolved long after their regions were cleared, but their
// commitment survives in edgeSide.fp, and for a LIMB-0 region that commitment is
// the same hash regIndex stores (limb-0 residues are already < q0, so `x % q0`
// and `x` agree). Returns the distinct regions holding that polynomial, minus the
// consumer's own.
func regWhere(fp uint64, selfRegion string) []string {
	if !regionIDOn() {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	for _, e := range regIndex[fp] {
		i := strings.IndexByte(e, '[')
		if i <= 0 {
			continue
		}
		r := e[:i]
		if r == selfRegion || seen[r] {
			continue
		}
		seen[r] = true
		out = append(out, r)
	}
	sort.Strings(out)
	return out
}

func regReport() {
	if !regionIDOn() {
		return
	}
	fmt.Fprintf(os.Stderr, "\n=== REGION IDENTIFICATION: where else does each unbound operand live? ===\n")
	keys := make([]string, 0, len(regAsked))
	for k := range regAsked {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(os.Stderr, "  %s\n", k)
		type kv struct {
			s string
			n int
		}
		var rows []kv
		for a, n := range regAsked[k] {
			rows = append(rows, kv{a, n})
		}
		sort.Slice(rows, func(i, j int) bool { return rows[i].n > rows[j].n })
		for i, r := range rows {
			if i >= 4 {
				break
			}
			fmt.Fprintf(os.Stderr, "      %-58s %d\n", r.s, r.n)
		}
	}
}
