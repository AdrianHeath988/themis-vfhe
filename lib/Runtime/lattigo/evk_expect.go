package main

// Endpoint expectations for the MAIN (non-bootstrap) run's EVALUATION-KEY nets.
//
// WHAT IS UNPINNED AND WHY IT MATTERS. A key-switch board reads the evaluation key
// out of its STATEMENT, not out of its CRS (KeyswitchMAC_gadget): that is what
// makes one key serve every deployment, and the price is that no proof says which
// evk was used. Relinearization is what makes a multiply's result decryptable, so a
// server that key-switches under a key of its own choosing steers the answer while
// every per-proof check, the composition check and the endpoint check still pass.
//
// Naming the port `evk[<crs_id>].<J>.<k>` with PortClass::Global (LatticeZKSink,
// protoboard_generator_SEAL.h) already forces every proof reading one slice onto
// ONE net, so they must agree with each other. Agreement between provers is not
// worth anything on its own -- they can all agree on a key the client never
// published -- so ChainVerifier reports a Global net as an ENDPOINT however many
// proofs read it. This file supplies the other half: an expectation record per net,
// derived from the client's OWN key.
//
// PROVENANCE. Every value here comes from vm.rlk / the Galois key set, and never from
// the trace buffer or from a proof's statement. That distinction is the whole point:
// `--dump-endpoints` will happily hand back the server's own evk, and feeding that to
// `--expect` compares the server against itself.
//
// AND THE KEY SET IS THE CLIENT'S. This file runs in the SETUP PROBE (client_setup.go),
// over the key set the client generated and published -- not one the proving process
// derived. That is the second half of the same argument, and it used not to hold: the
// proving VM generated its own secret key, derived the evaluation keys from it, and
// wrote these records from those objects, so a server could key-switch under keys of
// its own choosing and pin itself against them. The probe holds sk; the prover does
// not, and loads evalkeys.bin instead (vm.go).
//
// The residual harness compromise is now only about the program's INPUTS and OUTPUTS
// (endpoint_expect.go), not about the keys.
//
// HOW TO SLICE rlk. Ground truth is the v-lattigo fork's instrumentation,
// core/rlwe/evaluator_gadget_product_traced.go, NOT inference from Lattigo's public
// API:
//
//	emitEvk(el[i][0][k].Q.Coeffs[u], s.Modulus, s.MRedConstant, i, k, u)  // el = gadgetCt.Value
//
// so for digit i, component k, Q-factor u the residues are
// rlk.Value[i][0][k].Q.Coeffs[u] -- note the FIXED middle index 0
// (BaseTwoDecomposition == 0, so the base-two vector has length 1). The special
// prime follows the same shape off .P.Coeffs[0] at factor index L. The sink index
// (i*ctOut + k)*F + fi matches the board's read offset
// (LatticeZKSink: evk + ((J*kCtSize + k)*F + fi)*kN).
//
// THE TRAP: each coefficient is emitted as ring.IMForm(src[x], q, mred) -- INVERSE
// MONTGOMERY. Lattigo keeps key polynomials in the Montgomery domain and the board
// sees them converted out. An emitter that reads .Coeffs directly produces
// Montgomery-form residues whose digest mismatches -- and a digest mismatch is
// reported as [MISMATCH], i.e. it looks exactly like the substitution attack this
// check exists to catch. The conversion below is the fork's, not a re-derivation.

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
)

// crsGadgetVersion mirrors vfhe::kCrsGadgetVersion (CrsPlan.h). It is the trailing
// "__g<n>" token of every crs_id, so a drift renames every net this file emits and
// the run reports [UNKNOWN] + [UNPINNED] for the same slice. The sidecar's
// mnt_crs_id is the compiler's own spelling of the same id and is cross-checked
// against the derivation below on every proof, which is what catches a drift here
// as a drift rather than as an attack.
const crsGadgetVersion = 1

// ksCtOut is the key-switch output degree: a relin/rotate board produces two
// polynomials, so the evaluation key has two components per digit (kCtSize in
// LatticeZKSink::prove_relin, ctOut in GadgetProductTraced).
const ksCtOut = 2

// maintenanceCapsFromEnv mirrors vfhe::maintenance_caps_from_env: the blueprint
// ladder the COMPILER chose and published. A program-aware ladder cannot be
// re-derived from the catalog, so an unset variable is not "guess K" -- it is the
// single top-of-chain blueprint, exactly as the C++ side falls back.
func maintenanceCapsFromEnv() []uint32 {
	var caps []uint32
	for _, f := range strings.FieldsFunc(os.Getenv("HECATE_VFHE_MAINT_CAPS"),
		func(r rune) bool { return r < '0' || r > '9' }) {
		if v, err := strconv.ParseUint(f, 10, 32); err == nil {
			caps = append(caps, uint32(v))
		}
	}
	sort.Slice(caps, func(i, j int) bool { return caps[i] < caps[j] })
	out := caps[:0]
	for i, c := range caps {
		if i == 0 || c != caps[i-1] {
			out = append(out, c)
		}
	}
	return out
}

// maintenanceCaps is vfhe::maintenance_key_caps for this process: the published
// ladder, else one blueprint at the top of the declared chain.
func (vm *VM) maintenanceCaps() []uint32 {
	if vm.maintCaps == nil {
		vm.maintCaps = maintenanceCapsFromEnv()
		if len(vm.maintCaps) == 0 {
			ub := 0
			if c, err := loadCatalog(); err == nil {
				ub = c.Active.LevelUpperBound
			} else {
				fmt.Fprintln(os.Stderr, "[expect] blueprint ladder:", err)
			}
			vm.maintCaps = []uint32{uint32(ub) + 1}
		}
	}
	return vm.maintCaps
}

// maintenanceCapFor mirrors vfhe::maintenance_cap_for: the smallest cap covering
// `modCount`, or modCount itself when it runs off the top of the ladder (matching
// the prover's `Lq_pad = max(Lq_bp, Lq)` guard, which grows the board rather than
// truncating digits it must bind).
func maintenanceCapFor(modCount uint32, caps []uint32) uint32 {
	for _, c := range caps {
		if modCount <= c {
			return c
		}
	}
	return modCount
}

// limbOfTopologyKey reads the "_LIMB_<n>_" token. For a Q factor that is the RNS
// factor index; for the special-prime mark it is mod_count by construction.
func limbOfTopologyKey(key string) (int, bool) {
	i := strings.Index(key, "_LIMB_")
	if i < 0 {
		return 0, false
	}
	j := i + len("_LIMB_")
	k := j
	for k < len(key) && key[k] >= '0' && key[k] <= '9' {
		k++
	}
	if k == j {
		return 0, false
	}
	v, err := strconv.Atoi(key[j:k])
	return v, err == nil
}

// crsIDForKeySwitch mirrors vfhe::crs_id_from_topology_key (CrsPlan.h) for the
// relin/rotate family -- the ONE derivation the prover itself runs to set
// g_current_crs_id, which is what the board embeds in its evk port name.
//
// Only the key-switch family is handled: nothing else has a Global evk port, and
// half a derivation is worse than none (it would mint plausible net names for ops
// whose ports are spelled some other way).
func crsIDForKeySwitch(key string, modCount uint32, caps []uint32) string {
	var kind string
	switch {
	case strings.HasPrefix(key, "RELIN_"):
		kind = "relin"
	case strings.HasPrefix(key, "ROTATE_"):
		kind = "rotate"
	default:
		return ""
	}
	slot := slotIdOf(key)
	if slot == "" {
		return ""
	}
	id := kind + "__" + slot
	// The blueprint bucket enters the id only when there is more than one rung: a
	// one-rung ladder carries no information, and omitting it keeps a pre-bucketing
	// CRS cache byte-valid (crs_blueprint_cap).
	if len(caps) > 1 {
		id += "__B" + strconv.FormatUint(uint64(maintenanceCapFor(modCount, caps)), 10)
	}
	// rotate's offset is a baked determinant of the output automorphism, carried in
	// the key as "ROTATE_OFF<token>_LIMB_...". Lifting the token verbatim is exactly
	// crs_rotate_variant_from_topology_key, whose parse-then-reformat round-trips it.
	if kind == "rotate" {
		if i := strings.Index(key, "OFF"); i >= 0 {
			tok := key[i+3:]
			if j := strings.IndexByte(tok, '_'); j >= 0 {
				tok = tok[:j]
			}
			if tok != "" {
				id += "__off" + tok
			}
		}
	}
	return id + "__g" + strconv.Itoa(crsGadgetVersion)
}

// gadgetForKeySwitch returns the key the board key-switches under: the
// relinearization key, or the Galois key for this rotation's offset.
func (vm *VM) gadgetForKeySwitch(key string) ([][]rlwe.VectorQP, bool) {
	if strings.HasPrefix(key, "RELIN_") {
		if vm.rlk == nil {
			return nil, false
		}
		return vm.rlk.Value, true
	}
	if !strings.HasPrefix(key, "ROTATE_") || vm.evkSet == nil {
		return nil, false
	}
	i := strings.Index(key, "OFF")
	if i < 0 {
		return nil, false
	}
	tok := key[i+3:]
	if j := strings.IndexByte(tok, '_'); j >= 0 {
		tok = tok[:j]
	}
	neg := strings.HasPrefix(tok, "m")
	off, err := strconv.Atoi(strings.TrimPrefix(tok, "m"))
	if err != nil {
		return nil, false
	}
	if neg {
		off = -off
	}
	gk, err := vm.evkSet.GetGaloisKey(vm.params.GaloisElementForRotation(off))
	if err != nil || gk == nil {
		fmt.Fprintf(os.Stderr, "[expect] no Galois key for offset %d (%s): %v\n",
			off, key, err)
		return nil, false
	}
	return gk.Value, true
}

// evkSliceIMForm is the de-Montgomerised residue vector the board sees for
// (digit J, component k) at RNS factor `fi` of a level-`modCount` key-switch.
// `fi == modCount` is the special prime. See the file header for the trap.
func (vm *VM) evkSliceIMForm(el [][]rlwe.VectorQP, J, k, fi, modCount int) []uint64 {
	if J >= len(el) || len(el[J]) == 0 || k >= len(el[J][0]) {
		return nil
	}
	p := el[J][0][k]
	var src []uint64
	var q, mred uint64
	if fi == modCount { // the single special prime P, factor index L
		s := vm.params.RingP().SubRings[0]
		if len(p.P.Coeffs) == 0 {
			return nil
		}
		src, q, mred = p.P.Coeffs[0], s.Modulus, s.MRedConstant
	} else {
		if fi >= len(p.Q.Coeffs) || fi >= len(vm.params.RingQ().SubRings) {
			return nil
		}
		s := vm.params.RingQ().SubRings[fi]
		src, q, mred = p.Q.Coeffs[fi], s.Modulus, s.MRedConstant
	}
	out := make([]uint64, len(src))
	for x := range src {
		out[x] = ring.IMForm(src[x], q, mred)
	}
	return out
}

// expectKeySwitchEvk records the evaluation-key expectations of ONE key-switch
// factor proof: the board proved at `key` (already rebound to the runtime prime),
// dispatched at limb `li`, over a ciphertext with `modCount` RNS limbs.
//
// Digits run to the BLUEPRINT cap, not to modCount. A bucketed board is built at
// Lq_bp >= Lq and zero-fills digits [Lq..Lq_bp) (LatticeZKSink), so those ports
// exist in the statement and are observed -- as a SEPARATE net, since the same
// (key, digit) is real key material at one level and padding at another and both
// landing on one net would be a conflict on a completely honest run
// (ChainVerifier::evk_pad_split). Padding must still BE zero, so it is pinned to
// the digest of the all-zero stream rather than left out.
func (vm *VM) expectKeySwitchEvk(e traceEntry, key string, li, modCount int, isP bool) {
	if !vm.exp.want() {
		return
	}
	el, ok := vm.gadgetForKeySwitch(key)
	if !ok {
		return
	}
	caps := vm.maintenanceCaps()
	crsID := crsIDForKeySwitch(key, uint32(modCount), caps)
	if crsID == "" {
		return
	}
	vm.checkCrsID(crsID, e, key)

	// The net's limb is the FACTOR index the board proves over, which is what
	// record_proof writes into the artifact: `li` for a Q factor, and mod_count
	// for the special prime (prove_relin is called with factor_index = mod_count).
	// The P mark's own "_LIMB_" token already carries that number; disagreeing with
	// it means the mark and the dispatch describe different boards.
	netLimb := li
	if isP {
		netLimb = modCount
	}
	if tokLimb, ok := limbOfTopologyKey(key); ok && tokLimb != netLimb {
		fmt.Fprintf(os.Stderr,
			"[expect] %s: mark says limb %d, the board proves factor %d; skipping "+
				"its evk nets rather than pinning a name no proof presents\n",
			key, tokLimb, netLimb)
		return
	}

	N := 1 << vm.logN
	zero := digestOf(pairsOf(nil, N))
	LqBp := int(maintenanceCapFor(uint32(modCount), caps))
	if LqBp < modCount {
		LqBp = modCount
	}
	for J := 0; J < LqBp; J++ {
		for k := 0; k < ksCtOut; k++ {
			net := evkNetName(crsID, J, k, netLimb, modCount)
			if J >= modCount {
				vm.exp.add(net, zero)
				continue
			}
			s := vm.evkSliceIMForm(el, J, k, netLimb, modCount)
			if s == nil {
				fmt.Fprintf(os.Stderr,
					"[expect] %s: no key slice for digit %d component %d at factor %d\n",
					key, J, k, netLimb)
				continue
			}
			vm.exp.add(net, digestOf(pairsOf(s, N)))
		}
	}
}

// evkNetName is the net ChainVerifier resolves the port `evk[<crs_id>].<J>.<k>` of
// a PortClass::Global observation to: net_of's "g:" + port + "@" + limb, after
// evk_pad_split has rerouted digits at or above mod_count to their own `evkpad`
// net. Both halves live in ChainVerifier.h; this is their Go mirror, and the two
// must agree character for character or a record lands as [UNKNOWN] while the
// endpoint it was meant for lands as [UNPINNED].
func evkNetName(crsID string, J, k, limb, modCount int) string {
	port := "evk"
	if J >= modCount {
		port = "evkpad"
	}
	return fmt.Sprintf("g:%s[%s].%d.%d@%d", port, crsID, J, k, limb)
}

// checkCrsID compares the id this file derives against the one the COMPILER stamped
// on the mark (SidecarPlan's mnt_crs_id). They are two independent spellings of
// vfhe::make_crs_id, and the net name embeds it -- so a disagreement means every
// record for that key names a net no proof presents, which surfaces at verify time
// as [UNKNOWN] plus [UNPINNED] rather than as the drift it is. Reported once per
// distinct pair; a run-time prime rebinding (remapTopologyKey) is a legitimate
// reason for one, which is why it is a warning and not a refusal.
func (vm *VM) checkCrsID(derived string, e traceEntry, key string) {
	if e.MaintCrsID == "" || e.MaintCrsID == derived {
		return
	}
	if vm.crsIDWarned == nil {
		vm.crsIDWarned = map[string]bool{}
	}
	k := derived + "|" + e.MaintCrsID
	if vm.crsIDWarned[k] {
		return
	}
	vm.crsIDWarned[k] = true
	fmt.Fprintf(os.Stderr,
		"[expect] crs_id for %s: derived %q, compiler stamped %q -- the evk nets "+
			"are named after the derived one (which is what the prover sets)\n",
		key, derived, e.MaintCrsID)
}
