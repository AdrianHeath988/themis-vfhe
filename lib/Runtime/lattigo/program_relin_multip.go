package main

// PROGRAM relinearization under nP >= 2 special primes.
//
// The single-P relin board (relin_trace.go, prove_relin) models a key-switch whose
// decomposition has one digit per Q prime; with nP >= 2 the engine decomposes into
// d = ceil(L/nP) prime GROUPS and divides by P = prod P_v, which that board cannot
// express -- so the program's relins used to be skipped outright ("relin trace
// skipped: requires one special prime") and every one of them was a planned proof
// that never arrived.
//
// The bootstrap already proves exactly this key-switch shape (its EvalMod relin,
// flushRelinMultiP) as the SPLIT family: one MPKSD digit board per (digit, factor),
// one MPKSC combine board per (component, factor), the X<P closer MPRANGEX and one
// MPRANGED per digit. This file drives the SAME boards for a program relin:
//
//   - the COMPILER plans them (MarkVFHETraces emitMultiPRelin, --vfhe-p-count >= 2),
//     at the multiply's op index, with the "_T1" token: the boards read the
//     multiply's own tensor (`t.0/t.1` into the combine, `t.2` into the diagonal
//     digit board), as the fused single-P board does, instead of operand edges;
//   - this runtime captures the key-switch with the fork's RelinearizeMultiPTraced
//     into the self-describing buffer the bootstrap dumps
//     ([N, L, nP, d, Q[L], P[nP]] + layout_relin_multip + F primes + identity idx),
//     and dispatches one proof per (board kind, digit/component) line with the
//     sidecar's own topology keys (rebound to the runtime primes);
//   - the client's evaluation-key slices are pinned from vm.rlk (never the trace),
//     under the net names the digit boards present: g:evk[<topo>].d<di>.<k>@<fi>.

import (
	"encoding/binary"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// isMultiPRelinKind: the sidecar op kinds a multi-P program relin is planned as.
func isMultiPRelinKind(kind string) bool {
	switch kind {
	case "mpks_digit", "mpks_combine", "mpks_range_x", "mpks_range_d":
		return true
	}
	return false
}

// mpTopoInt reads the integer after "_<c>" in a topology key's shape head (before
// _LIMB_), or -1.
func mpTopoInt(key string, c byte) int {
	head := key
	if i := strings.Index(key, "_LIMB_"); i >= 0 {
		head = key[:i]
	}
	for _, f := range strings.Split(head, "_") {
		if len(f) < 2 || f[0] != c {
			continue
		}
		if v, err := strconv.Atoi(f[1:]); err == nil {
			return v
		}
	}
	return -1
}

// captureRelinMultiP runs the instrumented multi-P relinearization of the size-3
// product and returns the relinearized ciphertext and the self-describing buffer.
func (vm *VM) captureRelinMultiP(prod *rlwe.Ciphertext) (out *rlwe.Ciphertext, buf []byte,
	L, nP, d int, ok bool) {
	if len(prod.Value) != 3 {
		return nil, nil, 0, 0, 0, false
	}
	N := 1 << vm.logN
	L = prod.Level() + 1
	nP = len(vm.params.P())
	if nP < 2 {
		return nil, nil, 0, 0, 0, false
	}
	d = vm.params.BaseRNSDecompositionVectorSize(L-1, nP-1)
	F := L + nP
	g := layoutRelinMultiP(N, L, nP, d)
	hdrLen := (4 + F) * 8
	buf = make([]byte, hdrLen+g.relinBytes+F*8+N*8)
	put := func(off int, v uint64) { binary.LittleEndian.PutUint64(buf[off:], v) }
	Q, P := vm.params.Q(), vm.params.P()
	put(0, uint64(N))
	put(8, uint64(L))
	put(16, uint64(nP))
	put(24, uint64(d))
	for i := 0; i < L; i++ {
		put((4+i)*8, Q[i])
		put(hdrLen+g.relinBytes+i*8, Q[i])
	}
	for v := 0; v < nP; v++ {
		put((4+L+v)*8, P[v])
		put(hdrLen+g.relinBytes+(L+v)*8, P[v])
	}
	for j := 0; j < N; j++ { // a relin does not permute: identity index
		put(hdrLen+g.relinBytes+F*8+j*8, uint64(j))
	}
	sink := &relinMultiPSink{buf: buf, base: hdrLen, N: N, stages: g.stages, g: g}
	out = ckks.NewCiphertext(vm.params, 1, prod.Level())
	gotL, gotNP, gotD, err := vm.eval.RelinearizeMultiPTraced(prod, out, sink)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P relin trace: %v\n", err)
		return nil, nil, 0, 0, 0, false
	}
	if gotL != L || gotNP != nP || gotD != d {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P relin trace: engine shape "+
			"(L=%d nP=%d d=%d) != planned (L=%d nP=%d d=%d)\n", gotL, gotNP, gotD, L, nP, d)
		return nil, nil, 0, 0, 0, false
	}
	return out, buf, L, nP, d, true
}

// relinMultiPProgram relinearizes `prod` through the traced multi-P key-switch and
// dispatches the sidecar's split boards for it. Returns nil when it could not
// trace (the caller then relinearizes untraced and the planned boards go MISSING).
func (vm *VM) relinMultiPProgram(prod *rlwe.Ciphertext, entries []traceEntry) *rlwe.Ciphertext {
	out, buf, L, nP, d, ok := vm.captureRelinMultiP(prod)
	if !ok {
		return nil
	}
	N := 1 << vm.logN
	F := L + nP
	hdrLen := (4 + F) * 8

	// The same internal-consistency check the bootstrap's relins get (identity
	// index => result == c_in + ks), against THIS chain's constants.
	saved := vm.lastSelfCheckOK
	vm.selfCheckRotateMultiPRC(buf[hdrLen:], L, nP, d, vm.relinConstsMultiP(L, nP))
	if !vm.lastSelfCheckOK {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P program relin op=%d: self-check "+
			"FAILED (L=%d nP=%d d=%d)\n", vm.opIndex, L, nP, d)
	}
	vm.lastSelfCheckOK = saved

	vm.ensurePrimeToSlot()
	Q, P := vm.params.Q(), vm.params.P()
	primeOfFactor := func(fi int) uint64 {
		if fi < L {
			return Q[fi]
		}
		if fi-L < nP {
			return P[fi-L]
		}
		return 0
	}

	type lineKey struct {
		kind string
		aux  int
	}
	lines := map[lineKey][]string{}
	var order []lineKey
	bad := 0
	for _, e := range entries {
		if !isMultiPRelinKind(e.OpKind) {
			continue
		}
		key := e.TopologyKey
		// The plan's shape must be the one the engine ran. A mismatch means the
		// compiler's limb/prime model and the runtime disagree; proving anyway
		// would file boards under keys the plan does not name.
		if mpTopoInt(key, 'L') != L || mpTopoInt(key, 'P') != nP || mpTopoInt(key, 'D') != d {
			fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P program relin op=%d: planned "+
				"%s but the engine ran L=%d nP=%d d=%d -- not dispatched\n",
				e.OpIndex, key, L, nP, d)
			bad++
			continue
		}
		fi := int(e.LimbIndex)
		var aux int
		switch e.OpKind {
		case "mpks_digit":
			aux = mpTopoInt(key, 'I')
		case "mpks_combine":
			aux = mpTopoInt(key, 'K')
		case "mpks_range_x":
			aux, fi = 0, 0
		case "mpks_range_d":
			aux, fi = mpTopoInt(key, 'I'), 0
		}
		if aux < 0 || fi >= F {
			bad++
			continue
		}
		// Rebind to the runtime prime of this factor (the range closers live in
		// q0's field). A slot the plan names differently is reported: the verifier
		// will see the rebound key and refuse it as relabelled, which is right.
		prime := primeOfFactor(fi)
		if slot, ok := vm.primeToSlot[prime]; ok {
			if slotIdOf(key) != slot {
				fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P program relin op=%d: "+
					"plan names %s for factor %d, runtime prime is %s\n",
					e.OpIndex, key, fi, slot)
				key = remapTopologyKey(key, slot)
			}
		} else {
			bad++
			continue
		}
		lk := lineKey{e.OpKind, aux}
		if _, seen := lines[lk]; !seen {
			order = append(order, lk)
		}
		lines[lk] = append(lines[lk], strconv.Itoa(fi), key)
		if e.OpKind == "mpks_digit" {
			vm.expectMultiPEvk(key, aux, fi, L, N)
		}
	}
	if bad > 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] multi-P program relin op=%d: %d planned "+
			"board(s) not dispatched\n", vm.opIndex, bad)
	}
	sort.SliceStable(order, func(i, j int) bool {
		if order[i].kind != order[j].kind {
			return order[i].kind < order[j].kind
		}
		return order[i].aux < order[j].aux
	})
	if os.Getenv("HECATE_VFHE_SINK") != "lattice" || os.Getenv("HECATE_VFHE_BOOTSTRAP_ONLY") == "1" {
		return out
	}
	for _, lk := range order {
		tf, err := os.CreateTemp("", "vfhe_mprelin_*.bin")
		if err != nil {
			chk(err, "prove multi-P relin: temp file")
			continue
		}
		if _, err := tf.Write(buf); err != nil {
			chk(err, "prove multi-P relin: write trace")
			tf.Close()
			os.Remove(tf.Name())
			continue
		}
		tf.Close()
		args := []string{"lattigo", tf.Name(), strconv.Itoa(len(buf)), strconv.Itoa(F),
			strconv.Itoa(lk.aux)}
		args = append(args, lines[lk]...)
		vm.dispatchProof(opJob{file: tf.Name(), args: args, kind: "relin", op: int(vm.opIndex)})
	}
	return out
}

// expectMultiPEvk pins one digit board's evaluation-key slices -- the Global nets
// `g:evk[<topo>].d<di>.<k>@<fi>` its ports resolve to -- from the CLIENT's
// relinearization key. Slice layout is the fork's GadgetProductMultiPTraced emitEvk:
// el[di][0][k].Q.Coeffs[fi] on a Q factor, .P.Coeffs[fi-L] on special prime fi-L,
// each converted out of Montgomery form (ring.IMForm), which is what the board reads.
func (vm *VM) expectMultiPEvk(topo string, di, fi, L, N int) {
	if !vm.exp.want() || vm.rlk == nil {
		return
	}
	el := vm.rlk.Value
	if di >= len(el) || len(el[di]) == 0 {
		fmt.Fprintf(os.Stderr, "[expect] %s: relinearization key has no digit %d\n", topo, di)
		return
	}
	for k := 0; k < ksCtOut && k < len(el[di][0]); k++ {
		p := el[di][0][k]
		var src []uint64
		var q, mred uint64
		if fi < L {
			if fi >= len(p.Q.Coeffs) {
				continue
			}
			s := vm.params.RingQ().SubRings[fi]
			src, q, mred = p.Q.Coeffs[fi], s.Modulus, s.MRedConstant
		} else {
			v := fi - L
			if v >= len(p.P.Coeffs) {
				continue
			}
			s := vm.params.RingP().SubRings[v]
			src, q, mred = p.P.Coeffs[v], s.Modulus, s.MRedConstant
		}
		sl := make([]uint64, len(src))
		for x := range src {
			sl[x] = ring.IMForm(src[x], q, mred)
		}
		vm.exp.add(fmt.Sprintf("g:evk[%s].d%d.%d@%d", topo, di, k, fi), digestOf(pairsOf(sl, N)))
	}
}
