package main

import (
	"fmt"
	"math"
	"os"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// EXACT-SCALE PLAINTEXT ENCODING.
//
// The compiler (HECATE) keeps scales as whole bits and counts every rescale as
// exactly rescaling_factor bits. The chain primes are not powers of two -- the
// active 2^14 chain spans 2^30.04..2^31.43 -- so the TRUE scale of a ciphertext
// drifts from the compiler's, and two values the compiler considers equal-scale can
// meet at an add several bits apart. Measured on ZHE: op76 adds 2^56.57 to 2^54.43.
//
// Lattigo does not refuse such an add. evaluateInPlace multiplies the smaller-scale
// operand by floor(ratio) first (x4 at op76) and labels the sum with the larger
// scale. That multiply is not an op the program asked for: the add board, which binds
// out = in0 + in1 over the operands as captured, cannot be satisfied, and the
// remaining fraction of the ratio (1.107 at op76) is silently absorbed into the sum.
//
// Scales do not depend on the data, only on the program, the encode scales and the
// chain, so every ciphertext's true scale can be computed at load. This pass does
// that and, for each ct+ct add whose operands disagree, retunes the encoding scale of
// ONE plaintext upstream of one operand -- the operand of a mulcp -- so that operand
// arrives at exactly the other's scale. The plaintext's VALUES are unchanged; only
// the scale it is encoded at moves, which is what the compiler would have chosen
// had it known the real primes. No op is added or changed, so nothing unproven is
// introduced: the mulcp board binds whatever plaintext was encoded (vm.ptBound), and
// the client-side probe runs this same pass, so the constants the verifier pins are
// derived independently of the prover.
//
// A plaintext is retuned only when every value from that mulcp to the add operand has
// exactly one consumer, so the change reaches this add and nothing else; any add it
// cannot align that way is reported, and runs as before.

// scaleVal is one ciphertext register's state in the simulation.
type scaleVal struct {
	s     rlwe.Scale
	level int
	known bool
	id    int // value id: the producing op index, or -1-k for program argument k
	adj   int // mulcp op whose plaintext scale this value is proportional to, or -1
}

const scaleAlignTol = 1e-9 // log2 difference treated as equal

// planPlainScales fills vm.ptScaleFor. Call after preprocess() has encoded the
// program's plaintexts.
func (vm *VM) planPlainScales() {
	vm.ptScaleFor = map[int]rlwe.Scale{}
	uses := vm.valueUses()
	for iter := 0; iter < 64; iter++ {
		op, how, unaligned, done := vm.alignOnce(uses)
		if done {
			for _, u := range unaligned {
				fmt.Fprintln(os.Stderr, "[scale-plan] "+u)
			}
			return
		}
		if how != "" {
			fmt.Fprintf(os.Stderr, "[scale-plan] op%d %s\n", op, how)
		}
	}
	fmt.Fprintln(os.Stderr, "[scale-plan] stopped after 64 adjustments; "+
		"remaining adds run unaligned")
}

// valueUses counts, for every ciphertext value, how many op operands read it; a
// program result counts as one more use.
func (vm *VM) valueUses() map[int]int {
	uses := map[int]int{}
	reg := map[uint16]int{}
	for k := uint64(0); k < vm.bc.argLen; k++ {
		reg[uint16(k)] = -1 - int(k)
	}
	for i, op := range vm.bc.ops {
		for _, r := range opOperandBufs(op) {
			if v, ok := reg[r]; ok {
				uses[v]++
			}
		}
		if producesCipher(op.Opcode) {
			reg[op.Dst] = i
		}
	}
	for _, r := range vm.bc.resDst {
		if v, ok := reg[uint16(r)]; ok {
			uses[v]++
		}
	}
	return uses
}

func producesCipher(opcode uint16) bool {
	switch opcode {
	case 1, 2, 3, 4, 6, 7, 8, 9, 10:
		return true
	}
	return false
}

// alignOnce simulates the program's scales under the current plaintext choices and
// fixes the first misaligned add it can. done is true when no add is left to fix.
func (vm *VM) alignOnce(uses map[int]int) (int, string, []string, bool) {
	maxLevel := vm.params.MaxLevel()
	reg := map[uint16]scaleVal{}
	for k := uint64(0); k < vm.bc.argLen; k++ {
		lvl := int(vm.bc.argLevel[k])
		if lvl > maxLevel {
			lvl = maxLevel
		}
		reg[uint16(k)] = scaleVal{s: rlwe.NewScale(math.Exp2(float64(vm.bc.argScale[k]))),
			level: lvl, known: true, id: -1 - int(k), adj: -1}
	}
	// carry passes a value's adjuster through a scale-proportional op, provided the
	// input has no other reader.
	carry := func(in scaleVal) int {
		if in.adj >= 0 && uses[in.id] == 1 {
			return in.adj
		}
		return -1
	}
	var unaligned []string
	for i, op := range vm.bc.ops {
		var out scaleVal
		a, aok := reg[op.Lhs]
		switch op.Opcode {
		case 1, 2: // rotate, negate: scale unchanged
			out = a
			out.adj = carry(a)
		case 3: // rescale: divide by the prime of the dropped level
			out = a
			if a.known && a.level > 0 {
				q := vm.params.RingQ().SubRings[a.level].Modulus
				out.s = a.s.Div(rlwe.NewScale(q))
				out.level = a.level - 1
			} else {
				out.known = false
			}
			out.adj = carry(a)
		case 4: // modswitch: drop levels, scale unchanged
			out = a
			drop := int(int16(op.Rhs))
			if drop > out.level {
				drop = out.level
			}
			if drop > 0 {
				out.level -= drop
			}
			out.adj = carry(a)
		case 7: // addcp: the constant is re-encoded at the ciphertext's scale
			out = a
			if int(op.Rhs) >= len(vm.plainSrc) || !vm.plainSrc[op.Rhs].known {
				if p := vm.plains[op.Rhs]; p != nil {
					out.s = p.Scale
				}
			}
			out.adj = carry(a)
		case 9: // mulcp
			p := vm.plains[op.Rhs]
			if !aok || p == nil {
				out.known = false
				break
			}
			ps := p.Scale
			if s, ok := vm.ptScaleFor[i]; ok {
				ps = s
			}
			out = scaleVal{s: a.s.Mul(ps), level: minInt(a.level, p.Level()), known: a.known,
				adj: -1}
			if int(op.Rhs) < len(vm.plainSrc) && vm.plainSrc[op.Rhs].known {
				out.adj = i
			}
		case 8: // mulcc
			b, bok := reg[op.Rhs]
			if !aok || !bok {
				out.known = false
				break
			}
			out = scaleVal{s: a.s.Mul(b.s), level: minInt(a.level, b.level),
				known: a.known && b.known, adj: -1}
			if a.id != b.id { // squaring would move the scale by the factor squared
				if adj := carry(a); adj >= 0 {
					out.adj = adj
				} else if adj := carry(b); adj >= 0 && adj != a.adj {
					out.adj = adj
				}
			}
		case 6: // addcc
			b, bok := reg[op.Rhs]
			if !aok || !bok || !a.known || !b.known {
				out.known = false
				break
			}
			d := a.s.Log2() - b.s.Log2()
			if math.Abs(d) > scaleAlignTol {
				// Raise the smaller operand to the larger: a plaintext encoded at a
				// larger scale loses no precision, and the sum keeps the scale
				// Lattigo would have labelled it with.
				lo, hi := b, a
				if d < 0 {
					lo, hi = a, b
				}
				for _, side := range []struct{ v, to scaleVal }{{lo, hi}, {hi, lo}} {
					if side.v.adj < 0 || uses[side.v.id] != 1 {
						continue
					}
					m := side.v.adj
					cur := vm.plains[vm.bc.ops[m].Rhs].Scale
					if s, ok := vm.ptScaleFor[m]; ok {
						cur = s
					}
					vm.ptScaleFor[m] = cur.Mul(side.to.s.Div(side.v.s))
					return i, fmt.Sprintf("add: operands 2^%.4f and 2^%.4f; mulcp op%d "+
						"plaintext re-encoded at 2^%.4f (was 2^%.4f)", a.s.Log2(), b.s.Log2(),
						m, vm.ptScaleFor[m].Log2(), cur.Log2()), nil, false
				}
				unaligned = append(unaligned, fmt.Sprintf("op%d add: operands 2^%.4f and "+
					"2^%.4f and no single-use plaintext upstream to align them -- runs "+
					"unaligned", i, a.s.Log2(), b.s.Log2()))
			}
			hi := a
			if b.s.Cmp(a.s) > 0 {
				hi = b
			}
			out = scaleVal{s: hi.s, level: minInt(a.level, b.level), known: true, adj: -1}
		case 10: // bootstrap: the refreshed scale is the bootstrapper's, not modelled
			out = scaleVal{known: false, adj: -1}
		default:
			continue
		}
		out.id = i
		reg[op.Dst] = out
	}
	return -1, "", unaligned, true
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
