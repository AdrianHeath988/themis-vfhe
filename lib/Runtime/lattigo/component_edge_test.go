package main

// The component-carrying edge, end to end on the Go side: a key-switch's operand is
// ONE component of its producer, and the plan has to say WHICH.
//
// This is the discovery half of the fix for the multi-P key-switch's unbound digits.
// The board publishes the diagonal digit's NTT form as `in1.0`; that port resolves
// through the declared edge, and the edge is the only place the producer's component
// can live -- the port map is per key and one key serves dispatches whose producers
// differ. So the thing worth testing is that resolution finds the RIGHT component,
// and that it survives the file format.

import (
	"bufio"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A prime big enough that distinct small values stay distinct mod q0.
const ceQ0 = uint64(1 << 40)

func ceSink(t *testing.T, dir string) *modupSink {
	t.Helper()
	s := newModupSink()
	s.edgesPath = filepath.Join(dir, "edges")
	return s
}

// fill writes a region slice whose values are a function of `tag`, so two slices
// are equal iff their tags are.
func ceFill(s *modupSink, key string, n int, tag uint64) []uint64 {
	v := make([]uint64, n)
	for i := range v {
		v[i] = (tag*1_000_003 + uint64(i)*7919) % ceQ0
	}
	s.m[key] = v
	return v
}

func TestComponentEdgeResolvesToTheRightComponent(t *testing.T) {
	const N, L, nP, d = 8, 4, 2, 2
	last := bits.TrailingZeros(uint(N)) - 1
	dir := t.TempDir()
	s := ceSink(t, dir)

	// A producer whose result has two components. Component 1 is the polynomial the
	// key-switch will decompose -- the shape a rotation has (it switches c1) and the
	// one component-0-only matching cannot express.
	ceFill(s, msKey("prod_r", 0), N, 100)       // comp 0, limb 0
	c1 := ceFill(s, msKey("prod_r", L), N, 200) // comp 1, limb 0
	s.edgeProduce(ceQ0, 3, edgeRef{region: "prod_r", ctSize: 2, stride: L})

	// The consumer: at factor 0 the base extension is the identity, so the last NTT
	// stage of digit 0 IS that component. Same value, different region.
	s.m[stageKey("ks_modup_ntt", 0, last)] = append([]uint64{}, c1...)
	s.edgeConsumeSwitched("ks_", 9, N, L, nP, d, ceQ0)

	s.resolvePlanEdges()

	var got *planEdge
	for i := range s.planEdges {
		if s.planEdges[i].consumer == bootstrapSubOp(9) {
			got = &s.planEdges[i]
		}
	}
	if got == nil {
		t.Fatalf("the switched polynomial declared no edge; planEdges=%+v", s.planEdges)
	}
	if got.producer != bootstrapSubOp(3) {
		t.Errorf("producer = %d, want %d", got.producer, bootstrapSubOp(3))
	}
	if got.producerComponent != 1 {
		t.Errorf("producerComponent = %d, want 1 (the component it actually read)",
			got.producerComponent)
	}
	// Slot 1: slot 0 is the additive input (c_in), a different value.
	if got.operand != 2 {
		t.Errorf("operand = %d, want 2 (board slot 1 -> MLIR operand 2)", got.operand)
	}
}

// Every discovered hand-off is PER COMPONENT: each consumer component binds to the
// producer component that holds its value, and a consumer component with no
// captured value (absent) is a structural zero -- pinned, never bound.
func TestEdgesArePerComponent(t *testing.T) {
	const L = 4
	dir := t.TempDir()
	s := ceSink(t, dir)
	s.exp.path = filepath.Join(dir, "expect")
	s.vm = &VM{logN: 3}
	v0 := ceFill(s, msKey("prod_r", 0), 8, 100)
	v1 := ceFill(s, msKey("prod_r", L), 8, 200)
	s.edgeProduce(ceQ0, 3, edgeRef{region: "prod_r", ctSize: 2, stride: L})
	// Consumer A reads the whole value.
	s.m[msKey("cons_a", 0)] = append([]uint64{}, v0...)
	s.m[msKey("cons_a", L)] = append([]uint64{}, v1...)
	s.edgeConsume(ceQ0, 9, 0, L, edgeRef{region: "cons_a", ctSize: 2, stride: L})
	// Consumer B's second component was never captured: a structural zero.
	s.m[msKey("cons_b", 0)] = append([]uint64{}, v0...)
	s.edgeConsume(ceQ0, 10, 0, L, edgeRef{region: "cons_b", ctSize: 2, stride: L})
	s.resolvePlanEdges()

	got := map[[3]int]planEdge{}
	for _, e := range s.planEdges {
		got[[3]int{e.consumer, e.operand, e.consumerComponent}] = e
	}
	for c := 0; c < 2; c++ {
		e, ok := got[[3]int{bootstrapSubOp(9), 1, c}]
		if !ok || e.producer != bootstrapSubOp(3) || e.producerComponent != c {
			t.Errorf("consumer A comp %d: want producer comp %d, got %+v (ok=%v)", c, c, e, ok)
		}
	}
	if e, ok := got[[3]int{bootstrapSubOp(10), 1, 0}]; !ok || e.producerComponent != 0 {
		t.Errorf("consumer B comp 0 unbound: %+v", s.planEdges)
	}
	if _, ok := got[[3]int{bootstrapSubOp(10), 1, 1}]; ok {
		t.Errorf("consumer B's absent comp 1 was BOUND to a producer; it must be pinned")
	}
	s.flushZeroPins()
	pinned := map[string]bool{}
	for _, r := range s.exp.recs {
		pinned[r.net] = true
	}
	for l := 0; l < L; l++ {
		n := fmt.Sprintf("x%d:0.1@%d", bootstrapSubOp(10), l)
		if !pinned[n] {
			t.Errorf("structural zero %s not pinned (have %d records)", n, len(s.exp.recs))
		}
	}
}

// The value has to survive the .edges file, which is where the C++ side reads it.
func TestPlanEdgesFileCarriesTheComponent(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "edges")
	edges := []planEdge{
		{producer: 1, consumer: 2, operand: 1, limbs: 4, producerComponent: -1,
			consumerComponent: -1},
		{producer: 1, consumer: 5, operand: 2, limbs: 4, producerComponent: 2,
			consumerComponent: 0, role: "t"},
		{producer: 3, consumer: 6, operand: 1, limbs: 8, producerComponent: 1,
			consumerComponent: 1, role: "qp"},
	}
	if _, err := writePlanEdges(path, edges, nil); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if len(lines) != 3 {
		t.Fatalf("want 3 lines, got %v", lines)
	}
	// Seven fields: producer component, consumer component, producer port family
	// ("-" = out). merge_bootstrap_edges reads the optional tail; a reader that stops
	// at four sees the plan it always saw.
	for i, want := range []string{"1 2 1 4 -1 -1 -", "1 5 2 4 2 0 t", "3 6 1 8 1 1 qp"} {
		if lines[i] != want {
			t.Errorf("line %d = %q, want %q", i, lines[i], want)
		}
		if n := len(strings.Fields(lines[i])); n != 7 {
			t.Errorf("line %d has %d fields, want 7", i, n)
		}
	}
}
