package main

// Parsers for the three on-disk artifacts the runtime consumes — all FROZEN
// formats shared with the SEAL backend:
//   * the .hevm bytecode (HEVMHeader + ConfigBody + metadata arrays + ops),
//   * the .cst constants (zlib-compressed array-of-doubles, hecate::ConstData),
//   * the .hevm.sidecar.json trace plan (vfhe::SidecarPlan).

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
)

// Mirrors HEVMOperation (include/hecate/Support/HEVMHeader.h): 4x uint16 = 8 bytes.
type hevmOp struct {
	Opcode uint16
	Dst    uint16
	Lhs    uint16
	Rhs    uint16
}

type bytecode struct {
	argLen, resLen uint64

	configBodyLength uint64
	numOperations    uint64
	numLoops         uint64
	numCtxtBuffer    uint64
	numPtxtBuffer    uint64
	numIntBuffer     uint64
	initLevel        uint64

	argScale, argLevel       []uint64
	resScale, resLevel, resDst []uint64

	ops []hevmOp
}

func parseHEVM(path string) (*bytecode, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open hevm %s: %w", path, err)
	}
	defer f.Close()
	r := bufioReader(f)

	bc := &bytecode{}
	// HEVMHeader: magic(u32), hevm_header_size(u32), config_header{arg_length(u64), res_length(u64)}.
	var magic, headerSize uint32
	rd(r, &magic)
	rd(r, &headerSize)
	rd(r, &bc.argLen)
	rd(r, &bc.resLen)
	// ConfigBody: 7 x u64.
	rd(r, &bc.configBodyLength)
	rd(r, &bc.numOperations)
	rd(r, &bc.numLoops)
	rd(r, &bc.numCtxtBuffer)
	rd(r, &bc.numPtxtBuffer)
	rd(r, &bc.numIntBuffer)
	rd(r, &bc.initLevel)
	// Metadata arrays.
	bc.argScale = readU64Slice(r, bc.argLen)
	bc.argLevel = readU64Slice(r, bc.argLen)
	bc.resScale = readU64Slice(r, bc.resLen)
	bc.resLevel = readU64Slice(r, bc.resLen)
	bc.resDst = readU64Slice(r, bc.resLen)
	// Operations.
	bc.ops = make([]hevmOp, bc.numOperations)
	if err := binary.Read(r, binary.LittleEndian, &bc.ops); err != nil {
		return nil, fmt.Errorf("reading %d ops: %w", bc.numOperations, err)
	}
	if bc.numLoops != 0 {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] warning: %d loop ops present; loops not supported yet\n", bc.numLoops)
	}
	return bc, nil
}

// hecate::ConstData::load — outer: rawSize(u64) compSize(u64) then zlib bytes;
// inner (decompressed): startIndex(i64) arrayCount(i64) then per array
// innerSize(i64) + innerSize*float64 (innerSize<0 => empty).
func parseConstData(path string) ([][]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		// Missing constants are allowed (circuits with no plaintext constants).
		return nil, nil
	}
	defer f.Close()
	var rawSize, compSize uint64
	if err := binary.Read(f, binary.LittleEndian, &rawSize); err != nil {
		return nil, nil // empty/short file: treat as no constants
	}
	binary.Read(f, binary.LittleEndian, &compSize)
	comp := make([]byte, compSize)
	if _, err := io.ReadFull(f, comp); err != nil {
		return nil, fmt.Errorf("reading compressed const data: %w", err)
	}
	zr, err := zlib.NewReader(bytes.NewReader(comp))
	if err != nil {
		return nil, fmt.Errorf("zlib reader: %w", err)
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		return nil, fmt.Errorf("zlib decompress: %w", err)
	}
	rr := bytes.NewReader(raw)
	var startIndex, arrayCount int64
	binary.Read(rr, binary.LittleEndian, &startIndex)
	binary.Read(rr, binary.LittleEndian, &arrayCount)
	arrays := make([][]float64, startIndex+arrayCount)
	for i := int64(0); i < arrayCount; i++ {
		var innerSize int64
		binary.Read(rr, binary.LittleEndian, &innerSize)
		idx := startIndex + i
		if innerSize < 0 {
			arrays[idx] = []float64{}
			continue
		}
		vals := make([]float64, innerSize)
		if err := binary.Read(rr, binary.LittleEndian, &vals); err != nil {
			return nil, fmt.Errorf("reading const array %d: %w", i, err)
		}
		arrays[idx] = vals
	}
	return arrays, nil
}

// vfhe::TraceEntry / SidecarPlan JSON.
type traceEntry struct {
	OpIndex          uint32 `json:"op_index"`
	LimbIndex        uint32 `json:"limb_index"`
	OpKind           string `json:"op_kind"`
	TopologyKey      string `json:"topology_key"`
	TraceBufferBytes uint64 `json:"trace_buffer_bytes"`
	// Region-builder assignment (BuildVFHERegions). RegionCrsID == "" => not in a
	// region (proved per-op). Otherwise this op is a member of region instance
	// RegionID; the runtime accumulates all members then fires ONE region proof.
	//
	// RegionMemberIdx is the ABSOLUTE position on the CRS board, which is not the
	// same as the position within the region once shapes are GROUPED (below).
	// RegionMemberCnt counts the REAL members of this instance -- what the
	// accumulator waits for -- never the board length.
	RegionCrsID     string `json:"rgn_crs_id"`
	RegionID        int64  `json:"rgn_id"`
	RegionMemberIdx int32  `json:"rgn_mi"`
	RegionMemberCnt int32  `json:"rgn_mc"`
	// Intra-region wire map for this member's ct operands, dot-separated per slot
	// ("x" = external, else the producing member's board position). Empty = all
	// external. Appended to the member's kind token in the REGION topology key so
	// the prover builds the same aliased board the compiler hashed into the crs_id.
	RegionMemberSrc string `json:"rgn_src"`
	// SHAPE GROUPING. Several distinct region shapes may share ONE concatenated
	// board, each occupying a contiguous segment; an instance fills its own segment
	// and the prover zero-fills the rest.
	//
	// RegionGroupSpec is the WHOLE board dash-joined -- byte-for-byte the topology
	// key's _K_ token, and what the crs_id hashes. It has to be carried because the
	// traces accumulated here cover ONE segment, so the board cannot be rebuilt
	// from them. RegionBoardMembers is its length and RegionSegOffset is where this
	// instance starts.
	//
	// Ungrouped (and any pre-grouping sidecar): GroupSpec is this region's own token
	// list or "", BoardMembers == RegionMemberCnt, SegOffset == 0.
	RegionGroupSpec    string `json:"rgn_gspec"`
	RegionBoardMembers int32  `json:"rgn_bm"`
	RegionSegOffset    int32  `json:"rgn_off"`
	// Key-switch blueprint-bucket assignment (AssignMaintenanceKeys). MaintCap is
	// the decomposition length the board is built at, MaintCrsID the key it
	// resolves to. Both are the COMPILER's prediction from the op's ciphertext
	// type; the runtime knows the real mod_count, so they are read only as a
	// cross-check on the crs_id evk_expect.go derives, never as its source.
	MaintCap   uint32 `json:"mnt_cap"`
	MaintCrsID string `json:"mnt_crs_id"`
}

// vfhe::ChainEdge: one declared op-to-op hand-off. The verifier resolves a board's
// `in<k>` port to the producing op's net through exactly this list
// (ChainVerifier::producer_of_), so an operand it does NOT cover is a program
// INPUT and a result it never names as a producer is a program OUTPUT -- which is
// how endpoint_expect.go decides what the client has to pin.
type chainEdge struct {
	ProducerOp      uint32 `json:"producer_op_index"`
	ConsumerOp      uint32 `json:"consumer_op_index"`
	ConsumerOperand uint32 `json:"consumer_operand"`
	LimbCount       uint32 `json:"limb_count"`
}

func parseSidecar(path string) (map[uint32][]traceEntry, []chainEdge) {
	m := map[uint32][]traceEntry{}
	b, err := os.ReadFile(path)
	if err != nil {
		return m, nil // no sidecar => nothing marked for tracing
	}
	var s struct {
		Entries    []traceEntry `json:"entries"`
		ChainEdges []chainEdge  `json:"chain_edges"`
	}
	if err := json.Unmarshal(b, &s); err != nil {
		fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] warning: bad sidecar %s: %v\n", path, err)
		return m, nil
	}
	for _, e := range s.Entries {
		m[e.OpIndex] = append(m[e.OpIndex], e)
	}
	return m, s.ChainEdges
}

// ---- small binary helpers ----

func bufioReader(f *os.File) io.Reader { return f }

func rd(r io.Reader, v any) {
	binary.Read(r, binary.LittleEndian, v)
}

func readU64Slice(r io.Reader, n uint64) []uint64 {
	s := make([]uint64, n)
	if n > 0 {
		binary.Read(r, binary.LittleEndian, &s)
	}
	return s
}
