package main

// cgo c-shared entry points: the extern-"C" ABI the Python ctypes loader
// (python/hecate/hecate/runner.py::set_lw_functions) expects from every
// lib<LIBRARY>_HEVM.so. Built with: go build -buildmode=c-shared.
//
// VM handles cross the boundary as runtime/cgo.Handle values carried in a
// C.uintptr_t (ctypes treats the restype/argtype c_void_p as a pointer-sized
// integer, which round-trips a uintptr cleanly on 64-bit).

/*
#include <stdint.h>
#include <stdbool.h>
*/
import "C"

import (
	"fmt"
	"os"
	"runtime/cgo"
	"unsafe"
)

func main() {}

func vmOf(p C.uintptr_t) *VM {
	return cgo.Handle(uintptr(p)).Value().(*VM)
}

func newHandle(vm *VM) C.uintptr_t {
	return C.uintptr_t(uintptr(cgo.NewHandle(vm)))
}

//export create_context
func create_context(dir *C.char) {
	if err := createContext(C.GoString(dir)); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] create_context:", err)
	}
}

// clientSetup is the CLIENT half of the split: it generates the evaluation keys this
// PROGRAM needs, publishes them into the context directory for the server to switch
// under, and writes the setup-time expectation records (evaluation-key digests and
// plaintext constants) that vfhe_verify_tool pins the proofs against.
//
// Exposed separately from create_context because it is program-aware -- which Galois
// keys exist is a property of the circuit, not of the parameters -- and separately
// from the VM entry points because it must run on the CLIENT, before the server has
// anything. See client_setup.go for why publishing keys alone is not enough.
//
// Returns 0 on success, -1 on error (diagnostics go to stderr).
//
//export clientSetup
func clientSetup(ctxDir *C.char, constant *C.char, vmfile *C.char,
	expectOut *C.char) C.int64_t {
	if err := runClientSetup(C.GoString(ctxDir), C.GoString(constant),
		C.GoString(vmfile), C.GoString(expectOut)); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] clientSetup:", err)
		return -1
	}
	return 0
}

// clientPinIO is the post-run half: it pins the program's own boundary -- the
// ciphertexts this VM encrypted and the ones it holds as results -- onto the records
// clientSetup already wrote, producing one complete manifest.
//
// Takes a VM handle because, unlike the setup pass, it is about THIS client's data:
// the values live in the caller's ciphertext registers.
//
// Returns 0 on success, -1 on error.
//
//export clientPinIO
func clientPinIO(vm C.uintptr_t, expectOut *C.char) C.int64_t {
	if err := vmOf(vm).clientPinIO(C.GoString(expectOut)); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] clientPinIO:", err)
		return -1
	}
	return 0
}

//export initFullVM
func initFullVM(dir *C.char, N C.int64_t, L C.int64_t, gpu C.bool) C.uintptr_t {
	return initVM(dir, "full")
}

//export initClientVM
func initClientVM(dir *C.char, N C.int64_t, L C.int64_t, gpu C.bool) C.uintptr_t {
	return initVM(dir, "client")
}

//export initServerVM
func initServerVM(dir *C.char, N C.int64_t, L C.int64_t, gpu C.bool) C.uintptr_t {
	return initVM(dir, "server")
}

func initVM(dir *C.char, option string) C.uintptr_t {
	vm, err := newVM(C.GoString(dir), option)
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] init:", err)
		return 0
	}
	return newHandle(vm)
}

//export load
func load(vm C.uintptr_t, constant *C.char, vmfile *C.char) {
	v := vmOf(vm)
	if err := v.loadHEVM(C.GoString(constant), C.GoString(vmfile)); err != nil {
		// A VM whose load failed has no evaluator; returning would only move the
		// failure to the first op, as a nil dereference that names nothing.
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] load:", err)
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] FATAL: program not loaded; exiting")
		os.Exit(1)
	}
}

//export loadClient
func loadClient(vm C.uintptr_t, is unsafe.Pointer) {
	// The client path streams a header from a C++ istream pointer, which has no
	// Go equivalent. Unused by the hc-test full-VM flow.
	fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] loadClient: not supported")
}

//export preprocess
func preprocess(vm C.uintptr_t) {
	if err := vmOf(vm).preprocess(); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] preprocess:", err)
	}
}

//export run
func run(vm C.uintptr_t) {
	vmOf(vm).run()
}

//export encrypt
func encrypt(vm C.uintptr_t, i C.int64_t, dat *C.double, length C.int) {
	v := vmOf(vm)
	src := unsafe.Slice((*float64)(unsafe.Pointer(dat)), int(length))
	vals := make([]float64, int(length))
	copy(vals, src)
	if err := v.encryptInput(int(i), vals); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] encrypt:", err)
	}
}

//export decrypt
func decrypt(vm C.uintptr_t, i C.int64_t, dat *C.double) {
	v := vmOf(vm)
	out := make([]float64, v.slots)
	if err := v.decryptInto(int(i), out); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] decrypt:", err)
	}
	dst := unsafe.Slice((*float64)(unsafe.Pointer(dat)), v.slots)
	copy(dst, out)
}

//export decrypt_result
func decrypt_result(vm C.uintptr_t, i C.int64_t, dat *C.double) {
	v := vmOf(vm)
	decrypt(vm, C.int64_t(v.bc.resDst[i]), dat)
}

//export getResIdx
func getResIdx(vm C.uintptr_t, i C.int64_t) C.int64_t {
	return C.int64_t(vmOf(vm).bc.resDst[i])
}

//export getCtxt
func getCtxt(vm C.uintptr_t, id C.int64_t) unsafe.Pointer {
	// Used only by communication code (not the hc-test path); handing a
	// Go-managed pointer to C would violate the cgo pointer rules.
	return nil
}

//export getArgLen
func getArgLen(vm C.uintptr_t) C.int64_t {
	return C.int64_t(vmOf(vm).bc.argLen)
}

//export getResLen
func getResLen(vm C.uintptr_t) C.int64_t {
	return C.int64_t(vmOf(vm).bc.resLen)
}

//export setDebug
func setDebug(vm C.uintptr_t, enable C.bool) {
	vmOf(vm).debug = bool(enable)
}

//export setToGPU
func setToGPU(vm C.uintptr_t, ongpu C.bool) {
	if bool(ongpu) {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] setToGPU: CPU backend only")
	}
}

// emitPublicConstants writes the public-constants manifest the CRS generator
// consumes (pubconst_gen.go): the DFT diagonals and giant-step index maps the
// lintrans/permaccum boards bake, the plaintext of every EvalMod scalar op, and a
// digest of the published evaluation keys.
//
// Exposed here rather than as a proving-time side effect because that is the whole
// point: the manifest has to be an INPUT to setup, derived from parameters and
// public keys, not a recording of whatever a proving run presented. The C++ CRS
// drivers (vfhe_crs_gen / vfhe_crs_plan_gen) call this through the runtime .so
// before generating keys — the lintrans and permaccum boards cannot even be built
// without the diagonals and index maps.
//
// It is self-contained (context dir in, manifest dir out) rather than taking a VM
// handle, because the callers have no VM: they are setup-time drivers that run
// before any circuit does.
//
// `ctxDir` is the usual Hecate context directory (the same one create_context and
// initFullVM take) — it supplies the parameters and the key material. `outDir`
// becomes the HECATE_CRS_PUBCONST root. Returns the number of manifest entries
// written, or -1 on error (diagnostics go to stderr).
//
//export emitPublicConstants
func emitPublicConstants(ctxDir *C.char, outDir *C.char) C.int64_t {
	v, err := newVM(C.GoString(ctxDir), "full")
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] emitPublicConstants: context:", err)
		return -1
	}
	if err := v.ensureBootstrapper(); err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] emitPublicConstants:", err)
		return -1
	}
	counts, err := EmitAllPublicConstants(v.btpEval, C.GoString(outDir))
	total := 0
	for _, c := range counts {
		total += c
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] emitPublicConstants:", err)
		return -1
	}
	return C.int64_t(total)
}

// emitBootstrapPlan runs a PLAN-ONLY probe bootstrap and writes its dump manifest
// to `outPath`. That manifest is the exact proof set a real run produces, and is
// what both the CRS plan and the sidecar expansion are derived from -- see
// EmitBootstrapPlan for why it is a probe rather than an enumeration.
//
// Returns the number of proof rows, or -1 on error.
//
//export emitBootstrapPlan
func emitBootstrapPlan(ctxDir *C.char, outPath *C.char) C.int64_t {
	v, err := newVM(C.GoString(ctxDir), "full")
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] emitBootstrapPlan: context:", err)
		return -1
	}
	n, err := EmitBootstrapPlan(v, C.GoString(outPath))
	if err != nil {
		fmt.Fprintln(os.Stderr, "[LATTIGO_HEVM] emitBootstrapPlan:", err)
		return -1
	}
	return C.int64_t(n)
}
