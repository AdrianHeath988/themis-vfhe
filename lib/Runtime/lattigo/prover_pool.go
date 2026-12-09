package main

// Streaming, GPU-load-balanced auto-verification for the bootstrap proof set —
// now a thin cgo wrapper over the SHARED, backend-independent C++ streaming pool
// (vfhe::ProverPool, lib/Runtime/ProverPool.cpp) via its C ABI. The dispatch/
// GPU-pinning/retry/drain machinery that used to live here (and be duplicated in
// op_prove_pool.go) is gone; both Go pools and the SEAL C++ runtime now drive the
// one implementation. Behaviour is unchanged: the instant a buffer is written
// (dumpOfflineProof, the single choke point), it is submitted and proved on the
// next free GPU by a `vfhe_prove_tool lattigo ...` child, overlapping proving with
// the rest of the FHE capture, with a drain at the end.
//
// Enabled by HECATE_CTOS_STREAM=1 alongside HECATE_CTOS_DUMP=<dir>.

/*
#include <stdlib.h>
#include "vfhe/ProverPoolC.h"
*/
import "C"

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"unsafe"
)

// cPool wraps a *C.vfhe_pool — the shared C++ streaming prover pool. Both the
// bootstrap pool (proverPool) and the per-op pool (opProverPool) are thin configs
// over it.
type cPool struct {
	h *C.vfhe_pool
}

func cbool(v bool) C.int {
	if v {
		return 1
	}
	return 0
}

// newCPool creates the C++ pool. queueDepth<=0 is unbounded; removeAfter deletes
// each temp trace once proven; logToFile writes per-job child logs under logDir
// (else child verdicts stream to our stderr).
func newCPool(tool, logDir string, nGPU, queueDepth, maxRetry, stagger int,
	removeAfter, logToFile bool) *cPool {
	ctool := C.CString(tool)
	defer C.free(unsafe.Pointer(ctool))
	var clog *C.char
	if logDir != "" {
		clog = C.CString(logDir)
		defer C.free(unsafe.Pointer(clog))
	}
	h := C.vfhe_pool_new(ctool, clog, C.int(nGPU), C.int(queueDepth),
		C.int(maxRetry), C.int(stagger), cbool(removeAfter), cbool(logToFile))
	return &cPool{h: h}
}

// submitArgs enqueues one job: `file` (removed after proving if the pool's
// removeAfter is set), `name` for logging, and the FULL argv-after-tool
// (args[0]=backend, args[1]=file, then the tail tokens).
func (p *cPool) submitArgs(file, name string, args []string) {
	cfile := C.CString(file)
	defer C.free(unsafe.Pointer(cfile))
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	cargs := make([]*C.char, len(args))
	for i, a := range args {
		cargs[i] = C.CString(a)
	}
	defer func() {
		for _, c := range cargs {
			C.free(unsafe.Pointer(c))
		}
	}()
	var argp **C.char
	if len(cargs) > 0 {
		argp = (**C.char)(unsafe.Pointer(&cargs[0]))
	}
	C.vfhe_pool_submit(p.h, cfile, cname, argp, C.int(len(cargs)))
}

// waitTally drains + joins the pool and returns the aggregate verdict.
func (p *cPool) waitTally() (passed, failed, retried int64) {
	var cp, cf, cr C.long
	C.vfhe_pool_wait(p.h, &cp, &cf, &cr)
	return int64(cp), int64(cf), int64(cr)
}

func (p *cPool) free() {
	if p.h != nil {
		C.vfhe_pool_free(p.h)
		p.h = nil
	}
}

// countGPUs parses `nvidia-smi -L` (one "GPU N: ..." line per device). 0 if
// unavailable (caller falls back to 1). Retained here for the Go-side GPU count
// used when configuring the pool (the C++ pool also has its own detector).
func countGPUs() int {
	out, err := exec.Command("nvidia-smi", "-L").Output()
	if err != nil {
		return 0
	}
	n := 0
	for _, line := range strings.Split(string(out), "\n") {
		if strings.HasPrefix(line, "GPU") {
			n++
		}
	}
	return n
}

// proveJob is one ready-to-prove buffer: its on-disk path plus the trailing
// vfhe_prove_tool arguments (everything after "lattigo <file>").
type proveJob struct {
	file string   // absolute path to the dumped proof buffer (kept, not removed)
	name string   // buffer basename, for logging
	args []string // [bytes, mod_count, aux, limb, topo]
}

type proverPool struct {
	c *cPool
}

// newProverPool starts (but does not block on) a worker per GPU. dumpDir is the
// HECATE_CTOS_DUMP directory; per-job child logs land in <dumpDir>/proof_logs.
// Returns nil if the prover binary is missing — the caller then keeps the plain
// dump-only behaviour (buffers + manifest for a later vfhe_prove_all run).
func newProverPool(dumpDir string) *proverPool {
	tool := filepath.Join(os.Getenv("HECATE"), "build", "bin", "vfhe_prove_tool")
	if _, err := os.Stat(tool); err != nil {
		fmt.Fprintf(os.Stderr, "[prove-pool] prover not found at %s; streaming disabled (dump only)\n", tool)
		return nil
	}
	n := envInt("HECATE_PROVE_GPUS", 0)
	if n <= 0 {
		n = countGPUs()
	}
	if n <= 0 {
		n = 1
	}
	logDir := filepath.Join(dumpDir, "proof_logs")
	// Unbounded queue (bootstrap proofs are dumped ahead of proving), retry + stagger,
	// KEEP the dumped buffers (they feed vfhe_crs_gen / a later batch run), per-job
	// file logs. Matches the previous Go pool's behaviour.
	p := &proverPool{c: newCPool(tool, logDir, n, 0,
		envInt("HECATE_PROVE_RETRY", 2), envInt("HECATE_PROVE_STAGGER", 5),
		false, true)}
	fmt.Fprintf(os.Stderr, "[prove-pool] streaming auto-verify on %d GPU(s); logs in %s\n", n, logDir)
	return p
}

// submit enqueues a freshly-written buffer for proving. Safe on a nil pool (no-op).
func (p *proverPool) submit(job proveJob) {
	if p == nil {
		return
	}
	// NOTE: no --op here. The op index must NOT go into an argv the scheduler
	// parses positionally (sched_pool reads args[2]=bytes, args[3]=mod_count,
	// args[4]=aux, and the region route keys on args[1]=="--prove-region"), so a
	// flag inserted into that array shifts every field after it -- which silently
	// delivered mod_count=0 and made the sink skip every relin/rescale/modswitch as
	// "limb >= mod_count". Labelling travels out-of-band instead, as the `op=`
	// token the scheduler prefixes to PROVE/PROVE_REGION. This bootstrap pool has
	// no op index to give (proveJob carries none), so its artifacts keep the
	// unattributable sentinel, which `verify` reports rather than guesses.
	full := append([]string{"lattigo", job.file}, job.args...)
	p.c.submitArgs(job.file, job.name, full)
}

// wait closes the queue, blocks until every submitted job is proven, and returns
// the aggregate tally. Safe on a nil pool.
func (p *proverPool) wait() (passed, failed, retried int64) {
	if p == nil {
		return 0, 0, 0
	}
	passed, failed, retried = p.c.waitTally()
	p.c.free()
	return
}
