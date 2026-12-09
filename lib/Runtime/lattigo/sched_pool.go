package main

// Resident-key proof SCHEDULER path (HECATE_SCHED=1) — a thin cgo wrapper over the
// C++ vfhe::ProofScheduler + PipeServicer (ProofSchedulerC.h). Unlike the streaming
// pool (prover_pool.go / op_prove_pool.go), which spawns a fresh child per trace and
// re-loads the CRS each time, this keeps N persistent `vfhe_prove_tool --server`
// children alive so each CRS is loaded once and batched; the scheduler consumes the
// compile-time schedule (the sidecar) to keep keys resident + evict by crs_id.

/*
#include <stdlib.h>
#include "vfhe/ProofSchedulerC.h"
*/
import "C"

import (
	"strings"
	"fmt"
	"os"
	"strconv"
	"unsafe"
)

type schedPool struct {
	h *C.vfhe_sched
}

// newSchedPool spawns nGPU prover servers, preloads the sidecar (crs_id → use_ops),
// and starts the reply readers. Returns nil on failure.
func newSchedPool(tool, backend, logDir, sidecarPath string, nGPU, keysPerGPU, evictMinOps int) *schedPool {
	ctool := C.CString(tool)
	defer C.free(unsafe.Pointer(ctool))
	cback := C.CString(backend)
	defer C.free(unsafe.Pointer(cback))
	var clog *C.char
	if logDir != "" {
		clog = C.CString(logDir)
		defer C.free(unsafe.Pointer(clog))
	}
	h := C.vfhe_sched_new(ctool, cback, C.int(nGPU), clog,
		C.int(keysPerGPU), C.long(evictMinOps))
	if h == nil {
		return nil
	}
	p := &schedPool{h: h}
	if sidecarPath != "" {
		cs := C.CString(sidecarPath)
		C.vfhe_sched_load_sidecar(h, cs)
		C.free(unsafe.Pointer(cs))
	}
	C.vfhe_sched_start(h)
	return p
}

// submit hands one op's dumped trace to the scheduler. An op's buffer serves ALL its
// limbs, and different limbs map to different crs_ids (different prime fields), so we
// emit one on_trace per (limb, topo) sharing the same file. Matches the opJob args
// layout ["lattigo", file, bytes, mod_count, aux, limb, topo, limb, topo, ...].
func (p *schedPool) submit(job opJob) {
	if p == nil || len(job.args) < 7 {
		return
	}
	bytes, _ := strconv.ParseUint(job.args[2], 10, 64)
	modCount, _ := strconv.ParseUint(job.args[3], 10, 32)
	aux, _ := strconv.ParseUint(job.args[4], 10, 64)
	cfile := C.CString(job.file)
	defer C.free(unsafe.Pointer(cfile))
	for i := 5; i+1 < len(job.args); i += 2 {
		limb, _ := strconv.ParseUint(job.args[i], 10, 32)
		ctopo := C.CString(job.args[i+1])
		C.vfhe_sched_on_trace(p.h, ctopo, C.uint(job.op), C.uint(limb),
			C.uint(modCount), C.ulonglong(aux), cfile, C.ulonglong(bytes))
		C.free(unsafe.Pointer(ctopo))
	}
}

// submitRegion hands one REGION/UNIVERSAL proof to the scheduler. Its argv is
//   ["lattigo", "--prove-region", mod_count, limb, topo, nmem, file0, bytes0, ...]
// which is NOT the positional per-op layout submit() parses, so it gets its own
// entry point: everything after "--prove-region" is forwarded verbatim as the
// PROVE_REGION command tail.
//
// These used to go to the spawn-per-proof pool, which re-loaded the CRS in a fresh
// process for every proof. That penalised precisely the plans built around a shared
// key: measured on RegionMiddlingBehaviour2, alpha=0.5 (one universal key serving 30
// ops) got 1.97 proofs per CRS load while alpha=2.0 got 4.05. Here a resident key
// drains every queued trace for its crs_id, including ones that arrive while it is
// still loaded.
func (p *schedPool) submitRegion(job opJob) bool {
	if p == nil || p.h == nil || len(job.args) < 8 || job.args[1] != "--prove-region" {
		return false
	}
	tail := strings.Join(job.args[2:], " ")           // mod_count limb topo nmem file bytes ...
	modCount, _ := strconv.ParseUint(job.args[2], 10, 32)
	limb, _ := strconv.ParseUint(job.args[3], 10, 32)
	ctopo := C.CString(job.args[4])
	ctail := C.CString(tail)
	C.vfhe_sched_on_region(p.h, ctopo, C.uint(job.op), C.uint(limb),
		C.uint(modCount), ctail)
	C.free(unsafe.Pointer(ctopo))
	C.free(unsafe.Pointer(ctail))
	return true
}

// submitBootstrap hands one bootstrap-internal proof buffer (a single (limb, topo)
// with its aux) to the scheduler. Unlike the per-op path there is exactly one entry
// per dumped buffer. crs_id is derived server-side from topo+aux (sticky routing).
func (p *schedPool) submitBootstrap(file string, bytes, modCount int, aux uint64,
	limb, op int, topo string) {
	if p == nil || p.h == nil {
		return
	}
	cfile := C.CString(file)
	ctopo := C.CString(topo)
	C.vfhe_sched_on_trace(p.h, ctopo, C.uint(op), C.uint(limb),
		C.uint(modCount), C.ulonglong(aux), cfile, C.ulonglong(bytes))
	C.free(unsafe.Pointer(ctopo))
	C.free(unsafe.Pointer(cfile))
}

// wait drains every queued proof, QUITs the servers, and reports the tally.
func (p *schedPool) wait() {
	if p == nil || p.h == nil {
		return
	}
	var proved, failed, evicts C.long
	C.vfhe_sched_finish(p.h, &proved, &failed, &evicts)
	C.vfhe_sched_free(p.h)
	p.h = nil
	fmt.Fprintf(os.Stderr,
		"[LATTIGO_HEVM] scheduler done: proved=%d failed=%d evicts=%d\n",
		int64(proved), int64(failed), int64(evicts))
}
