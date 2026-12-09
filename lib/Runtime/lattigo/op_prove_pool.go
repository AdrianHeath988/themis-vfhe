package main

// Per-op proof dispatch (add/mul/pmul/rescale/relin emitted by vm.run()) — now a
// thin config over the SHARED C++ streaming pool (see prover_pool.go / cPool and
// lib/Runtime/ProverPool.cpp). This pool owns the per-op trace temp files (removed
// after proving) and applies backpressure so on-disk temp traces stay bounded.

import (
	"fmt"
	"os"
)

// opJob is one per-op proof: the trace temp file (deleted after proving) and the
// FULL vfhe_prove_tool argv-after-tool ("lattigo <file> <bytes> <mod_count> ...").
type opJob struct {
	file string
	args []string
	kind string
	op   int
}

type opProverPool struct {
	c    *cPool
	nGPU int
}

// newOpProverPool configures the shared pool for per-op proofs. GPU count =
// HECATE_PROVE_GPUS, else the nvidia-smi device count, else 1. queueDepth=nGPU
// applies backpressure (execution paces with proving); removeAfter deletes each
// temp trace once proven; verdicts stream to stderr.
func newOpProverPool(tool string) *opProverPool {
	n := envInt("HECATE_PROVE_GPUS", 0)
	if n <= 0 {
		n = countGPUs()
	}
	if n <= 0 {
		n = 1
	}
	p := &opProverPool{
		c: newCPool(tool, "", n, n,
			envInt("HECATE_PROVE_RETRY", 2), envInt("HECATE_PROVE_STAGGER", 0),
			true, false),
		nGPU: n,
	}
	fmt.Fprintf(os.Stderr, "[LATTIGO_HEVM] op-proof pool: %d GPU(s) (shared C++ pool)\n", n)
	return p
}

// submit enqueues a per-op proof; blocks under backpressure (queue = nGPU).
func (p *opProverPool) submit(job opJob) {
	if p == nil {
		return
	}
	name := fmt.Sprintf("%s_op%d", job.kind, job.op)
	p.c.submitArgs(job.file, name, job.args)
}

// wait drains the queue and blocks until every submitted proof has finished.
func (p *opProverPool) wait() {
	if p == nil {
		return
	}
	passed, failed, _ := p.c.waitTally()
	p.c.free()
	fmt.Fprintf(os.Stderr,
		"[LATTIGO_HEVM] op-proof pool done: passed=%d failed=%d across %d GPU(s)\n",
		passed, failed, p.nGPU)
}
