// C ABI for ProofScheduler + PipeServicer. Call order:
//   new -> load_sidecar -> start -> on_trace / on_region per (limb, topo) -> finish.
// Servers are spawned one per GPU, pinned via CUDA_VISIBLE_DEVICES. on_region is a
// REGION/UNIVERSAL proof -- many member traces behind ONE bundled key -- so it takes
// a pre-joined argv tail rather than a single file.

#ifndef VFHE_PROOF_SCHEDULER_C_H
#define VFHE_PROOF_SCHEDULER_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vfhe_sched vfhe_sched;

vfhe_sched *vfhe_sched_new(const char *tool, const char *backend, int nGPU,
                           const char *logDir, int keys_per_gpu,
                           long evict_min_ops);

void vfhe_sched_load_sidecar(vfhe_sched *s, const char *sidecar_path);

void vfhe_sched_start(vfhe_sched *s);

void vfhe_sched_on_trace(vfhe_sched *s, const char *topo, unsigned op,
                         unsigned limb, unsigned mod_count,
                         unsigned long long aux, const char *file,
                         unsigned long long bytes);

void vfhe_sched_on_region(vfhe_sched *s, const char *topo, unsigned op,
                          unsigned limb, unsigned mod_count,
                          const char *cmd_tail);

void vfhe_sched_finish(vfhe_sched *s, long *proved, long *failed, long *evicts);

void vfhe_sched_free(vfhe_sched *s);

#ifdef __cplusplus
}
#endif

#endif
