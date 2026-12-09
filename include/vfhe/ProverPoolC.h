// C ABI over vfhe::ProverPool (see ProverPool.h). `args` is the full argv after the
// tool path: [backend, file, bytes, mod_count, aux, limb, topo, ...]. nGPU<=0
// auto-detects; queueDepth<=0 is unbounded, otherwise submit() blocks under
// backpressure.

#ifndef VFHE_PROVER_POOL_C_H
#define VFHE_PROVER_POOL_C_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vfhe_pool vfhe_pool;

vfhe_pool *vfhe_pool_new(const char *tool, const char *logdir, int nGPU,
                         int queueDepth, int maxRetry, int stagger,
                         int removeAfter, int logToFile);

void vfhe_pool_submit(vfhe_pool *p, const char *file, const char *name,
                      const char *const *args, int nargs);

void vfhe_pool_wait(vfhe_pool *p, long *passed, long *failed, long *retried);

void vfhe_pool_free(vfhe_pool *p);

#ifdef __cplusplus
}
#endif

#endif
