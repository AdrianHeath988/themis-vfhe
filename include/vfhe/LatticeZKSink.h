// The TraceSink that turns traces into lattice-zkSNARK proofs.
//

#ifndef VFHE_LATTICE_ZK_SINK_H
#define VFHE_LATTICE_ZK_SINK_H

#include "vfhe/BackendKind.h"
#include "vfhe/ConnectSpec.h"
#include "vfhe/TraceSink.h"

#include <cstddef>
#include <iosfwd>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vfhe {

class LatticeZKSink : public TraceSink {
 public:
  explicit LatticeZKSink(BackendKind backend = BackendKind::Unknown);
  ~LatticeZKSink() override;

  void on_trace_complete(std::string_view topology_key,
                         std::uint32_t limb_index,
                         std::uint32_t mod_count,
                         const std::uint8_t *buf,
                         std::size_t bytes,
                         std::uint64_t aux_prime = 0) override;

  void generate_crs_only(std::string_view topology_key, std::uint32_t mod_count,
                         std::uint64_t aux_prime = 0);

  bool prove_region(const std::string &topology_key,
                    const std::vector<std::vector<std::uint8_t>> &member_bufs,
                    std::uint32_t limb_index, std::uint32_t mod_count,
                    std::uint32_t seg_offset = 0);

  bool evict_crs(const std::string &crs_id);
  std::size_t resident_crs_count() const;

  void batch_begin();
  void batch_flush();

  std::size_t dispatch_count() const { return dispatch_count_; }
  std::size_t proof_pass_count() const { return proof_pass_count_; }
  std::size_t proof_fail_count() const { return proof_fail_count_; }
  std::size_t proof_skipped_count() const { return proof_skipped_count_; }
  std::size_t crs_baked_count() const { return crs_baked_count_; }

  // PER-JOB verdict counters, thread_local. The server used to derive a job's
  // pass/fail by sampling the process-wide counters above before and after the
  // call. That is only correct while one proof runs at a time: with worker threads
  // the delta also picks up whatever the other threads verified in the same window,
  // so a job would report its neighbours' verdicts. Reset at the top of a job, read
  // at the bottom, and each worker sees only its own.
  static void job_counters_reset();
  static void job_counters_get(long &pass, long &fail, long &skipped);
  // Bumped alongside the members at every verdict site.
  static void job_count_pass();
  static void job_count_fail(std::size_t n = 1);
  static void job_count_skipped();

  static std::uint64_t proof_ns();
  static std::uint64_t crs_gen_ns();
  static std::uint64_t crs_load_ns();
  static std::uint64_t take_last_resident_crs_bytes();
  static std::size_t crs_count();
  static std::size_t crs_bytes();

  void record_chain(const std::string &key, const std::vector<std::uint8_t> &bits);

  void load_chain_edges(const std::string &sidecar_path);

  static void set_op_index(std::uint32_t op_index);
  void chain_report(std::ostream &os) const;
  bool chain_ok() const;
  std::size_t chain_match_count() const { return chain_match_count_; }
  std::size_t chain_mismatch_count() const { return chain_mismatch_count_; }

 private:
  static std::string slot_id_from_topology_key(std::string_view topology_key);

  void on_trace_complete_impl(std::string_view topology_key,
                              std::uint32_t limb_index,
                              std::uint32_t mod_count,
                              const std::uint8_t *buf,
                              std::size_t bytes,
                              std::uint64_t aux_prime);

  BackendKind backend_ = BackendKind::SEAL;
  std::size_t dispatch_count_ = 0;
  std::size_t proof_pass_count_ = 0;
  std::size_t proof_fail_count_ = 0;
  std::size_t proof_skipped_count_ = 0;
  std::size_t crs_baked_count_ = 0;

  std::map<std::string, std::vector<std::uint8_t>> chain_xbits_;
  std::size_t chain_match_count_ = 0;
  std::size_t chain_mismatch_count_ = 0;
};

}

#endif
