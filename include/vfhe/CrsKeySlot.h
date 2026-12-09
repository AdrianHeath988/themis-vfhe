// Runtime state for ONE distinct CRS key: the resident proving key, the ascending
// op#s the sidecar says it is used at (fixed at init), and the traces queued behind
// it. next_use_op/_distance drive eviction -- compare a distance against x_ops =
// reload_time/time_per_op; kNever means dead from here on.
//
// CrsKey stays an INCOMPLETE type destroyed through a backend-supplied deleter, so
// this header links against nothing past libc/libstdc++.
//
// `bytes` is the op's trace size used as a key-PLACEMENT weight. The scheduler never
// sees the .crs (no key path, and CrsSizeModel::key_bytes needs a constraint count it
// lacks), but trace size ranks keys the way their real sizes do -- measured relin
// 134 MB/14.07 GB vs rescale 26.5 MB/3.74 GB -- and only the ranking matters.
//
// A REGION job puts many member files behind one key, so `args` holds a pre-joined
// argv tail and the scheduler emits PROVE_REGION instead of PROVE.

#ifndef VFHE_CRS_KEY_SLOT_H
#define VFHE_CRS_KEY_SLOT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vfhe {

struct CrsKey;

using CrsKeyDeleter = void (*)(CrsKey *);
using CrsKeyHandle = std::unique_ptr<CrsKey, CrsKeyDeleter>;

struct PendingTrace {
  std::string file;
  std::string name;
  std::vector<std::string> args;
  std::uint32_t op_index = 0;
  std::uint32_t limb_index = 0;
  std::uint64_t bytes = 0;
  bool region = false;
};

struct CrsKeySlot {
  static constexpr std::int64_t kNever = -1;

  std::string crs_id;

  std::string load_topo;
  std::uint32_t load_mod_count = 0;

  CrsKeyHandle key{nullptr, nullptr};

  std::vector<std::uint32_t> use_ops;

  std::vector<PendingTrace> pending;
  std::uint64_t proven = 0;

  std::uint64_t bytes = 0;

  bool loaded() const { return static_cast<bool>(key); }
  std::size_t queued() const { return pending.size(); }
  bool empty() const { return pending.empty(); }

  void bind_key(CrsKeyHandle k) { key = std::move(k); }
  void add_trace(PendingTrace t) { pending.push_back(std::move(t)); }

  std::int64_t next_use_op(std::uint32_t current_op) const {
    auto it = std::upper_bound(use_ops.begin(), use_ops.end(), current_op);
    return it == use_ops.end() ? kNever : static_cast<std::int64_t>(*it);
  }

  std::int64_t next_use_op_inclusive(std::uint32_t current_op) const {
    auto it = std::lower_bound(use_ops.begin(), use_ops.end(), current_op);
    return it == use_ops.end() ? kNever : static_cast<std::int64_t>(*it);
  }

  std::int64_t next_use_distance(std::uint32_t current_op) const {
    std::int64_t n = next_use_op(current_op);
    return n < 0 ? kNever : n - static_cast<std::int64_t>(current_op);
  }

  bool dead(std::uint32_t current_op) const {
    return next_use_op(current_op) == kNever;
  }

  std::vector<PendingTrace> take_batch() {
    std::vector<PendingTrace> out = std::move(pending);
    pending.clear();
    proven += out.size();
    return out;
  }
};

}

#endif
