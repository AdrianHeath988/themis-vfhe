// TraceSink -- what a backend evaluator calls once one op's trace buffer is
// complete: topology_key names the board shape, (limb_index, mod_count) the RNS
// slot. NullSink is the no-proving default.

#ifndef VFHE_TRACE_SINK_H
#define VFHE_TRACE_SINK_H

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace vfhe {

class TraceSink {
 public:
  virtual ~TraceSink() = default;
  virtual void on_trace_complete(std::string_view topology_key,
                                 std::uint32_t limb_index,
                                 std::uint32_t mod_count,
                                 const std::uint8_t *buf,
                                 std::size_t bytes,
                                 std::uint64_t aux_prime = 0) = 0;
};

class NullSink : public TraceSink {
 public:
  void on_trace_complete(std::string_view, std::uint32_t, std::uint32_t,
                         const std::uint8_t *, std::size_t,
                         std::uint64_t) override {}
};

}

#endif
