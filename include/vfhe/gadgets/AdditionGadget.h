#ifndef VFHE_GADGETS_ADDITION_GADGET_H
#define VFHE_GADGETS_ADDITION_GADGET_H

#include <cstddef>
#include <cstdint>

namespace vfhe {
namespace gadgets {

template <typename ppT, typename cpT, typename Params>
class AdditionGadget {
 public:
  AdditionGadget(std::size_t N, std::size_t ct_size);

  std::size_t num_coefficients() const { return N_ * ct_size_; }

 private:
  std::size_t N_;
  std::size_t ct_size_;
};

}
}

#endif
