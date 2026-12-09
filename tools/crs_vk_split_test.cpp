// Round-trip test for the .crs / .vk split (CrsDiskCache.h). A tiny board, a real
// lattice-zkSNARK key, and a temporary plan dir:
//   1. setup (HECATE_CRS_GENONLY=1) writes <id>.crs and <id>.vk as two files;
//   2. the prover's ensure_crs loads the proving key and leaves the vk null;
//   3. the vk from <id>.vk verifies the proof, and rejects a wrong statement;
//   4. a pre-split combined key (crs then vk in one file) is refused by the
//      prover's loader, still readable by the verifier's fallback, and split by
//      split_combined_key back into the same two files, byte for byte.

#include "libsnark/gadgetlib1/protoboard.hpp"
#include "lwe/snark/r1cs_lattice_snark.hpp"
#include "lwe/tests/circ_lattice_params.hpp"
#include "lwe/tests/common.hpp"

#include <iostream>

#include "vfhe/CrsDiskCache.h"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using BigFp = Fp_b60_template_pp<LWE::B60FpParamsBase>;
using BigRing = Ring_common_big_pp<LWE::B60Cbig::q_log>;
using Params = LWE::B60Cbig;
using FieldT = libff::Fr<BigFp>;
using CRS = libsnark::r1cs_lattice_snark_crs<BigFp, BigRing, Params>;
using VK = libsnark::r1cs_lattice_snark_verification_key<BigFp, BigRing, Params>;

static int g_fail = 0;
static void check(bool ok, const char *what) {
  std::cout << "[crs-vk-split] " << (ok ? "ok   " : "FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

static std::string slurp(const std::string &p) {
  std::ifstream in(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}
static void spit(const std::string &p, const std::string &bytes) {
  std::ofstream(p, std::ios::binary | std::ios::trunc) << bytes;
}
static bool exists(const std::string &p) {
  struct ::stat st;
  return ::stat(p.c_str(), &st) == 0;
}

// Public a, b, c with a*b = c, plus one private d with d = a + b.
static void build(libsnark::protoboard<FieldT> &pb) {
  libsnark::pb_variable<FieldT> a, b, c, d;
  a.allocate(pb, "a");
  b.allocate(pb, "b");
  c.allocate(pb, "c");
  d.allocate(pb, "d");
  pb.set_input_sizes(3);
  pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a, b, c), "a*b=c");
  pb.add_r1cs_constraint(libsnark::r1cs_constraint<FieldT>(a + b, 1, d), "a+b=d");
  pb.val(a) = FieldT(6ul);
  pb.val(b) = FieldT(7ul);
  pb.val(c) = FieldT(42ul);
  pb.val(d) = FieldT(13ul);
}

int main() {
  auto prg = std::make_unique<LWERandomness::PseudoRandomGenerator>();
  auto dg = std::make_unique<LWERandomness::DiscreteGaussian>(Params::width,
                                                               LWE::expand, *prg);
  libsnark::public_params_init<BigFp, BigRing>(prg.get(), dg.get());

  char tmpl[] = "/tmp/crs_vk_split_test.XXXXXX";
  const char *dir = ::mkdtemp(tmpl);
  if (!dir) {
    std::cerr << "mkdtemp failed\n";
    return 2;
  }
  ::setenv("HECATE_CRS_PLAN_DIR", dir, 1);
  ::setenv("HECATE_CRS_BACKEND", "test", 1);
  vfhe::g_current_crs_id = "splittest__Q0";
  const std::string crs_path = vfhe::crs_plan_path(vfhe::g_current_crs_id);
  const std::string vk_path = vfhe::crs_vk_path(crs_path);

  libsnark::protoboard<FieldT> pb;
  build(pb);
  check(pb.is_satisfied(), "board is satisfied");
  const std::size_t inner = pb.get_constraint_system().primary_input_size + 1;
  auto cs_fn = [&] { return pb.get_constraint_system(); };

  // 1. setup
  {
    ::setenv("HECATE_CRS_GENONLY", "1", 1);
    std::unique_ptr<CRS> crs;
    std::unique_ptr<VK> vk;
    bool done = false;
    try {
      vfhe::ensure_crs<BigFp, BigRing, Params>(crs, vk, cs_fn);
    } catch (const vfhe::crs_genonly_done &) {
      done = true;
    }
    ::unsetenv("HECATE_CRS_GENONLY");
    check(done, "setup finishes with crs_genonly_done");
    check(exists(crs_path) && exists(vk_path), "setup wrote <id>.crs and <id>.vk");
  }
  const std::string crs_bytes = slurp(crs_path), vk_bytes = slurp(vk_path);

  // 2. prover
  std::unique_ptr<CRS> crs;
  std::unique_ptr<VK> prover_vk;
  vfhe::ensure_crs<BigFp, BigRing, Params>(crs, prover_vk, cs_fn);
  check(crs != nullptr, "prover loaded the proving key");
  check(prover_vk == nullptr, "prover holds no vk");
  auto proof = libsnark::r1cs_lattice_snark_prove<BigFp, BigRing, Params>(
      *crs, pb.primary_input(), pb.auxiliary_input());

  // 3. client
  VK vk;
  check(vfhe::load_vk_mmap<CRS, VK>(vk_path, vk, inner, false), "client loads <id>.vk");
  check(libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, Params>(
            vk, pb.primary_input(), proof),
        "proof verifies under the client's vk");
  auto wrong = pb.primary_input();
  wrong[2] = FieldT(43ul);
  check(!libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, Params>(vk, wrong, proof),
        "proof rejected for a wrong statement");

  // 4. a pre-split combined key
  spit(crs_path, crs_bytes + vk_bytes);
  std::remove(vk_path.c_str());
  {
    CRS c;
    check(vfhe::load_crs_only(crs_path, c, pb.get_constraint_system()) ==
              vfhe::CrsLoad::Combined,
          "prover's loader flags a combined key");
    VK legacy;
    check(vfhe::load_vk_mmap<CRS, VK>(crs_path, legacy, inner, true) &&
              libsnark::r1cs_lattice_snark_verify<BigFp, BigRing, Params>(
                  legacy, pb.primary_input(), proof),
          "verifier fallback reads the vk from a combined key");
  }
  check(vfhe::split_combined_key<CRS, VK>(crs_path, inner) == 1, "split moved the vk out");
  check(slurp(crs_path) == crs_bytes, "split .crs is the original proving key");
  check(slurp(vk_path) == vk_bytes, "split .vk is the original vk");
  check(vfhe::split_combined_key<CRS, VK>(crs_path, inner) == 0, "second split is a no-op");
  {
    CRS c;
    check(vfhe::load_crs_only(crs_path, c, pb.get_constraint_system()) == vfhe::CrsLoad::Ok,
          "split key loads as a proving key");
  }

  std::remove(crs_path.c_str());
  std::remove(vk_path.c_str());
  std::remove((crs_path + ".meta").c_str());
  ::rmdir((std::string(dir) + "/test").c_str());
  ::rmdir(dir);
  std::cout << "[crs-vk-split] " << (g_fail ? "FAILED" : "ALL PASS") << "\n";
  return g_fail ? 1 : 0;
}
