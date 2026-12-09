

#include "hecate/Dialect/CKKS/IR/CKKSOps.h"
#include "hecate/Dialect/CKKS/IR/PolyTypeInterface.h"
#include "hecate/Dialect/vFHE/IR/vFHEOps.h"
#include "hecate/Dialect/vFHE/Transforms/Passes.h"
#include "vfhe/CrsPlan.h"  // make_rotate_offset_token (rotate topology_key)
#include "vfhe/PrimeCatalogGenerated.h"
#include "vfhe/TraceLayout.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallString.h"
#include <algorithm>

namespace hecate {
namespace vfhe {

#define GEN_PASS_DEF_MARKVFHETRACES
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

namespace {

struct MarkVFHETracesPass
    : public impl::MarkVFHETracesBase<MarkVFHETracesPass> {
  using impl::MarkVFHETracesBase<MarkVFHETracesPass>::MarkVFHETracesBase;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    mlir::OpBuilder builder(&getContext());
    // Pull defaults from ActiveConfig (single source of truth); CLI options
    // can still override per-invocation if non-default.
    const unsigned effPolyLog2 =
        polyDegreeLog2 != 0u ? polyDegreeLog2
                             : ::vfhe::ActiveConfig::kPolyDegreeLog2;
    const unsigned effMaxLevel =
        maxLevel != 0u ? maxLevel : ::vfhe::ActiveConfig::kLevelUpperBound;
    const std::size_t N = std::size_t{1} << effPolyLog2;

    // Catalog slot id for a ciphertext LIMB, matching the runtime chain the
    // prover rebinds to (vm.go primeToSlot[Q[limb]]). Two regimes, mirroring the
    // runtime's provableChain():
    //   uniform  (q0BitWidth == 0): Q = [q_base .. ]              limb i -> Q<base+i>
    //   bootstrap(q0BitWidth != 0): Q = [q0, q_base .. ] (q0 PREPENDED)
    //                                                     limb 0 -> Q<q0Slot>_<q0Bits>
    //                                                     limb i>=1 -> Q<base+i-1>
    // The bootstrap regime's q0 is the 60-bit EvalMod base: it is a real proved
    // limb (big-int prover path), so it MUST get a mark like any other limb — the
    // computation limbs above it stay native/28-bit.
    auto slotForLimb = [&](unsigned limb) -> std::string {
      if (q0BitWidth != 0u) {
        if (limb == 0u)
          return "Q" + std::to_string(q0SlotIndex) + "_" +
                 std::to_string(q0BitWidth);
        return "Q" + std::to_string(qSlotBase + limb - 1u) + "_" +
               std::to_string(qBitWidth);
      }
      return "Q" + std::to_string(qSlotBase + limb) + "_" +
             std::to_string(qBitWidth);
    };

    // Catalog slot id for the key-switch special prime P, mirroring the runtime's
    // provableChain(): P is the NARROWEST role-P slot at least as wide as
    // max(qBitWidth, q0BitWidth). Hybrid key-switching divides by P after
    // decomposing Q into digits of consecutive primes, and the noise it leaves
    // scales with (largest digit)/P -- so a 60-bit q0 (which lands in digit 0)
    // forces a 61-bit P. Defaults (pBitWidth == 0) reproduce the historical
    // P0_<qBitWidth> for the uniform 28-bit chain.
    const unsigned effPBitWidth = pBitWidth != 0u ? pBitWidth : qBitWidth;
    const std::string pSlot =
        "P" + std::to_string(pSlotIndex) + "_" + std::to_string(effPBitWidth);

    // The nP special primes of a multi-P key-switch, as provableChain() draws them:
    // P[0] is the p-slot above; P[v>=1] come from the q-bit-width Q pool, right
    // after the primes the chain itself uses (qCount of them -- the chain minus
    // the prepended q0, if any).
    auto slotForSpecial = [&](unsigned v, unsigned chainLen) -> std::string {
      if (v == 0u) return pSlot;
      const unsigned poolUsed = chainLen - (q0BitWidth != 0u ? 1u : 0u);
      return "Q" + std::to_string(qSlotBase + poolUsed + v - 1u) + "_" +
             std::to_string(qBitWidth);
    };

    // --- Forward limb-count model -------------------------------------------
    // How many RNS limbs the ciphertext produced by each op actually has. This is
    // what the runtime dispatches on (mod_count = ciphers[dst].coeff_modulus_size(),
    // and Lattigo's Level()+1), so it is what the sidecar and the crs plan must be
    // built from.
    //
    // It cannot be read off the result type here: PolyTypeInterface::getLevel() is
    // not the per-op limb count at this point in the pipeline (every op in these
    // programs reports the same value), so using it stamped ONE mod_count on the
    // whole function. The plan then declared limbs the ciphertext never has -- the
    // runtime skipped them ("limb 3 >= mod_count 2"), their keys were generated and
    // never used, and a rescale planned past the end of the chain was skipped
    // outright, leaving the verifier to report a planned proof that never arrived.
    //
    // The schedule itself is simple and local: a ciphertext enters at the chain
    // length, modswitch drops downFactor limbs, rescale drops one, everything else
    // preserves the count. Straight-line CKKS in SSA order means a single forward
    // walk suffices (defs precede uses).
    const unsigned chainLimbs = effMaxLevel + 1;
    llvm::DenseMap<mlir::Value, unsigned> limbsOf;
    // An ARGUMENT enters at the level the client encrypts it at, which the function
    // declares (arg_level, the same attribute EmitHEVM writes into the bytecode the
    // runtime encrypts from) -- not at the chain length. Starting every argument at
    // the top made the whole forward model one or more limbs high on any program
    // whose input sits below the top: its rescale marks then named a dropped prime
    // the runtime never drops (_D token, e.g. Q15_28 where the ciphertext has only
    // Q0_60|Q14_28 and drops Q14_28), and the prover rightly REFUSED every one.
    //
    // At this point in the pipeline the declaration is still the ARGUMENT'S TYPE
    // level (RemoveLevel, which runs later, lifts exactly that into arg_level and then
    // zeroes the types); an already-lowered function carries the attribute instead.
    {
      auto argLevels = func->getAttrOfType<mlir::DenseI64ArrayAttr>("arg_level");
      unsigned i = 0;
      for (auto arg : func.getArguments()) {
        unsigned l = chainLimbs;
        if (argLevels && i < argLevels.size() && argLevels[i] > 0) {
          l = std::min<unsigned>(chainLimbs, static_cast<unsigned>(argLevels[i]) + 1u);
        } else if (auto pt = arg.getType().dyn_cast<hecate::ckks::PolyTypeInterface>()) {
          if (pt.getNumPoly() > 1 && pt.getLevel() > 0)
            l = std::min<unsigned>(chainLimbs, static_cast<unsigned>(pt.getLevel()) + 1u);
        }
        limbsOf[arg] = l;
        ++i;
      }
    }
    // Limb count entering an op. Operand 0 is the DPS destination (EmitHEVM skips
    // it for the same reason); a plaintext operand (numPoly <= 1) has no limb
    // count. Take the MIN over the real ciphertext operands: an untracked operand
    // must not pull the count back up to the chain length, which is what silently
    // un-did the modswitch drop.
    auto operandLimbs = [&](mlir::Operation *op) -> unsigned {
      unsigned in = 0;
      for (unsigned k = 1; k < op->getNumOperands(); ++k) {
        auto opnd = op->getOperand(k);
        auto pt = opnd.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
        if (!pt || pt.getNumPoly() <= 1) continue;
        auto it = limbsOf.find(opnd);
        if (it == limbsOf.end()) continue;
        if (in == 0 || it->second < in) in = it->second;
      }
      return in == 0 ? chainLimbs : in;  // entry value / no tracked ct operand
    };
    func.walk([&](mlir::Operation *op) {
      if (op->getNumResults() != 1) return;
      auto rt =
          op->getResult(0).getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
      if (!rt || rt.getNumPoly() <= 1) return;  // only ciphertexts carry limbs
      const unsigned in = operandLimbs(op);
      unsigned out = in;
      llvm::StringRef n = op->getName().getStringRef();
      if (n == "ckks.rescalec") {
        out = in > 1u ? in - 1u : in;
      } else if (n == "ckks.bootstrapc") {
        // A bootstrap REFRESHES the level: its result is not its operand's limb
        // count. The op's `level` attribute is the target the management chose; the
        // runtime's result sits at or above it, and every consumer reads at most the
        // target (a mul takes the min over its operands). Without this the model
        // carried the exhausted input level straight through the refresh, one or
        // more limbs LOW for everything after it.
        unsigned t = chainLimbs;
        if (auto a = op->getAttrOfType<mlir::IntegerAttr>("level"))
          if (a.getInt() >= 0)
            t = std::min<unsigned>(chainLimbs, static_cast<unsigned>(a.getInt()) + 1u);
        out = t;
      } else if (n == "ckks.modswitchc") {
        // downFactor is a LIMB drop count, and the runtime clamps it to the level
        // ("never drop past level 0", vm.go modswitch), so mirror that clamp here
        // rather than assuming the attribute fits the chain.
        unsigned d = 1u;
        if (auto a = op->getAttrOfType<mlir::IntegerAttr>("downFactor"))
          d = static_cast<unsigned>(a.getInt());
        out = in > d ? in - d : 1u;
      }
      limbsOf[op->getResult(0)] = out;
    });

    // A rescale needs a prime to drop. When the operand is already down to one
    // limb the runtime refuses it ("rescale skipped: ciphertext at level 0") and
    // no trace is ever captured -- so marking it would plan a proof that cannot
    // exist, which the verifier is right to report as MISSING. Do not mark it.
    // (This is a symptom, not the cure: a program that runs out of levels is
    // mis-parameterised. The mark just stops claiming otherwise.)
    auto hasRoomToRescale = [&](mlir::Operation *op) {
      return operandLimbs(op) > 1u;
    };

    // TAG THE STATICALLY-KNOWN NO-OPS, so the edge builder can see THROUGH them.
    //
    // Declining to mark such an op is right (there is no trace, so a proof cannot
    // exist) but it is only half the story. EmitHEVM drops every chain edge with an
    // unproved endpoint, so an unmarked op in the middle of the dataflow SEVERS the
    // chain: its producer's result becomes a `v` net nothing consumes and its
    // consumer's operand an `x` net nothing produces. Both are then endpoints the
    // client is asked to pin -- and it cannot, because they are interior values it
    // never sees. An honest run rejects with UNPINNED (observed on ToyAllOps: op8's
    // result and op12's operand, byte-identical because the op9 between them does
    // nothing).
    //
    // The cure is to BRIDGE rather than sever, which is sound only across ops that
    // are genuinely value-preserving. That is a compile-time fact and it is known
    // exactly here, so it is recorded here rather than re-derived downstream.
    //
    // Note the direction of risk: an extra edge can only make the verifier compare
    // two more values. If the bridge is right they bind (strictly more checking); if
    // it is wrong they conflict and the run rejects. It can never produce a false
    // ACCEPT -- so the danger of this attribute is false rejects, which is why it is
    // restricted to ops the limb model proves are identities.
    func.walk([&](mlir::Operation *op) {
      llvm::StringRef n = op->getName().getStringRef();
      bool identity = false;
      if (n == "ckks.rescalec") {
        // No prime left to drop: the runtime returns the operand untouched.
        identity = !hasRoomToRescale(op);
      } else if (n == "ckks.modswitchc") {
        // Same clamp the runtime applies ("never drop past level 0"): a zero drop,
        // or an operand already at one limb, leaves the ciphertext alone.
        unsigned d = 1u;
        if (auto a = op->getAttrOfType<mlir::IntegerAttr>("downFactor"))
          d = static_cast<unsigned>(a.getInt());
        identity = d == 0u || operandLimbs(op) <= 1u;
      } else if (n == "ckks.rotatec") {
        // Offset 0 is the IDENTITY automorphism: the runtime returns the operand
        // untouched and captures no trace, so a proof cannot exist. Marking it anyway
        // plans proofs that never arrive and the verifier is right to reject the set as
        // incomplete. Measured on Harris (a 3x3 stencil generates rotate(0) at i=j=0):
        // 4 planned ROTATE_OFF0 proofs, 0 artifacts, verify REJECT.
        if (auto a = op->getAttrOfType<mlir::DenseI64ArrayAttr>("offset"))
          identity = a.size() == 1 && a[0] == 0;
      }
      if (identity)
        op->setAttr("vfhe.identity", mlir::UnitAttr::get(op->getContext()));
    });

    // A PROGRAM relinearization under nP >= 2 special primes: the SPLIT multi-P
    // key-switch the bootstrap's EvalMod relin is already proved with, one board
    // family per role --
    //   MPKSD  digit di, every factor fi in [0, L+nP)   (aux di)
    //   MPKSC  component k, every factor fi             (aux k, part c<k>)
    //   MPRANGEX  the mod-down's X < P closer            (limb 0, q0's field)
    //   MPRANGED  digit di's range closer                (limb 0, q0's field)
    // at d = ceil(L / nP) digit groups, all at the multiply's op index, mod_count
    // L+nP (the factor count the prover is dispatched with). "_T1" marks it FUSED:
    // the boards read the multiply's own tensor (`t.0/t.1` into the combine, `t.2`
    // into the diagonal digit board), exactly as the single-P relin board does.
    auto emitMultiPRelin = [&](mlir::Operation *op, std::size_t modCount) {
      const unsigned L = static_cast<unsigned>(modCount);
      const unsigned nP = pCount;
      const unsigned d = (L + nP - 1u) / nP;
      const unsigned F = L + nP;
      const std::size_t bytes =
          (4u + F) * 8u + ::vfhe::layout_relin_multip(N, L, nP, d, 2).total_bytes +
          F * 8u + N * 8u;
      const std::string shape = "_L" + std::to_string(L) + "_P" + std::to_string(nP) +
                                "_D" + std::to_string(d);
      auto factorSlot = [&](unsigned fi) {
        return fi < L ? slotForLimb(fi) : slotForSpecial(fi - L, chainLimbs);
      };
      auto mark = [&](const char *kind, const std::string &key, unsigned limb) {
        builder.create<MarkOp>(
            op->getLoc(), op->getResult(0), builder.getStringAttr(kind),
            builder.getStringAttr(key),
            builder.getI64IntegerAttr(static_cast<int64_t>(bytes)),
            builder.getI64IntegerAttr(static_cast<int64_t>(limb)),
            builder.getI64IntegerAttr(static_cast<int64_t>(F)));
      };
      for (unsigned di = 0; di < d; ++di)
        for (unsigned fi = 0; fi < F; ++fi)
          mark("mpks_digit",
               "MPKSD" + shape + "_I" + std::to_string(di) + "_T1_LIMB_" +
                   std::to_string(fi) + "_" + factorSlot(fi),
               fi);
      for (unsigned k = 0; k < 2u; ++k)
        for (unsigned fi = 0; fi < F; ++fi)
          mark("mpks_combine",
               "MPKSC" + shape + "_T1_K" + std::to_string(k) + "_LIMB_" +
                   std::to_string(fi) + "_" + factorSlot(fi),
               fi);
      mark("mpks_range_x", "MPRANGEX" + shape + "_LIMB_0_" + slotForLimb(0), 0);
      for (unsigned di = 0; di < d; ++di)
        mark("mpks_range_d",
             "MPRANGED" + shape + "_I" + std::to_string(di) + "_LIMB_0_" +
                 slotForLimb(0),
             0);
    };

    func.walk([&](mlir::Operation *op) {
      llvm::StringRef opName = op->getName().getStringRef();
      const bool isMulOp = opName == "ckks.mulcc";
      const bool isAdd = markAdd && opName == "ckks.addcc";
      const bool isMul = markMul && isMulOp;
      const bool isRescale = markRescale && opName == "ckks.rescalec";
      // Relinearize has no standalone op -- the runtime folds it into mulcc
      // (relinearize_inplace after multiply). So a relin mark piggybacks on the
      // SAME ckks.mulcc op, independent of markMul, and is emitted IN ADDITION
      // to any mul marks (same op_index in the sidecar).
      const bool isRelin = markRelin && isMulOp;
      // Rotate (ckks.rotatec) is a standalone key-switch op (automorphism +
      // switch_key); proved with the same circuit as relin but no multiply prefix.
      // ...but never for a statically-known identity: no trace is captured, so the
      // planned proof could not exist (same rule the rescale path applies via
      // hasRoomToRescale).
      const bool isRotate = markRotate && opName == "ckks.rotatec" &&
                            !op->hasAttr("vfhe.identity");
      // Plaintext ops: pointwise multiply / add by a public plaintext. Standalone
      // ops with their own opcode (mulcp/addcp); proved with prove_plainop.
      const bool isMulcp = markMulcp && opName == "ckks.mulcp";
      const bool isAddcp = markAddcp && opName == "ckks.addcp";
      // Pointwise per-limb negation (opcode 2). Same CRT-respecting shape as
      // addcc, so it is a region member and needs its own board/trace.
      const bool isNegate = markNegate && opName == "ckks.negatec";
      // Limb truncation (opcode 4). modCount below is the RESULT limb count, i.e.
      // the SURVIVING limbs -- one proof each, exactly the set the board binds.
      const bool isModswitch = markModswitch && opName == "ckks.modswitchc";
      // Bootstrap: a FAMILY mark, not a board. See markBootstrap in Passes.td —
      // the sub-boards are enumerated by the runtime from the bootstrapping
      // parameters, so all this mark carries is the op's existence and its level.
      const bool isBootstrap = markBootstrap && opName == "ckks.bootstrapc";
      if (!isAdd && !isMul && !isRescale && !isRelin && !isRotate && !isMulcp &&
          !isAddcp && !isNegate && !isModswitch && !isBootstrap)
        return;
      if (op->getNumResults() != 1) return;

      auto polyTy = op->getResult(0)
                        .getType()
                        .dyn_cast<hecate::ckks::PolyTypeInterface>();
      if (!polyTy) return;
      const unsigned numPoly = polyTy.getNumPoly();
      // modCount is the RESULT limb count, from the forward model above. For
      // rescale that is the number of SURVIVING limbs (one fewer than the
      // operand); the proof fires once per surviving limb, mirroring the runtime
      // dispatch.
      auto lit = limbsOf.find(op->getResult(0));
      const unsigned resultLimbs = lit != limbsOf.end() ? lit->second : chainLimbs;
      const std::size_t modCount = static_cast<std::size_t>(resultLimbs);

      builder.setInsertionPointAfter(op);
      // Emit one mark per base limb, all sharing the same trace buffer size.
      auto emitMarks = [&](const char *kindStr, const char *keyPrefix,
                           std::size_t bytes) {
        const auto kindAttr = builder.getStringAttr(kindStr);
        const auto bytesAttr =
            builder.getI64IntegerAttr(static_cast<int64_t>(bytes));
        const auto modCountAttr =
            builder.getI64IntegerAttr(static_cast<int64_t>(modCount));
        for (unsigned limb = 0; limb < modCount; ++limb) {
          llvm::SmallString<48> key;
          llvm::raw_svector_ostream os(key);
          os << keyPrefix << limb << "_" << slotForLimb(limb);
          builder.create<MarkOp>(
              op->getLoc(), op->getResult(0), kindAttr,
              builder.getStringAttr(key), bytesAttr,
              builder.getI64IntegerAttr(static_cast<int64_t>(limb)), modCountAttr);
        }
      };

      if (isBootstrap) {
        // ONE mark, no per-limb expansion and no board: "BOOTSTRAP_FAMILY" carries
        // no _LIMB_ token, so crs_field_slot_from_topology_key returns empty and
        // build_crs_plan skips it — deliberately. The real keys arrive from
        // vfhe_crs_plan_gen's runtime expansion; this row exists so the sidecar
        // has an op_index for the bootstrap to anchor its sub-proofs to.
        builder.create<MarkOp>(
            op->getLoc(), op->getResult(0), builder.getStringAttr("bootstrap"),
            builder.getStringAttr("BOOTSTRAP_FAMILY"),
            builder.getI64IntegerAttr(0), builder.getI64IntegerAttr(0),
            builder.getI64IntegerAttr(static_cast<int64_t>(modCount)));
      }
      if (isAdd) {
        ::vfhe::TraceParams params{N, modCount, 0};
        emitMarks("add", "ADD_LIMB_",
                  ::vfhe::layout_add(params, numPoly).total_bytes);
      } else if (isRescale && hasRoomToRescale(op)) {
        // Rescale drops one limb: the trace buffer is sized by the OPERAND's
        // limb count (modCount + 1), since it holds the pre-rescale operand and
        // the dropped-limb (i)NTT scratch.
        ::vfhe::TraceParams params{N, modCount + 1, 0};
        // The board's RnsDigitBinding is as wide as the DROPPED prime, which is
        // the operand's top limb (index modCount -- the operand has modCount+1).
        // Carry that width in the key so the crs id separates rescales that drop
        // primes of different widths: they are different R1CS, and the binding's
        // free wrap means the width alone bounds the integer it recomposes. See
        // crs_bootstrap_variant / rns_binding_u_bits in CrsPlan.h.
        const std::uint32_t rsUBits = ::vfhe::rns_binding_u_bits(
            ::vfhe::catalog_prime_for_slot(slotForLimb(modCount)));
        // ...and the dropped slot ITSELF (_D<slot>, CrsPlan.h rescale_drop_token):
        // the board bakes q_last as its centering threshold and range bound, so the
        // prime, not just its width, is part of the board's identity -- and this
        // token is how a trace-free keygen learns which prime that is.
        const std::string rsPrefix =
            "RESCALE_U" + std::to_string(rsUBits) +
            ::vfhe::rescale_drop_token(slotForLimb(modCount)) + "_LIMB_";
        emitMarks("rescale", rsPrefix.c_str(),
                  ::vfhe::layout_rescale(params, numPoly).total_bytes);
      }
      if (isNegate) {
        ::vfhe::TraceParams nparams{N, modCount, 0};
        emitMarks("negate", "NEG_LIMB_",
                  ::vfhe::layout_negate(nparams, numPoly).total_bytes);
      }
      if (isModswitch) {
        ::vfhe::TraceParams sparams{N, modCount, 0};
        emitMarks("modswitch", "MODSWITCH_LIMB_",
                  ::vfhe::layout_modswitch(sparams, numPoly).total_bytes);
      }
      // Plaintext ops: operand ct + 1 plaintext poly + result ct (layout_plainop).
      // One mark per limb; the runtime remaps each limb to its actual prime slot
      // (so limb 0 on a 60-bit-q0 chain proves on the big-int path).
      if (isMulcp || isAddcp) {
        ::vfhe::TraceParams pparams{N, modCount, 0};
        const std::size_t pbytes =
            ::vfhe::layout_plainop(pparams, numPoly).total_bytes;
        if (isMulcp) emitMarks("mulcp", "PMUL_LIMB_", pbytes);
        if (isAddcp) emitMarks("addcp", "PADD_LIMB_", pbytes);
      }
      // mulcc carries the multiply and (fused) relin. When relin is marked the
      // runtime captures both into ONE combined buffer = [layout_mul][layout_relin],
      // so EVERY mark at this op_index must advertise the combined size.
      if (isMul || isRelin) {
        ::vfhe::TraceParams mparams{N, modCount, 0};
        const std::size_t mul_bytes =
            ::vfhe::layout_mul(mparams, numPoly, numPoly).total_bytes;
        std::size_t relin_bytes = 0;
        if (isRelin) {
          ::vfhe::TraceParams rparams{N, modCount, 1};
          relin_bytes = ::vfhe::layout_relin(rparams, numPoly).total_bytes;
        }
        const std::size_t combined = mul_bytes + relin_bytes;
        if (isMul) emitMarks("mul", "MUL_LIMB_", combined);
        if (isRelin && pCount >= 2u) {
          emitMultiPRelin(op, modCount);
        } else if (isRelin) {
          // One relin mark per base limb (factor i in field q_i)...
          emitMarks("relin", "RELIN_LIMB_", combined);
          // ...plus one for the special prime P (factor index modCount). Its
          // limb_index is 0 so the sink never skips it; the P-factor circuit is
          // selected by the role-P catalog slot, not the limb_index.
          llvm::SmallString<48> pkey;
          llvm::raw_svector_ostream os(pkey);
          os << "RELIN_LIMB_" << modCount << "_" << pSlot;
          builder.create<MarkOp>(
              op->getLoc(), op->getResult(0), builder.getStringAttr("relin"),
              builder.getStringAttr(pkey),
              builder.getI64IntegerAttr(static_cast<int64_t>(combined)),
              builder.getI64IntegerAttr(0),
              builder.getI64IntegerAttr(static_cast<int64_t>(modCount)));
        }
      }
      // Rotate: standalone key-switch (no multiply prefix), proved with the relin
      // circuit. Buffer is sized by layout_relin alone. The rotation OFFSET is a
      // public determinant of the output automorphism permutation, so it is baked
      // into the topology_key ("ROTATE_OFF<token>_LIMB_...") and thus the rotate
      // crs_id — the prover rebuilds the permutation from it with no trace (see
      // CrsPlan.h make_rotate_offset_token + pbgen::lattigo_rotate_index).
      if (isRotate && pCount >= 2u) {
        // Not planned as a multi-P split yet (no program in the multi-P regimes
        // rotates). Emitting the single-P marks keeps it FAIL-CLOSED: the runtime
        // cannot trace a single-P rotate at nP >= 2, so the planned boards arrive
        // as MISSING rather than the op going unplanned.
        op->emitWarning("vfhe: rotate under --vfhe-p-count >= 2 is planned as the "
                        "single-P board, which the multi-P runtime cannot produce; "
                        "verification will report it MISSING");
      }
      if (isRotate) {
        std::int64_t rotOffset = 0;
        if (auto rc = mlir::dyn_cast<hecate::ckks::RotateCOp>(op))
          if (!rc.getOffset().empty()) rotOffset = rc.getOffset()[0];
        const std::string rotPrefix =
            "ROTATE_OFF" + ::vfhe::make_rotate_offset_token(rotOffset) + "_LIMB_";
        ::vfhe::TraceParams rparams{N, modCount, 1};
        const std::size_t rbytes = ::vfhe::layout_relin(rparams, numPoly).total_bytes;
        emitMarks("rotate", rotPrefix.c_str(), rbytes);  // L base limbs (factor i in q_i)
        // + the special prime P factor (index modCount; limb_index 0 = never skipped).
        llvm::SmallString<64> pkey;
        llvm::raw_svector_ostream os(pkey);
        os << rotPrefix << modCount << "_" << pSlot;
        builder.create<MarkOp>(
            op->getLoc(), op->getResult(0), builder.getStringAttr("rotate"),
            builder.getStringAttr(pkey),
            builder.getI64IntegerAttr(static_cast<int64_t>(rbytes)),
            builder.getI64IntegerAttr(0),
            builder.getI64IntegerAttr(static_cast<int64_t>(modCount)));
      }
    });
  }
};

} // namespace
} // namespace vfhe
} // namespace hecate
