// CanonicalizePointwiseOrder — vFHE pre-pass that rewrites semantically
// identical additive op chains into ONE canonical order.
//
// The region/CRS-key identity built downstream (BuildVFHERegions) is the ORDERED
// sequence of a region's member op_kinds, so two regions that compute the same
// thing in a different op order hash to different keys and each pays for its own
// CRS. The classic case is an addition chain: `x + a + p + b` may reach CKKS as
//
//     (add, addcp, add)   %1 = addcc(%x, %a); %2 = addcp(%1, %p); %3 = addcc(%2, %b)
//
// or as
//
//     (addcp, add, add)   %1 = addcp(%x, %p); %2 = addcc(%1, %a); %3 = addcc(%2, %b)
//
// depending only on how the source happened to be written. Addition is
// associative and commutative, so the two chains are the same function of the
// same wires — but they are two distinct region shapes, two distinct keys, and
// therefore no reuse between them.
//
// This pass picks the second form as canonical: within a maximal chain of
// ciphertext additions, the plaintext addends (ckks.addcp) are applied FIRST, in
// their original relative order, followed by the ciphertext addends (ckks.addcc),
// also in their original relative order. Both examples above become
// (addcp, add, add) and share one region key.
//
// Why only the additive family. Addition preserves both the level and the scale
// of the running value, so every wire along the chain is interchangeable and a
// plaintext addend keeps meeting a ciphertext at exactly the scale it was encoded
// for. The multiplicative family (mulcp/mulcc) is NOT reorderable here: mulcp
// multiplies scales, so hoisting it would change the scale of every intermediate
// and invalidate the rescale placement that scale management already committed
// to. mulcp/mulcc therefore terminate an additive chain like any other op.
//
// Runs BEFORE mark-vfhe-traces, so there are no vfhe.mark ops to keep in sync;
// the marks are attached to the already-canonical order.

#include "hecate/Dialect/CKKS/IR/CKKSOps.h"
#include "hecate/Dialect/CKKS/IR/PolyTypeInterface.h"
#include "hecate/Dialect/vFHE/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <iterator>

namespace hecate {
namespace vfhe {

#define GEN_PASS_DEF_CANONICALIZEPOINTWISEORDER
#include "hecate/Dialect/vFHE/Transforms/Passes.h.inc"

namespace {

// A ciphertext value carries more than one polynomial; plaintexts carry one.
inline bool isCiphertext(mlir::Value v) {
  auto pt = v.getType().dyn_cast<hecate::ckks::PolyTypeInterface>();
  return pt && pt.getNumPoly() > 1;
}

// One addition applied to the running chain value.
struct Link {
  mlir::Operation *op = nullptr;  // ckks.addcc or ckks.addcp
  bool plain = false;             // true => ckks.addcp
  unsigned ctIdx = 0;             // operand index holding the INCOMING chain value
};

// A maximal path of additions: input -> links[0] -> links[1] -> ... -> output.
// Every link's other addend ("side operand") is a value produced outside the
// chain, so the links can be applied in any order.
struct Chain {
  llvm::SmallVector<Link, 4> links;
};

struct CanonicalizePointwiseOrderPass
    : public impl::CanonicalizePointwiseOrderBase<
          CanonicalizePointwiseOrderPass> {
  using impl::CanonicalizePointwiseOrderBase<
      CanonicalizePointwiseOrderPass>::CanonicalizePointwiseOrderBase;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    // Snapshot the blocks first: canonicalizing moves ops within a block, which
    // is not safe to do while a walk is iterating that block. Blocks themselves
    // are never created or destroyed here, so the list stays valid.
    llvm::SmallVector<mlir::Block *, 8> blocks;
    func->walk([&](mlir::Block *block) { blocks.push_back(block); });
    for (mlir::Block *block : blocks) runOnBlock(block);
  }

  // ---- Chain discovery -----------------------------------------------------
  //
  // Scan the block once in program order, growing chains forward. An addition
  // extends an open chain iff it consumes that chain's current tail value AND
  // that value has no other user — if anything else observes the intermediate,
  // rewriting the chain would change what it observes, so the chain ends there
  // and a new one starts.
  void runOnBlock(mlir::Block *block) {
    llvm::DenseMap<mlir::Value, unsigned> tailOf;  // tail value -> chain index
    llvm::SmallVector<Chain, 8> chains;

    for (mlir::Operation &ref : *block) {
      mlir::Operation *op = &ref;
      const bool plain = mlir::isa<hecate::ckks::AddCPOp>(op);
      const bool cipher = mlir::isa<hecate::ckks::AddCCOp>(op);
      if (!plain && !cipher) continue;
      // (dst, lhs, rhs) -> one result. Anything else is not a shape we rewrite.
      if (op->getNumOperands() != 3 || op->getNumResults() != 1) continue;
      mlir::Value res = op->getResult(0);
      if (!isCiphertext(res)) continue;

      // Addends are operands 1/2; operand 0 is the destination-passing-style dst.
      // A ciphertext addend only counts when its type matches the result exactly:
      // every wire along a reorderable chain must be interchangeable, so any op
      // that changes numPoly or level is not a link.
      llvm::SmallVector<unsigned, 2> ctAddends;
      for (unsigned k = 1; k < 3; ++k) {
        mlir::Value v = op->getOperand(k);
        if (isCiphertext(v) && v.getType() == res.getType()) ctAddends.push_back(k);
      }
      // addcp adds one plaintext to one ciphertext; addcc adds two ciphertexts.
      if (ctAddends.size() != (plain ? 1u : 2u)) continue;

      int contChain = -1;
      unsigned contIdx = 0;
      for (unsigned k : ctAddends) {
        mlir::Value v = op->getOperand(k);
        auto it = tailOf.find(v);
        if (it == tailOf.end() || !v.hasOneUse()) continue;
        contChain = static_cast<int>(it->second);
        contIdx = k;
        tailOf.erase(it);
        break;
      }

      if (contChain < 0) {
        // Open a new chain. For addcc either ciphertext could serve as the base;
        // taking the first operand is arbitrary but deterministic, and the other
        // becomes this link's side operand.
        contChain = static_cast<int>(chains.size());
        contIdx = ctAddends.front();
        chains.push_back(Chain{});
      }
      chains[contChain].links.push_back(Link{op, plain, contIdx});
      tailOf[res] = static_cast<unsigned>(contChain);
    }

    for (Chain &chain : chains)
      if (needsReorder(chain)) canonicalize(chain);
  }

  // Canonical == every addcp precedes every addcc.
  static bool needsReorder(const Chain &chain) {
    if (chain.links.size() < 2) return false;
    bool seenCipher = false;
    for (const Link &l : chain.links) {
      if (!l.plain) seenCipher = true;
      else if (seenCipher) return true;
    }
    return false;
  }

  void canonicalize(const Chain &chain) {
    // Stable partition: plaintext addends first, then ciphertext addends.
    llvm::SmallVector<Link, 8> ord;
    ord.reserve(chain.links.size());
    for (const Link &l : chain.links)
      if (l.plain) ord.push_back(l);
    for (const Link &l : chain.links)
      if (!l.plain) ord.push_back(l);

    const Link &head = chain.links.front();
    // Read the chain input LIVE rather than from discovery: an earlier chain in
    // this block may already have re-pointed this operand at its own new output.
    mlir::Value input = head.op->getOperand(head.ctIdx);

    mlir::Operation *oldTail = chain.links.back().op;
    mlir::Value oldOut = oldTail->getResult(0);
    // Snapshot the chain output's consumers BEFORE rewiring. Every use of oldOut
    // right now is external (the chain ends at it), but once rewired oldOut may
    // be an interior wire feeding another link — at which point a blanket
    // replaceAllUsesWith would fold the chain onto itself.
    llvm::SmallVector<mlir::OpOperand *, 4> exits;
    for (mlir::OpOperand &use : oldOut.getUses()) exits.push_back(&use);

    mlir::Value cur = input;
    for (const Link &l : ord) {
      l.op->setOperand(l.ctIdx, cur);
      cur = l.op->getResult(0);
    }
    if (cur != oldOut)
      for (mlir::OpOperand *use : exits) use->set(cur);

    // Re-seat the ops in the new dependence order, ending where the old tail
    // stood. Links only ever move LATER, never past the old tail, so every side
    // operand and the chain input still dominates its use, and every consumer of
    // the chain output still follows its definition.
    mlir::Block *blk = oldTail->getBlock();
    mlir::Block::iterator after = std::next(mlir::Block::iterator(oldTail));
    for (const Link &l : ord) l.op->moveBefore(blk, after);

    ++numChainsCanonicalized;
    numOpsReordered += ord.size();
  }
};

}  // namespace
}  // namespace vfhe
}  // namespace hecate
