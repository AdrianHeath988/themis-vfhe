
//===- Bufferize.cpp - Bufferization for Arith ops ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hecate/Dialect/Earth/Analysis/CandidateAnalysis.h"
#include "hecate/Dialect/Earth/Analysis/ScaleManagementUnit.h"
#include "hecate/Dialect/Earth/IR/EarthOps.h"
#include "hecate/Dialect/Earth/IR/HEParameterInterface.h"
#include "hecate/Dialect/Earth/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

namespace hecate {
namespace earth {
#define GEN_PASS_DEF_EARLYMODSWITCH
#include "hecate/Dialect/Earth/Transforms/Passes.h.inc"
} // namespace earth
} // namespace hecate
  //
#define DEBUG_TYPE "hecate_em"

using namespace mlir;

namespace {
/// Pass to bufferize Arith ops.
struct EarlyModswitchPass
    : public hecate::earth::impl::EarlyModswitchBase<EarlyModswitchPass> {
  EarlyModswitchPass() {}

  EarlyModswitchPass(hecate::earth::EarlyModswitchOptions ops) {
    this->cost_aware = ops.cost_aware;
  }

  void runOnOperation() override {
    /* llvm::errs() << __FILE__ << " : " << __LINE__ << '\n'; */
    auto func = getOperation();
    markAnalysesPreserved<hecate::ScaleManagementUnit>();
    markAnalysesPreserved<hecate::CandidateAnalysis>();

    mlir::OpBuilder builder(func);
    mlir::IRRewriter rewriter(builder);

    SmallVector<mlir::Type, 4> inputTypes;
    auto &&bb = func.getBody().getBlocks().front();
    for (auto iter = bb.rbegin(); iter != bb.rend(); ++iter) {
      if (auto op = dyn_cast<hecate::earth::HEScaleOpInterface>(*iter)) {
        applyEarlyModswitch(func, op);
      } else if (auto forOp = dyn_cast<mlir::scf::ForOp>(*iter)) {
        applyEarlyModswitchToLoop(func, forOp);
      }
    }
    /* llvm::errs() << __FILE__ << " : " << __LINE__ << '\n'; */
  }

  // Hoisting a result modswitch onto the operands DUPLICATES it, once per operand,
  // so walking a chain of binary ops backwards fans a single modswitch out to every
  // leaf. That trade wins in plain FHE -- a modswitch is tens of microseconds and
  // every downstream op then runs on fewer limbs -- which is why this pass used to
  // take it unconditionally. Under --enable-vfhe the currency changes: a modswitch
  // is a SNARK proof per limb, so the fan-out multiplies the proof count instead
  // (on the 128-term flooding tail of the Cascudo benchmark, 1 modswitch became 130
  // and cost 512 of the run's 533 proofs). Consult the profiled table rather than
  // assuming; `earth.modswitch_single` in the ckks-config carries the cost that
  // decides it, so the same code does the FHE-cheap and the proof-expensive thing
  // depending only on the profile it is given.
  bool isBeneficialToHoist(hecate::earth::HEScaleOpInterface &op,
                           uint64_t minModFactor) {
    // Opt-in: without --cost-aware this pass keeps EVA's unconditional hoist,
    // so every existing (non-vFHE) pipeline compiles exactly as before.
    if (!cost_aware)
      return true;

    // Absorbed into an existing modswitch: downFactor grows, the count does not.
    if (dyn_cast<hecate::earth::ModswitchOp>(op.getOperation()))
      return true;

    auto pop = dyn_cast<hecate::earth::HEProfInterface>(op.getOperation());
    if (!pop)
      return true; // No profile for this op -- keep the historical behaviour.

    auto latTab = hecate::earth::EarthDialect::getLatencyTable();
    auto found = latTab.find("earth.modswitch_single");
    if (found == latTab.end() || found->second.empty())
      return true;
    auto &msTab = found->second;
    auto msCost = [&msTab](int64_t level) -> int64_t {
      if (level < 0)
        level = 0;
      return msTab[std::min<size_t>((size_t)level, msTab.size() - 1)];
    };

    auto initAttr = op->getParentOfType<mlir::func::FuncOp>()
                        ->getAttrOfType<mlir::IntegerAttr>("init_level");
    if (!initAttr)
      return true; // getCipherLevel() needs it; without it there is nothing to weigh.
    const int64_t initLevel = initAttr.getInt();

    // Added: one new modswitch per ciphertext operand, priced at that operand's
    // live level (cipher level counts remaining limbs, so deeper = cheaper).
    int64_t added = 0;
    for (unsigned i = 0, e = op->getNumOperands(); i < e; ++i) {
      if (!op.isOperandCipher(i))
        continue;
      added += msCost(initLevel - (int64_t)op.getOperandLevel(i));
    }

    // Removed: a user modswitch whose downFactor this move fully consumes goes away.
    int64_t removed = 0;
    for (auto res : op->getResults())
      for (auto &&user : res.getUsers())
        if (auto uop = dyn_cast<hecate::earth::ModswitchOp>(user))
          if (uop.getDownFactor() == minModFactor)
            removed += msCost(initLevel - (int64_t)op.getRescaleLevel());

    // Saved: this op itself now runs minModFactor levels lower, on fewer limbs.
    // getLatencyOf() indexes the profile table straight, and that table is only
    // levelUpperBound+1 long, so an unclamped cipher level reads off the end.
    const int64_t maxLvl = hecate::earth::EarthDialect::levelUpperBound;
    auto clamp = [maxLvl](int64_t l) {
      return std::min<int64_t>(std::max<int64_t>(l, 0), maxLvl);
    };
    const int64_t cur = clamp((int64_t)pop.getCipherLevel());
    const int64_t lowered = clamp(cur - (int64_t)minModFactor);
    const int64_t saved =
        ((int64_t)pop.getLatencyOf(cur) - (int64_t)pop.getLatencyOf(lowered)) *
        (int64_t)pop.getNum();

    return (added - removed) < saved;
  }

  void applyEarlyModswitch(func::FuncOp func,
                           hecate::earth::HEScaleOpInterface &op) {

    mlir::OpBuilder builder(func);
    mlir::IRRewriter rewriter(builder);
    // Skip the bootstrapping operation
    if (auto oop = dyn_cast<hecate::earth::BootstrapOp>(op.getOperation())) {
      builder.setInsertionPoint(oop);
      auto v = oop->getOperand(0);
      auto level_diff = hecate::earth::EarthDialect::bootstrapLevelUpperBound -
                        hecate::earth::EarthDialect::bootstrapLevelLowerBound -
                        op.getOperandLevel(0);
      oop->setOperand(0, builder.create<hecate::earth::ModswitchOp>(
                             op->getLoc(), v, level_diff));
      return; // Go to next operation
    }

    // Gather the users and finds the minimum "downFactor"
    /* for (auto res : op->getResults()) { */
    uint64_t minModFactor = -1;
    for (auto res : op->getResults()) {
      for (auto &&oper : res.getUses()) {
        if (auto oop = dyn_cast<hecate::earth::ModswitchOp>(oper.getOwner())) {
          minModFactor = std::min(minModFactor, oop.getDownFactor());
        } else {
          minModFactor = 0;
        }
      }

      // Check that every user needs the "downFactor"ed level
      if (!minModFactor) {
        continue; // Go to next operation
      }
    }

    
    if (!isBeneficialToHoist(op, minModFactor))
      return; // Leave the modswitch where it is

    // Move the modswitch
    if (auto oop = dyn_cast<hecate::earth::ModswitchOp>(op.getOperation())) {
      // Modswitch movement can be absorbed into modswitch
      oop.setDownFactor(oop.getDownFactor() + minModFactor);
      auto tt = oop.getType().dyn_cast<RankedTensorType>();
      oop.getResult().setType(RankedTensorType::get(
          tt.getShape(),
          tt.getElementType()
              .dyn_cast<hecate::earth::HEScaleTypeInterface>()
              .switchLevel(op.getRescaleLevel() + minModFactor)));
    } else {
      // Modswitch is moved to the operands
      for (int i = 0; i < op->getNumOperands(); i++) {
        auto oper = op->getOperand(i);
        builder.setInsertionPoint(op);
        auto newOper = builder.create<hecate::earth::ModswitchOp>(
            op->getLoc(), oper, minModFactor);
        op->setOperand(i, newOper);
      }
      for (auto res : op->getResults()) {
        res.setType(hecate::earth::getScaleType(res).switchLevel(
            hecate::earth::getScaleType(res).getLevel() + minModFactor));
      }
    }

    // Change the user modswitch downFactors
    for (auto res : op->getResults()) {
      for (auto &&oper : res.getUsers()) {
        if (auto oop = dyn_cast<hecate::earth::ModswitchOp>(oper)) {
          oop.setDownFactor(oop.getDownFactor() - minModFactor);
        }
      }
    }
  }

  void applyEarlyModswitchToLoop(func::FuncOp func, mlir::scf::ForOp &forOp) {

    mlir::OpBuilder builder(func);
    mlir::IRRewriter rewriter(builder);
    auto &&forBody = forOp.getBody();
    for (auto iiter = forBody->rbegin(); iiter != forBody->rend(); ++iiter) {
      if (auto op = dyn_cast<hecate::earth::HEScaleOpInterface>(*iiter)) {
        applyEarlyModswitch(func, op);
      } else if (auto forOp = dyn_cast<mlir::scf::ForOp>(*iiter)) {
        applyEarlyModswitchToLoop(func, forOp);
      }
    }
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hecate::earth::EarthDialect>();
    registry.insert<scf::SCFDialect>();
  }
};
} // namespace
