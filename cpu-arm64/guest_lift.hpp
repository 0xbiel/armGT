#pragma once
// Reading and ordering rules shared by the block recompiler (recompile.cpp) and the function
// fuser (fuse.cpp). Both must treat guest memory exactly alike.
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
struct Text {
    uint64_t address;
    llvm::ArrayRef<uint8_t> bytes;
};

size_t ReadCode(size_t pc, uint8_t* output, size_t requested, void* opaque) {
    const auto& text = *static_cast<const Text*>(opaque);
    if (pc < text.address || pc - text.address >= text.bytes.size()) return 0;
    const size_t offset = pc - text.address;
    const auto count = std::min(requested, text.bytes.size() - offset);
    std::memcpy(output, text.bytes.data() + offset, count);
    return count;
}

// Rellume ThreadState offset of RSP (rip 0, rax 8, rcx 16, rdx 24, rbx 32, rsp 40).
constexpr uint64_t kRspStateOffset = 40;

// Values that are the running thread's current RSP plus constant offsets: a load of the
// RSP state slot, then only constant GEPs/adds/subs/ands, int<->ptr casts, and phis/selects
// whose every input is such a value. Computed as a greatest fixed point so loop phis work.
llvm::DenseSet<llvm::Value*> OwnStackValues(llvm::Function& fn) {
    using namespace llvm;
    if (fn.arg_size() != 1) return {};
    Argument* state = fn.getArg(0);
    auto is_rsp_slot = [&](Value* ptr) {
        ptr = ptr->stripPointerCasts();
        auto* gep = dyn_cast<GetElementPtrInst>(ptr);
        if (!gep || gep->getPointerOperand() != state || gep->getNumIndices() != 1) return false;
        auto* c = dyn_cast<ConstantInt>(gep->getOperand(1));
        return c && gep->getSourceElementType()->isIntegerTy(8) && c->getZExtValue() == kRspStateOffset;
    };
    DenseSet<Value*> set;
    std::vector<Instruction*> candidates;
    for (auto& block : fn) {
        for (auto& inst : block) {
            bool candidate = false;
            if (auto* load = dyn_cast<LoadInst>(&inst)) {
                candidate = load->getPointerAddressSpace() == 1 && load->getType()->isIntegerTy(64) &&
                            is_rsp_slot(load->getPointerOperand());
            } else if (auto* gep = dyn_cast<GetElementPtrInst>(&inst)) {
                candidate = gep->getPointerAddressSpace() == 0 && gep->hasAllConstantIndices();
            } else if (auto* bin = dyn_cast<BinaryOperator>(&inst)) {
                const auto op = bin->getOpcode();
                candidate = bin->getType()->isIntegerTy(64) &&
                            (op == Instruction::Add || op == Instruction::Sub || op == Instruction::And) &&
                            (isa<ConstantInt>(bin->getOperand(1)) ||
                             (op != Instruction::Sub && isa<ConstantInt>(bin->getOperand(0))));
            } else if (isa<IntToPtrInst>(&inst) || isa<PtrToIntInst>(&inst) || isa<PHINode>(&inst) ||
                       isa<SelectInst>(&inst)) {
                candidate = inst.getType()->isIntegerTy(64) || inst.getType()->isPointerTy();
            }
            if (candidate) {
                set.insert(&inst);
                candidates.push_back(&inst);
            }
        }
    }
    auto holds = [&](Instruction* inst) {
        if (isa<LoadInst>(inst)) return true;
        if (auto* gep = dyn_cast<GetElementPtrInst>(inst)) return set.contains(gep->getPointerOperand());
        if (auto* bin = dyn_cast<BinaryOperator>(inst)) {
            Value* other = isa<ConstantInt>(bin->getOperand(1)) ? bin->getOperand(0) : bin->getOperand(1);
            return set.contains(other);
        }
        if (isa<IntToPtrInst>(inst) || isa<PtrToIntInst>(inst)) return set.contains(inst->getOperand(0));
        if (auto* phi = dyn_cast<PHINode>(inst)) {
            return llvm::all_of(phi->incoming_values(), [&](Value* v) { return set.contains(v); });
        }
        if (auto* sel = dyn_cast<SelectInst>(inst)) {
            return set.contains(sel->getTrueValue()) && set.contains(sel->getFalseValue());
        }
        return false;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (auto* inst : candidates) {
            if (set.contains(inst) && !holds(inst)) {
                set.erase(inst);
                changed = true;
            }
        }
    }
    return set;
}

// A PS4 label may change on a different CPU or on the GPU. Keep guest loads observable and order
// the following reads. Order earlier writes before stores. With private_stack_stores, a store to
// the running thread's own stack (current RSP plus a constant) skips the release fence.
void OrderGuestMemory(llvm::Function& lifted_fn, bool private_stack_stores, uint64_t& stat_loads,
                      uint64_t& stat_stores, uint64_t& stat_stack_stores) {
    llvm::DenseSet<llvm::Value*> own_stack;
    if (private_stack_stores) own_stack = OwnStackValues(lifted_fn);
    for (auto& block : lifted_fn) {
        for (auto& inst : llvm::make_early_inc_range(block)) {
            if (auto* load = llvm::dyn_cast<llvm::LoadInst>(&inst);
                load && !load->getPointerAddressSpace() && !load->isAtomic()) {
                ++stat_loads;
                load->setVolatile(true);
                // Byte accesses are always naturally aligned, even in packed guest data.
                if (load->getType()->isIntegerTy(8))
                    load->setAtomic(llvm::AtomicOrdering::Acquire);
                else
                    llvm::IRBuilder<>(load->getNextNode()).CreateFence(llvm::AtomicOrdering::Acquire);
            } else if (auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst);
                       store && !store->getPointerAddressSpace() && !store->isAtomic()) {
                ++stat_stores;
                store->setVolatile(true);
                if (own_stack.contains(store->getPointerOperand())) {
                    ++stat_stack_stores;
                    continue;
                }
                if (store->getValueOperand()->getType()->isIntegerTy(8))
                    store->setAtomic(llvm::AtomicOrdering::Release);
                else
                    llvm::IRBuilder<>(store).CreateFence(llvm::AtomicOrdering::Release);
            }
        }
    }
}
}  // namespace
