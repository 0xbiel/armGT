// armgt-fuse SPEC GUEST.elf VEC.bc OUT.o
//
// The stage compiles a guest function as many small native functions that hand registers to each
// other through ThreadState. This joins the pieces of one guest function back together and keeps
// guest registers in host registers between them. The pieces themselves are the same: Rellume's
// lifting plus the C++ lowerings in VEC.bc. fuse_stage.py writes SPEC.
#include "aot_state.hpp"
#include "guest_lift.hpp"
#include <llvm/BinaryFormat/ELF.h>
#include <llvm/IR/Module.h>
#include <llvm/Object/ELF.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/TargetSelect.h>
#include <rellume/rellume.h>
#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/ADT/BitVector.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <fstream>
#include <map>
#include <sstream>
#include <chrono>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Transforms/Utils/ModuleUtils.h>
#include <llvm/Analysis/ValueTracking.h>

using namespace llvm;
namespace {
constexpr unsigned kHostStackLimit = offsetof(ThreadState, host);
constexpr unsigned kSlots = 58;  // pc, 16 gpr, 7 flag bytes, fs, gs, 16 xmm, 16 ymm high
using Set = std::bitset<kSlots>;
struct Slot { unsigned offset, size; };
constexpr Slot SlotAt(unsigned i) {
    if (i < 17) return {i * 8, 8};
    if (i < 24) return {136 + i - 17, 1};
    if (i < 26) return {144 + (i - 24) * 8, 8};
    return {160 + (i - 26) * 16, 16};
}
int SlotOf(uint64_t offset) {
    if (offset < 136) return int(offset / 8);
    if (offset < 143) return int(17 + offset - 136);
    if (offset >= 144 && offset < 160) return int(24 + (offset - 144) / 8);
    if (offset >= 160 && offset < 672) return int(26 + (offset - 160) / 16);
    return -1;
}
Type* SlotType(LLVMContext& c, unsigned i) {
    const auto size = SlotAt(i).size;
    if (size == 16) return FixedVectorType::get(Type::getInt64Ty(c), 2);
    return Type::getIntNTy(c, size * 8);
}

// The constant offset of a pointer from the guest state, if it is one.
std::optional<uint64_t> StateOffset(Value* pointer, Value* state, const DataLayout& dl) {
    APInt offset(dl.getIndexTypeSizeInBits(pointer->getType()), 0);
    if (pointer->stripAndAccumulateConstantOffsets(dl, offset, true) != state) return {};
    return offset.getZExtValue();
}

struct Node {
    uint64_t pc = 0;
    Function* piece = nullptr;
    bool opaque = false, may_exit = false, call = false;
    Set reads, writes, must, live_in, dirty_in, dirty_out;
    std::set<uint64_t> next;               // constant continuations
    std::vector<uint64_t> table;           // known targets of an indirect jump
    std::set<Node*> successors, predecessors;
    Node* resume = nullptr;                // where a call's callee returns
    BasicBlock *block = nullptr, *after = nullptr;
};

// Split a state access into whole slots. Returns false when it is not a plain register access.
bool CoveredSlots(uint64_t offset, uint64_t size, SmallVectorImpl<unsigned>& out) {
    while (size) {
        const int slot = SlotOf(offset);
        if (slot < 0) return false;
        const auto [at, width] = SlotAt(unsigned(slot));
        const auto take = std::min<uint64_t>(size, at + width - offset);
        out.push_back(unsigned(slot));
        offset += take;
        size -= take;
    }
    return true;
}

Error Analyze(Node& n, const DataLayout& dl) {
    Function& f = *n.piece;
    Value* state = f.getArg(0);
    // Every use of the state pointer has to be a load, a store or a constant offset.
    SmallVector<Value*, 32> work{state};
    std::vector<Instruction*> accesses;
    while (!work.empty()) {
        Value* v = work.pop_back_val();
        for (User* user : v->users()) {
            auto* inst = dyn_cast<Instruction>(user);
            if (!inst) { n.opaque = true; continue; }
            if (auto* gep = dyn_cast<GetElementPtrInst>(inst); gep && gep->hasAllConstantIndices()) work.push_back(gep);
            else if (isa<AddrSpaceCastInst>(inst)) work.push_back(inst);
            else if (isa<LoadInst>(inst)) accesses.push_back(inst);
            else if (auto* st = dyn_cast<StoreInst>(inst); st && st->getPointerOperand() == v && st->getValueOperand() != v)
                accesses.push_back(inst);
            else n.opaque = true;
        }
    }
    std::vector<BasicBlock*> returns;
    for (auto& b : f) if (isa<ReturnInst>(b.getTerminator())) returns.push_back(&b);
    for (auto* inst : accesses) {
        if (n.opaque) break;
        auto* st = dyn_cast<StoreInst>(inst);
        Value* pointer = st ? st->getPointerOperand() : cast<LoadInst>(inst)->getPointerOperand();
        Type* type = st ? st->getValueOperand()->getType() : inst->getType();
        const auto offset = StateOffset(pointer, state, dl);
        const auto bits = dl.getTypeSizeInBits(type).getFixedValue();
        SmallVector<unsigned, 4> slots;
        if (!offset || (bits != 1 && bits % 8) || !CoveredSlots(*offset, (bits + 7) / 8, slots) ||
            (slots.size() > 1 && SlotAt(slots[0]).size == 16 && (*offset % 16 || bits % 128))) {
            n.opaque = true;
            break;
        }
        for (auto slot : slots) {
            const auto [at, width] = SlotAt(slot);
            const bool whole = *offset <= at && at + width <= *offset + (bits + 7) / 8;
            if (!st) { n.reads.set(slot); continue; }
            n.writes.set(slot);
            const bool always = inst->getParent() == &f.getEntryBlock() || (returns.size() == 1 && inst->getParent() == returns[0]);
            if (whole && always) n.must.set(slot);
            else if (!whole) n.reads.set(slot);
        }
    }
    if (n.opaque) {
        n.reads.reset(); n.writes.reset(); n.must.reset();
        return Error::success();
    }
    for (auto slot = 0u; slot < kSlots; ++slot) if (n.writes[slot] && !n.must[slot]) n.reads.set(slot);
    // Collect constant continuations: every value stored to pc.
    for (auto* inst : accesses) {
        auto* st = dyn_cast<StoreInst>(inst);
        if (!st || StateOffset(st->getPointerOperand(), state, dl) != 0) continue;
        SmallVector<Value*, 8> values{st->getValueOperand()};
        SmallPtrSet<Value*, 8> seen;
        while (!values.empty()) {
            auto* v = values.pop_back_val();
            if (!seen.insert(v).second) continue;
            if (auto* c = dyn_cast<ConstantInt>(v)) n.next.insert(c->getZExtValue());
            else if (auto* phi = dyn_cast<PHINode>(v)) for (auto& in : phi->incoming_values()) values.push_back(in);
            else if (auto* sel = dyn_cast<SelectInst>(v)) { values.push_back(sel->getTrueValue()); values.push_back(sel->getFalseValue()); }
            else n.may_exit = true;
        }
    }
    return Error::success();
}

Value* ReadSlots(IRBuilder<>& b, ArrayRef<AllocaInst*> regs, uint64_t offset, Type* type, const DataLayout& dl) {
    auto& c = b.getContext();
    if (type->isIntegerTy(1)) return b.CreateTrunc(ReadSlots(b, regs, offset, b.getInt8Ty(), dl), type);
    const unsigned bits = unsigned(dl.getTypeSizeInBits(type).getFixedValue()), bytes = bits / 8;
    const unsigned first = unsigned(SlotOf(offset));
    const auto [at, width] = SlotAt(first);
    auto load = [&](unsigned s) { return b.CreateLoad(SlotType(c, s), regs[s]); };
    auto finish = [&](Value* v) -> Value* {
        if (type->isPointerTy()) return b.CreateIntToPtr(v, type);
        return b.CreateBitCast(v, type);
    };
    if (width == 16) {
        if (bytes == 16) return finish(load(first));
        if (bytes > 16) {
            Value* v = PoisonValue::get(FixedVectorType::get(b.getInt128Ty(), bytes / 16));
            for (unsigned i = 0; i < bytes / 16; ++i)
                v = b.CreateInsertElement(v, b.CreateBitCast(load(first + i), b.getInt128Ty()), i);
            return b.CreateBitCast(v, type);
        }
        const unsigned lane = unsigned(offset - at);
        if (16 % bytes == 0 && lane % bytes == 0) {
            auto* v = b.CreateBitCast(load(first), FixedVectorType::get(b.getIntNTy(bits), 16 / bytes));
            return finish(b.CreateExtractElement(v, lane / bytes));
        }
        auto* v = b.CreateBitCast(load(first), b.getInt128Ty());
        return finish(b.CreateTrunc(b.CreateLShr(v, lane * 8), b.getIntNTy(bits)));
    }
    Value* v = b.getIntN(bits, 0);
    for (unsigned done = 0; done < bytes;) {
        const unsigned s = unsigned(SlotOf(offset + done));
        const auto [sa, sw] = SlotAt(s);
        const unsigned skip = unsigned(offset + done - sa), take = std::min(sw - skip, bytes - done);
        Value* part = load(s);
        if (skip) part = b.CreateLShr(part, skip * 8);
        part = b.CreateZExtOrTrunc(part, b.getIntNTy(take * 8));
        part = b.CreateZExt(part, b.getIntNTy(bits));
        v = b.CreateOr(v, done ? b.CreateShl(part, done * 8) : part);
        done += take;
    }
    return finish(v);
}

void WriteSlots(IRBuilder<>& b, ArrayRef<AllocaInst*> regs, uint64_t offset, Value* value, const DataLayout& dl) {
    auto& c = b.getContext();
    Type* type = value->getType();
    if (type->isIntegerTy(1)) { value = b.CreateZExt(value, b.getInt8Ty()); type = value->getType(); }
    const unsigned bits = unsigned(dl.getTypeSizeInBits(type).getFixedValue()), bytes = bits / 8;
    const unsigned first = unsigned(SlotOf(offset));
    const auto [at, width] = SlotAt(first);
    if (type->isPointerTy()) value = b.CreatePtrToInt(value, b.getIntNTy(bits));
    if (width == 16) {
        if (bytes == 16) { b.CreateStore(b.CreateBitCast(value, SlotType(c, first)), regs[first]); return; }
        if (bytes > 16) {
            auto* v = b.CreateBitCast(value, FixedVectorType::get(b.getInt128Ty(), bytes / 16));
            for (unsigned i = 0; i < bytes / 16; ++i)
                b.CreateStore(b.CreateBitCast(b.CreateExtractElement(v, i), SlotType(c, first + i)), regs[first + i]);
            return;
        }
        const unsigned lane = unsigned(offset - at);
        Value* old = b.CreateLoad(SlotType(c, first), regs[first]);
        if (16 % bytes == 0 && lane % bytes == 0) {
            auto* vt = FixedVectorType::get(b.getIntNTy(bits), 16 / bytes);
            auto* v = b.CreateInsertElement(b.CreateBitCast(old, vt), b.CreateBitCast(value, b.getIntNTy(bits)), lane / bytes);
            b.CreateStore(b.CreateBitCast(v, SlotType(c, first)), regs[first]);
            return;
        }
        auto* wide = b.getInt128Ty();
        auto mask = APInt::getBitsSet(128, lane * 8, lane * 8 + bits);
        auto* v = b.CreateAnd(b.CreateBitCast(old, wide), ConstantInt::get(wide, ~mask));
        v = b.CreateOr(v, b.CreateShl(b.CreateZExt(b.CreateBitCast(value, b.getIntNTy(bits)), wide), lane * 8));
        b.CreateStore(b.CreateBitCast(v, SlotType(c, first)), regs[first]);
        return;
    }
    value = b.CreateBitCast(value, b.getIntNTy(bits));
    for (unsigned done = 0; done < bytes;) {
        const unsigned s = unsigned(SlotOf(offset + done));
        const auto [sa, sw] = SlotAt(s);
        const unsigned skip = unsigned(offset + done - sa), take = std::min(sw - skip, bytes - done);
        Value* part = done ? b.CreateLShr(value, done * 8) : value;
        part = b.CreateTrunc(part, b.getIntNTy(take * 8));
        if (take != sw) {
            auto* st = b.getIntNTy(sw * 8);
            auto mask = APInt::getBitsSet(sw * 8, skip * 8, (skip + take) * 8);
            Value* old = b.CreateAnd(b.CreateLoad(st, regs[s]), ConstantInt::get(st, ~mask));
            part = b.CreateOr(old, b.CreateShl(b.CreateZExt(part, st), skip * 8));
        }
        b.CreateStore(part, regs[s]);
        done += take;
    }
}

// arm64 division never traps: x / 0 is 0 and INT_MIN / -1 wraps. LLVM calls both undefined, so
// spell the result out before the optimizer sees it. (The PS4 would raise an exception.)
void DefineDivision(Function& f) {
    for (auto& inst : make_early_inc_range(instructions(f))) {
        const auto op = inst.getOpcode();
        const bool is_signed = op == Instruction::SDiv || op == Instruction::SRem;
        const bool rest = op == Instruction::URem || op == Instruction::SRem;
        if (!is_signed && op != Instruction::UDiv && op != Instruction::URem) continue;
        if (auto* c = dyn_cast<ConstantInt>(inst.getOperand(1)); c && !c->isZero() && !c->isMinusOne()) continue;
        IRBuilder<> b(&inst);
        auto* type = inst.getType();
        auto* x = b.CreateFreeze(inst.getOperand(0));
        auto* y = b.CreateFreeze(inst.getOperand(1));
        auto* zero = b.CreateICmpEQ(y, ConstantInt::get(type, 0));
        auto* unsafe = zero;
        if (is_signed) {
            auto* wraps = b.CreateAnd(b.CreateICmpEQ(y, ConstantInt::getAllOnesValue(type)),
                                      b.CreateICmpEQ(x, ConstantInt::get(type, APInt::getSignedMinValue(type->getIntegerBitWidth()))));
            unsafe = b.CreateOr(zero, wraps);
        }
        auto* by = b.CreateSelect(unsafe, ConstantInt::get(type, 1), y);
        auto* r = b.CreateBinOp(Instruction::BinaryOps(op), x, by);
        inst.replaceAllUsesWith(b.CreateSelect(zero, rest ? x : ConstantInt::get(type, 0), r));
        inst.eraseFromParent();
    }
}

// Branch on a guest address. Many sparse 64-bit cases compile to a long chain of compares, so
// hash them into a small table and confirm the address there.
void SwitchOnAddress(BasicBlock* at, Value* pc, BasicBlock* otherwise, const std::map<uint64_t, BasicBlock*>& cases) {
    IRBuilder<> b(at);
    auto& c = b.getContext();
    if (cases.size() > 6) {
        const uint64_t low = cases.begin()->first;
        const unsigned bits = Log2_64_Ceil(cases.size()) + 1;
        std::vector<std::vector<std::pair<uint64_t, BasicBlock*>>> best;
        size_t longest = SIZE_MAX;
        uint32_t mul = 0x9E3779B1u, chosen = mul;
        for (int attempt = 0; attempt < 200 && longest > 1; ++attempt, mul = mul * 1664525u + 1013904222u | 1u) {
            std::vector<std::vector<std::pair<uint64_t, BasicBlock*>>> table(size_t{1} << bits);
            size_t most = 0;
            for (auto& [to, block] : cases) {
                auto& cell = table[uint32_t(uint32_t(to - low) * mul) >> (32 - bits)];
                cell.push_back({to, block});
                most = std::max(most, cell.size());
            }
            if (most < longest) { longest = most; best = std::move(table); chosen = mul; }
        }
        auto* key = b.CreateTrunc(b.CreateSub(pc, b.getInt64(low)), b.getInt32Ty());
        auto* index = b.CreateLShr(b.CreateMul(key, b.getInt32(chosen)), 32 - bits);
        auto* sw = b.CreateSwitch(index, otherwise, unsigned(cases.size()));
        for (size_t i = 0; i < best.size(); ++i) {
            auto* next = otherwise;
            for (auto& [to, block] : best[i]) {
                auto* check = BasicBlock::Create(c, "is", at->getParent());
                IRBuilder<> k(check);
                k.CreateCondBr(k.CreateICmpEQ(pc, k.getInt64(to)), block, next);
                next = check;
            }
            if (next != otherwise) sw->addCase(b.getInt32(uint32_t(i)), next);
        }
        return;
    }
    auto* sw = b.CreateSwitch(pc, otherwise, unsigned(cases.size()));
    for (auto& [to, block] : cases) sw->addCase(b.getInt64(to), block);
}

struct Spec {
    uint64_t entry = 0;
    std::vector<std::pair<uint64_t, uint64_t>> segments;
    std::vector<uint64_t> vectors, entries, live;  // live: entries that have code
    std::map<uint64_t, std::vector<uint64_t>> tables;
    std::map<uint64_t, uint64_t> returns;  // call pieces and where the callee returns
    std::set<uint64_t> calls;  // pieces that end in a call or return
};

struct Stats { unsigned nodes = 0, opaque = 0, entries = 0, chained = 0, dropped = 0; };

Function* Fuse(Module& m, Spec& spec, ArrayRef<Text> text, LLConfig* config, const std::set<uint64_t>& no_chain,
               const std::map<uint64_t, Function*>& fused_entries, Function* fused, FunctionAnalysisManager& fam,
               FunctionPassManager& early, Stats& stats) {
    auto& c = m.getContext();
    const auto& dl = m.getDataLayout();
    std::map<uint64_t, std::unique_ptr<Node>> nodes;
    uint64_t sink = 0;
    for (auto [start, end] : spec.segments) {
        auto it = std::ranges::find_if(text, [&](const Text& t) { return start >= t.address && end <= t.address + t.bytes.size(); });
        if (it == text.end()) continue;
        Text window{start, it->bytes.slice(start - it->address, end - start)};
        std::unique_ptr<LLFunc, decltype(&ll_func_dispose)> func(ll_func_new(wrap(&m), config), ll_func_dispose);
        ll_func_decode_block(func.get(), start, ReadCode, &window);
        auto* lifted = ll_func_lift(func.get());
        if (!lifted) { ++stats.dropped; fprintf(stderr, "DROP %llx %llx\n", (unsigned long long)start, (unsigned long long)end); continue; }
        auto* piece = unwrap<Function>(lifted);
        OrderGuestMemory(*piece, true, sink, sink, sink);
        DefineDivision(*piece);
        early.run(*piece, fam);
        auto n = std::make_unique<Node>();
        n->pc = start;
        n->piece = piece;
        nodes.emplace(start, std::move(n));
    }
    for (auto pc : spec.vectors) {
        char name[40];
        snprintf(name, sizeof name, "armgt_vec_%llx", (unsigned long long)pc);
        auto* piece = m.getFunction(name);
        if (!piece || piece->isDeclaration()) { ++stats.dropped; continue; }
        auto n = std::make_unique<Node>();
        n->pc = pc;
        n->piece = piece;
        nodes.emplace(pc, std::move(n));
    }
    for (auto& [pc, n] : nodes) {
        cantFail(Analyze(*n, dl));
        if (auto it = spec.tables.find(pc); it != spec.tables.end()) n->table = it->second;
        n->call = spec.calls.contains(pc);
        stats.opaque += n->opaque;
        if (n->opaque) {  // Continue wherever the piece leaves pc: the instruction after it.
            for (auto& inst : instructions(*n->piece))
                if (auto* st = dyn_cast<StoreInst>(&inst))
                    if (auto* k = dyn_cast<ConstantInt>(st->getValueOperand()); k && StateOffset(st->getPointerOperand(), n->piece->getArg(0), dl) == 0)
                        n->next.insert(k->getZExtValue());
            n->may_exit = true;
        } else {
            n->piece->addFnAttr(Attribute::AlwaysInline);
        }
        n->piece->setLinkage(GlobalValue::InternalLinkage);
    }
    stats.nodes += unsigned(nodes.size());
    for (auto& [pc, n] : nodes) {
        auto link = [&](uint64_t to) {
            if (auto it = nodes.find(to); it != nodes.end()) { n->successors.insert(it->second.get()); it->second->predecessors.insert(n.get()); }
            else n->may_exit = true;
        };
        for (auto to : n->next) link(to);
        for (auto to : n->table) link(to);
    }
    for (auto [at, to] : spec.returns)
        if (auto n = nodes.find(at), r = nodes.find(to); n != nodes.end() && r != nodes.end() && !n->second->opaque) n->second->resume = r->second.get();
    // Arithmetic flags never survive a call or return under the guest's calling convention.
    Set flags;
    for (unsigned i = 17; i < 23; ++i) flags.set(i);
    auto saved = [&](const Node& n) { return n.call ? n.dirty_out & ~flags : n.dirty_out; };
    // Which registers may differ from the saved state, and which are needed later.
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [pc, n] : nodes) {
            Set in;
            for (auto* p : n->predecessors) in |= p->dirty_out;
            Set out = n->opaque ? Set{} : in | n->writes;
            out.reset(0);
            if (in != n->dirty_in || out != n->dirty_out) { n->dirty_in = in; n->dirty_out = out; changed = true; }
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
            auto& n = *it->second;
            Set live;
            if (n.opaque) live = n.dirty_in;
            else {
                for (auto* s : n.successors) live |= s->live_in;
                if (n.may_exit) live |= saved(n);
                live = (live & ~n.must) | n.reads;
            }
            live.reset(0);
            if (live != n.live_in) { n.live_in = live; changed = true; }
        }
    }

    Argument* state = fused->getArg(0);
    auto* i8 = Type::getInt8Ty(c);
    auto* head = BasicBlock::Create(c, "head", fused);
    std::vector<AllocaInst*> regs;
    {
        IRBuilder<> b(head);
        for (unsigned i = 0; i < kSlots; ++i) regs.push_back(b.CreateAlloca(SlotType(c, i)));
    }
    SmallPtrSet<Instruction*, 32> direct;
    auto address = [&](IRBuilder<>& b, unsigned slot) { return b.CreateGEP(i8, state, b.getInt64(SlotAt(slot).offset)); };
    auto reload = [&](IRBuilder<>& b, const Set& set) {
        for (unsigned i = 0; i < kSlots; ++i) if (set[i]) {
            auto* v = b.CreateAlignedLoad(SlotType(c, i), address(b, i), Align(SlotAt(i).size));
            direct.insert(v);
            b.CreateStore(v, regs[i]);
        }
    };
    auto flush = [&](IRBuilder<>& b, const Set& set) {
        for (unsigned i = 0; i < kSlots; ++i) if (set[i])
            direct.insert(b.CreateAlignedStore(b.CreateLoad(SlotType(c, i), regs[i]), address(b, i), Align(SlotAt(i).size)));
    };
    for (auto& [pc, n] : nodes) n->block = BasicBlock::Create(c, "n", fused);
    auto* stray = BasicBlock::Create(c, "stray", fused);
    IRBuilder<>(stray).CreateIntrinsic(Type::getVoidTy(c), Intrinsic::trap, {});
    IRBuilder<>(stray).CreateUnreachable();
    {
        IRBuilder<> b(head);
        auto* pc = b.CreateAlignedLoad(b.getInt64Ty(), address(b, 0), Align(8));
        direct.insert(pc);
        std::map<uint64_t, BasicBlock*> cases;
        for (auto e : spec.entries) {
            auto it = nodes.find(e);
            if (it == nodes.end()) continue;
            auto* in = BasicBlock::Create(c, "enter", fused);
            IRBuilder<> eb(in);
            reload(eb, it->second->live_in);
            eb.CreateBr(it->second->block);
            cases[e] = in;
            spec.live.push_back(e);
            ++stats.entries;
        }
        // Calls arrive at the start. The rest are returns and jump table targets.
        auto* rest = BasicBlock::Create(c, "rest", fused);
        auto* start = cases.contains(spec.entry) ? cases[spec.entry] : rest;
        b.CreateCondBr(b.CreateICmpEQ(pc, b.getInt64(spec.entry)), start, rest, MDBuilder(c).createLikelyBranchWeights());
        cases.erase(spec.entry);
        SwitchOnAddress(rest, pc, stray, cases);
    }
    auto* fn_type = fused->getFunctionType();
    std::vector<CallInst*> to_inline;
    auto* i64 = Type::getInt64Ty(c);
    auto* limit_check = Intrinsic::getOrInsertDeclaration(&m, Intrinsic::read_register, {i64});
    auto* sp_name = MetadataAsValue::get(c, MDNode::get(c, {MDString::get(c, "sp")}));
    auto* step_slot = m.getOrInsertGlobal("armgt_fused_step", PointerType::get(c, 0));
    // Leave through a call: run the callee natively and carry on here if it returned here. Anything
    // else it left in pc (an import, a longjmp, another thread's exit) goes back to the dispatcher.
    auto call_out = [&](IRBuilder<>& e, Node& n, Function* callee, Value* step, BasicBlock* deep) {
        auto* sp = e.CreateCall(limit_check, {sp_name});
        auto* limit = e.CreateAlignedLoad(i64, e.CreateGEP(i8, state, e.getInt64(kHostStackLimit)), Align(8));
        direct.insert(limit);
        auto* go = BasicBlock::Create(c, "call", fused);
        auto* back = BasicBlock::Create(c, "back", fused);
        auto* gone = BasicBlock::Create(c, "gone", fused);
        e.CreateCondBr(e.CreateICmpUGT(sp, limit), go, deep, MDBuilder(c).createLikelyBranchWeights());
        IRBuilder<> g(go);
        CallInst* call = callee ? g.CreateCall(callee, {state}) : g.CreateCall(fn_type, step, {state});
        call->setTailCallKind(CallInst::TCK_NoTail);
        auto* pc = g.CreateAlignedLoad(i64, address(g, 0), Align(8));
        direct.insert(pc);
        g.CreateCondBr(g.CreateICmpEQ(pc, g.getInt64(n.resume->pc)), back, gone, MDBuilder(c).createLikelyBranchWeights());
        IRBuilder<> r(back);
        reload(r, n.resume->live_in);
        r.CreateBr(n.resume->block);
        IRBuilder<>(gone).CreateRetVoid();
    };
    for (auto& [pc, n] : nodes) {
        IRBuilder<> b(n->block);
        if (n->opaque) {
            flush(b, n->dirty_in);
            direct.insert(b.CreateAlignedStore(b.getInt64(pc), address(b, 0), Align(8)));
            Value* arg = state;
            if (n->piece->getArg(0)->getType() != state->getType()) arg = b.CreateAddrSpaceCast(state, n->piece->getArg(0)->getType());
            b.CreateCall(n->piece, {arg});
            auto* v = b.CreateAlignedLoad(b.getInt64Ty(), address(b, 0), Align(8));
            direct.insert(v);
            b.CreateStore(v, regs[0]);
            Set live;
            for (auto* s : n->successors) live |= s->live_in;
            reload(b, live);
        } else {
            Value* arg = state;
            if (n->piece->getArg(0)->getType() != state->getType()) arg = b.CreateAddrSpaceCast(state, n->piece->getArg(0)->getType());
            to_inline.push_back(b.CreateCall(n->piece, {arg}));
        }
        std::set<uint64_t> targets = n->next;
        targets.insert(n->table.begin(), n->table.end());
        auto* leave = BasicBlock::Create(c, "leave", fused);
        {
            IRBuilder<> e(leave);
            flush(e, saved(*n));
            direct.insert(e.CreateAlignedStore(e.CreateLoad(i64, regs[0]), address(e, 0), Align(8)));
            if (n->resume) {
                auto* deep = BasicBlock::Create(c, "deep", fused);
                IRBuilder<>(deep).CreateRetVoid();
                call_out(e, *n, nullptr, e.CreateLoad(PointerType::get(c, 0), step_slot), deep);
            } else {
                e.CreateRetVoid();
            }
        }
        auto* v = b.CreateLoad(i64, regs[0]);
        std::map<uint64_t, BasicBlock*> cases;
        for (auto to : targets) {
            if (auto it = nodes.find(to); it != nodes.end()) { cases[to] = it->second->block; continue; }
            if (no_chain.contains(to) || targets.size() > 8) continue;
            // Leave for a known address: go straight to its native code.
            auto* chain = BasicBlock::Create(c, "chain", fused);
            IRBuilder<> e(chain);
            flush(e, saved(*n));
            direct.insert(e.CreateAlignedStore(e.getInt64(to), address(e, 0), Align(8)));
            Function* callee = nullptr;
            if (auto known = fused_entries.find(to); known != fused_entries.end()) callee = known->second;
            else {
                char name[48];
                snprintf(name, sizeof name, "armgt_guest_%llx", (unsigned long long)to);
                callee = cast<Function>(m.getOrInsertFunction(name, fn_type).getCallee());
            }
            auto* tail = chain;
            if (n->resume) {
                tail = BasicBlock::Create(c, "deep", fused);
                call_out(e, *n, callee, nullptr, tail);
            }
            IRBuilder<> t(tail);
            auto* call = t.CreateCall(callee, {state});
            call->setTailCallKind(CallInst::TCK_MustTail);
            t.CreateRetVoid();
            cases[to] = chain;
            ++stats.chained;
        }
        SwitchOnAddress(b.GetInsertBlock(), v, leave, cases);
    }
    for (auto* call : to_inline) {
        InlineFunctionInfo info;
        auto r = InlineFunction(*call, info);
        if (!r.isSuccess()) { errs() << "inline failed: " << r.getFailureReason() << "\n"; return nullptr; }
    }
    // Redirect the pieces' register accesses to the local copies.
    for (auto& inst : make_early_inc_range(instructions(*fused))) {
        if (direct.contains(&inst)) continue;
        auto* ld = dyn_cast<LoadInst>(&inst);
        auto* st = dyn_cast<StoreInst>(&inst);
        if (!ld && !st) continue;
        const auto offset = StateOffset(ld ? ld->getPointerOperand() : st->getPointerOperand(), state, dl);
        if (!offset) continue;
        IRBuilder<> b(&inst);
        if (ld) ld->replaceAllUsesWith(ReadSlots(b, regs, *offset, ld->getType(), dl));
        else WriteSlots(b, regs, *offset, st->getValueOperand(), dl);
        inst.eraseFromParent();
    }
    DominatorTree dt(*fused);
    std::vector<AllocaInst*> promotable;
    for (auto* a : regs) if (isAllocaPromotable(a)) promotable.push_back(a); else errs() << "register not promotable\n";
    PromoteMemToReg(promotable, dt);
    return fused;
}

int FuseMain(int argc, char** argv) {
    if (argc != 5) { fprintf(stderr, "usage: armgt-fuse SPEC ELF VEC.bc OUT.o\n"); return 2; }
    std::vector<Spec> specs;
    std::set<uint64_t> no_chain;
    std::vector<uint64_t> others;
    uint64_t base = 0;
    {
        std::ifstream in(argv[1]);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream s(line);
            char kind;
            uint64_t a, b;
            s >> kind >> std::hex >> a;
            if (kind == 'B') base = a;
            else if (kind == 'X') no_chain.insert(a);
            else if (kind == 'G') others.push_back(a);  // fused in another object
            else if (kind == 'F') { specs.emplace_back(); specs.back().entry = a; }
            else if (kind == 'S') { s >> b; specs.back().segments.push_back({a, b}); }
            else if (kind == 'V') specs.back().vectors.push_back(a);
            else if (kind == 'E') specs.back().entries.push_back(a);
            else if (kind == 'K') { s >> b; specs.back().calls.insert(a); specs.back().returns[a] = b; }
            else if (kind == 'C') specs.back().calls.insert(a);
            else if (kind == 'J') { auto& t = specs.back().tables[a]; while (s >> b) t.push_back(b); }
        }
    }
    LLVMContext context;
    auto vec_file = cantFail(errorOrToExpected(MemoryBuffer::getFile(argv[3])));
    auto module = cantFail(parseBitcodeFile(vec_file->getMemBufferRef(), context));
    auto elf_file = cantFail(errorOrToExpected(MemoryBuffer::getFile(argv[2])));
    auto elf = cantFail(object::ELF64LEFile::create(elf_file->getBuffer()));
    std::vector<Text> text;
    for (const auto& ph : cantFail(elf.program_headers()))
        if (ph.p_type == ELF::PT_LOAD && (ph.p_flags & ELF::PF_X)) text.push_back({base + ph.p_vaddr, cantFail(elf.getSegmentContents(ph))});

    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    InitializeNativeTargetAsmParser();
    const auto triple = module->getTargetTriple();
    std::string message;
    auto* target = TargetRegistry::lookupTarget(triple, message);
    std::unique_ptr<TargetMachine> machine(target->createTargetMachine(triple, "apple-m1", "", TargetOptions{}, Reloc::PIC_, {}, CodeGenOptLevel::Default));
    module->setDataLayout(machine->createDataLayout());

    std::unique_ptr<LLConfig, decltype(&ll_config_free)> config(ll_config_new(), ll_config_free);
    ll_config_set_architecture(config.get(), "x86_64");
    ll_config_set_position_independent_code(config.get(), false);  // the image base is fixed
    ll_config_set_sptr_addrspace(config.get(), 1);  // registers, as opposed to guest memory

    // Apple's clang asks for stack probes that upstream LLVM does not implement for arm64.
    for (auto& f : *module) f.removeFnAttr("probe-stack");

    // Vector pieces address guest memory with plain accesses. Keep them where they are.
    for (auto& f : *module) {
        if (f.isDeclaration() || !f.getName().starts_with("armgt_vec_")) continue;
        const auto& dl = module->getDataLayout();
        for (auto& inst : instructions(f)) {
            if (auto* ld = dyn_cast<LoadInst>(&inst); ld && !isa<AllocaInst>(getUnderlyingObject(ld->getPointerOperand())) && !StateOffset(ld->getPointerOperand(), f.getArg(0), dl) && !isa<GlobalValue>(getUnderlyingObject(ld->getPointerOperand()))) ld->setVolatile(true);
            if (auto* st = dyn_cast<StoreInst>(&inst); st && !isa<AllocaInst>(getUnderlyingObject(st->getPointerOperand())) && !StateOffset(st->getPointerOperand(), f.getArg(0), dl)) st->setVolatile(true);
            if (auto* mt = dyn_cast<MemTransferInst>(&inst)) mt->setVolatile(ConstantInt::getTrue(context));
        }
    }

    PassBuilder pb(machine.get());
    LoopAnalysisManager lam; FunctionAnalysisManager fam; CGSCCAnalysisManager cgam; ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam); pb.registerCGSCCAnalyses(cgam); pb.registerFunctionAnalyses(fam); pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    FunctionPassManager early, late;
    cantFail(pb.parsePassPipeline(early, "early-cse,instcombine<no-verify-fixpoint>,simplifycfg"));
    cantFail(pb.parsePassPipeline(late, "early-cse<memssa>,instcombine<no-verify-fixpoint>,simplifycfg,jump-threading,simplifycfg,gvn,instcombine<no-verify-fixpoint>,"
        "loop-mssa(loop-rotate,licm),loop(indvars),early-cse,dse,instcombine<no-verify-fixpoint>,adce,simplifycfg<sink-common-insts;hoist-common-insts>,sink"));

    std::map<uint64_t, Function*> fused_entries;
    auto* fn_type = FunctionType::get(Type::getVoidTy(context), {PointerType::get(context, 0)}, false);
    std::vector<Function*> functions;
    for (auto& spec : specs) {
        char name[48];
        snprintf(name, sizeof name, "armgt_fused_%llx", (unsigned long long)spec.entry);
        auto* f = Function::Create(fn_type, GlobalValue::ExternalLinkage, name, module.get());
        f->addFnAttr(Attribute::NullPointerIsValid);
        f->addFnAttr(Attribute::NoUnwind);
        f->addParamAttr(0, Attribute::NoAlias);
        f->addParamAttr(0, Attribute::getWithAlignment(context, Align(16)));
        f->addDereferenceableParamAttr(0, sizeof(ThreadState));
        functions.push_back(f);
        fused_entries[spec.entry] = f;
    }
    for (auto a : others) {
        if (fused_entries.contains(a)) continue;
        char name[48];
        snprintf(name, sizeof name, "armgt_fused_%llx", (unsigned long long)a);
        fused_entries[a] = cast<Function>(module->getOrInsertFunction(name, fn_type).getCallee());
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        Stats stats;
        auto begin = std::chrono::steady_clock::now();
        auto* f = Fuse(*module, specs[i], text, config.get(), no_chain, fused_entries, functions[i], fam, early, stats);
        if (!f || verifyFunction(*f, &errs())) { errs() << "bad function " << functions[i]->getName() << "\n"; return 1; }
        fam.clear();
        late.run(*f, fam);
        fprintf(stderr, "%s nodes %u opaque %u entries %u chained %u dropped %u instructions %u ms %lld\n", f->getName().str().c_str(), stats.nodes,
                stats.opaque, stats.entries, stats.chained, stats.dropped, f->getInstructionCount(),
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count());
    }
    // The table the runtime reads: {guest address, native function} for each entry point.
    std::vector<Constant*> rows;
    auto* i64 = Type::getInt64Ty(context);
    auto* row = StructType::get(context, {i64, PointerType::get(context, 0)});
    for (size_t i = 0; i < specs.size(); ++i)
        for (auto e : specs[i].live) rows.push_back(ConstantStruct::get(row, {ConstantInt::get(i64, e), functions[i]}));
    auto* array = ArrayType::get(row, rows.size());
    char suffix[40];
    snprintf(suffix, sizeof suffix, "%llx", (unsigned long long)specs[0].entry);
    auto* tab = new GlobalVariable(*module, array, true, GlobalValue::InternalLinkage, ConstantArray::get(array, rows), Twine("armgt_table_") + suffix);
    tab->setSection("__DATA,__armgt_fused");
    tab->setAlignment(Align(8));
    appendToUsed(*module, {tab});
    for (auto& f : make_early_inc_range(*module)) if (f.hasInternalLinkage() && f.use_empty()) f.eraseFromParent();
    if (verifyModule(*module, &errs())) return 1;
    std::error_code ec;
    raw_fd_ostream out(argv[4], ec);
    legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, out, nullptr, CodeGenFileType::ObjectFile)) return 1;
    codegen.run(*module);
    return 0;
}
}  // namespace
#ifdef ARMGT_RECOMPILE_MAIN
int ARMGT_RECOMPILE_MAIN(int argc, char** argv);
#endif
int main(int argc, char** argv) {
#ifdef ARMGT_RECOMPILE_MAIN
    // Both tools need the same few megabytes of LLVM, so a link named armgt-recompile picks the other one.
    if (argc && StringRef(argv[0]).ends_with("armgt-recompile")) return ARMGT_RECOMPILE_MAIN(argc, argv);
#endif
    return FuseMain(argc, argv);
}
