#include "guest_lift.hpp"
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/BinaryFormat/ELF.h>
#include <llvm/Object/ELF.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Constants.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm-c/Analysis.h>
#include <llvm-c/TargetMachine.h>
#include <rellume/rellume.h>

#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <set>
#include <string>

#if !defined(__APPLE__) || !defined(__aarch64__)
#error armgt-recompile requires a native arm64 macOS build
#endif

namespace {
// Make every lifted exit that leaves for a constant guest address tail-call that address's
// native function instead of returning to Runtime::run. Rellume stores the next pc into the
// first ThreadState field and returns; the store stays, so a target that ends up without
// compiled code can be a bare `ret` stub (generated at link time) and the dispatcher resumes
// exactly as before. Targets in `no_chain` (runtime-wrapped entries) are always dispatched,
// and functions in it never chain out, so their wrappers still run right after them.
void ChainExits(llvm::Module& module, const std::vector<std::pair<uint64_t, llvm::Function*>>& lifted,
                const std::set<uint64_t>& no_chain) {
    for (const auto& [address, fn] : lifted) {
        if (no_chain.contains(address) || fn->arg_size() != 1) continue;
        llvm::Argument* state = fn->getArg(0);
        auto is_pc_slot = [&](llvm::Value* ptr) {
            ptr = ptr->stripPointerCasts();
            if (ptr == state) return true;
            if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
                return gep->getPointerOperand() == state && gep->hasAllZeroIndices();
            }
            return false;
        };
        std::vector<llvm::ReturnInst*> returns;
        for (auto& block : *fn) {
            if (auto* ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) returns.push_back(ret);
        }
        for (auto* ret : returns) {
            llvm::BasicBlock* block = ret->getParent();
            llvm::Value* next = nullptr;
            for (auto it = ret->getReverseIterator(); it != block->rend(); ++it) {
                if (auto* store = llvm::dyn_cast<llvm::StoreInst>(&*it);
                    store && store->getPointerAddressSpace() == 1 && is_pc_slot(store->getPointerOperand()) &&
                    store->getValueOperand()->getType()->isIntegerTy(64)) {
                    next = store->getValueOperand();
                    break;
                }
                if (llvm::isa<llvm::CallBase>(&*it)) break;
            }
            if (!next) continue;
            std::set<uint64_t> constants;
            auto collect = [&](llvm::Value* v) {
                if (auto* c = llvm::dyn_cast<llvm::ConstantInt>(v)) constants.insert(c->getZExtValue());
            };
            collect(next);
            if (auto* phi = llvm::dyn_cast<llvm::PHINode>(next)) {
                for (auto& in : phi->incoming_values()) collect(in);
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(next)) {
                collect(sel->getTrueValue());
                collect(sel->getFalseValue());
            }
            std::erase_if(constants, [&](uint64_t pc) { return no_chain.contains(pc); });
            if (constants.empty() || constants.size() > 8) continue;
            auto& context = fn->getContext();
            auto* target_type = fn->getFunctionType();
            auto tail_call = [&](llvm::BasicBlock* at, uint64_t pc) {
                char name[48];
                snprintf(name, sizeof(name), "armgt_guest_%llx", static_cast<unsigned long long>(pc));
                auto callee = module.getOrInsertFunction(name, target_type);
                llvm::IRBuilder<> builder(at);
                auto* call = builder.CreateCall(callee, {state});
                call->setTailCallKind(llvm::CallInst::TCK_MustTail);
                builder.CreateRetVoid();
            };
            if (auto* c = llvm::dyn_cast<llvm::ConstantInt>(next)) {
                ret->eraseFromParent();
                tail_call(block, c->getZExtValue());
                continue;
            }
            auto* fallback = llvm::BasicBlock::Create(context, "dispatch", fn);
            llvm::IRBuilder<>(fallback).CreateRetVoid();
            ret->eraseFromParent();
            auto* sw = llvm::IRBuilder<>(block).CreateSwitch(next, fallback, unsigned(constants.size()));
            for (uint64_t pc : constants) {
                auto* arm = llvm::BasicBlock::Create(context, "chain", fn);
                tail_call(arm, pc);
                sw->addCase(llvm::ConstantInt::get(llvm::Type::getInt64Ty(context), pc), arm);
            }
        }
    }
}

using namespace llvm;
Error Compile(StringRef input, char* output, ArrayRef<char*> requested, uint64_t base, bool cfg,
              bool chain, const std::set<uint64_t>& no_chain, bool private_stack_stores,
              std::pair<uint64_t, uint64_t> within, const char* cpu) {
    uint64_t stat_stores = 0, stat_stack_stores = 0, stat_loads = 0;
    auto file = MemoryBuffer::getFile(input);
    if (!file) return errorCodeToError(file.getError());
    auto elf = object::ELF64LEFile::create((*file)->getBuffer());
    if (!elf) return elf.takeError();
    const auto& header = elf->getHeader();
    if (!header.checkMagic() || header.getFileClass() != ELF::ELFCLASS64 ||
        header.getDataEncoding() != ELF::ELFDATA2LSB || header.e_machine != ELF::EM_X86_64)
        return createStringError("expected a little-endian x86-64 ELF");

    auto headers = elf->program_headers();
    if (!headers) return headers.takeError();
    std::vector<Text> segments;
    for (const auto& ph : *headers) {
        if (ph.p_type != ELF::PT_LOAD || !(ph.p_flags & ELF::PF_X)) continue;
        auto bytes = elf->getSegmentContents(ph);
        if (!bytes) return bytes.takeError();
        if (ph.p_filesz > ph.p_memsz || ph.p_filesz > UINT64_MAX - ph.p_vaddr)
            return createStringError("invalid executable ELF segment");
        if (base > UINT64_MAX - ph.p_vaddr - ph.p_filesz)
            return createStringError("image base overflows executable range");
        Text text{base + ph.p_vaddr, *bytes};
        if (within.second) {
            const uint64_t low = std::max(within.first, text.address), high = std::min(within.second, text.address + text.bytes.size());
            if (low >= high) continue;
            text = {low, text.bytes.slice(low - text.address, high - low)};
        }
        segments.push_back(text);
    }

    std::set<uint64_t> entries;
    if (requested.empty()) entries.insert(base + header.e_entry);
    for (auto value : requested) {
        uint64_t address;
        if (StringRef(value).getAsInteger(0, address))
            return createStringError("invalid guest address %s", value);
        if (address > UINT64_MAX - base) return createStringError("entry address overflow");
        entries.insert(base + address);
    }
    std::unique_ptr<LLVMOpaqueContext, decltype(&LLVMContextDispose)> context(
        LLVMContextCreate(), LLVMContextDispose);
    std::unique_ptr<LLVMOpaqueModule, decltype(&LLVMDisposeModule)> module(
        LLVMModuleCreateWithNameInContext("armgt_guest_cpu", context.get()), LLVMDisposeModule);
    std::unique_ptr<LLConfig, decltype(&ll_config_free)> config(ll_config_new(), ll_config_free);
    if (!ll_config_set_architecture(config.get(), "x86_64"))
        return createStringError("Rellume was built without x86-64 input support");
    // Address space 1 distinguishes private CPU registers from guest memory in the IR.
    ll_config_set_sptr_addrspace(config.get(), 1);
    ll_config_set_position_independent_code(config.get(), true);
    std::vector<std::pair<uint64_t, llvm::Function*>> lifted;

    for (auto address : entries) {
        auto text = std::ranges::find_if(segments, [&](const Text& segment) {
            return address >= segment.address && address - segment.address < segment.bytes.size();
        });
        if (text == segments.end())
            return createStringError("guest address %#llx is outside executable file data", address);
        std::unique_ptr<LLFunc, decltype(&ll_func_dispose)> func(
            ll_func_new(module.get(), config.get()), ll_func_dispose);
        auto decode = cfg ? ll_func_decode_cfg : ll_func_decode_block;
        decode(func.get(), address, ReadCode, &*text);
        auto compiled = ll_func_lift(func.get());
        if (!compiled && cfg) {
            // Discovery also finds cold paths. Omit unavailable entries from the
            // native symbol table so a reached path stops at its exact address.
            std::fprintf(stderr, "uncompiled entry at %#llx\n", address);
            continue;
        }
        if (!compiled) return createStringError("cannot lift guest instruction at %#llx", address);
        // A PS4 label may change on a different CPU or on the GPU. Keep guest loads
        // observable and order the following reads. Order earlier writes before stores.
        // --private-stack-stores: a store to the running thread's own stack (current RSP plus
        // a constant) skips the release fence. Other threads publish and observe through
        // non-stack stores (still fenced, so they order these too) or locked instructions;
        // loads keep their acquire fences, so polling a stack flag stays ordered.
        auto& lifted_fn = *llvm::unwrap<llvm::Function>(compiled);
        OrderGuestMemory(lifted_fn, private_stack_stores, stat_loads, stat_stores, stat_stack_stores);
        char symbol[48];
        auto length = snprintf(symbol, sizeof(symbol), "armgt_guest_%llx", address);
        LLVMSetValueName2(compiled, symbol, size_t(length));
        lifted.push_back({address, llvm::unwrap<llvm::Function>(compiled)});
    }
    if (chain) ChainExits(*llvm::unwrap(module.get()), lifted, no_chain);
    if (std::getenv("ARMGT_RECOMPILE_STATS")) {
        std::fprintf(stderr, "armgt-recompile: loads=%llu stores=%llu own_stack_stores=%llu\n",
                     (unsigned long long)stat_loads, (unsigned long long)stat_stores,
                     (unsigned long long)stat_stack_stores);
    }

    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    constexpr int deployment = __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__;
    const std::string triple = "arm64-apple-macosx" + std::to_string(deployment / 10000) + "." +
                               std::to_string((deployment / 100) % 100);
    LLVMTargetRef target{};
    char* message{};
    if (LLVMGetTargetFromTriple(triple.c_str(), &target, &message)) {
        auto error = createStringError("cannot select native target: %s", message);
        LLVMDisposeMessage(message);
        return error;
    }
    std::unique_ptr<LLVMOpaqueTargetMachine, decltype(&LLVMDisposeTargetMachine)> machine(
        LLVMCreateTargetMachine(target, triple.c_str(), cpu, "", LLVMCodeGenLevelAggressive,
                                LLVMRelocPIC, LLVMCodeModelDefault), LLVMDisposeTargetMachine);
    if (!machine) return createStringError("cannot create arm64 target machine");
    LLVMSetTarget(module.get(), triple.c_str());
    auto layout = LLVMCreateTargetDataLayout(machine.get());
    LLVMSetModuleDataLayout(module.get(), layout);
    LLVMDisposeTargetData(layout);
    if (LLVMVerifyModule(module.get(), LLVMReturnStatusAction, &message)) {
        auto error = createStringError("invalid guest IR: %s", message);
        LLVMDisposeMessage(message);
        return error;
    }
    LLVMDisposeMessage(message);
    if (const char* dump = std::getenv("ARMGT_RECOMPILE_DUMP_IR"); dump && *dump) {
        LLVMPrintModuleToFile(module.get(), dump, nullptr);
    }
    if (LLVMTargetMachineEmitToFile(machine.get(), module.get(), output, LLVMObjectFile, &message)) {
        auto error = createStringError("cannot emit native object: %s", message);
        LLVMDisposeMessage(message);
        return error;
    }
    return Error::success();
}
}

// The launcher ships one tool that is both armgt-fuse and armgt-recompile (macos/build-fuse.sh).
#ifndef ARMGT_RECOMPILE_MAIN
#define ARMGT_RECOMPILE_MAIN main
#endif
int ARMGT_RECOMPILE_MAIN(int argc, char** argv) {
    if (argc == 2 && llvm::StringRef(argv[1]) == "--codegen-libraries") {
        for (const void* symbol : {reinterpret_cast<const void*>(&LLVMContextCreate),
                                   reinterpret_cast<const void*>(&ll_func_lift)}) {
            Dl_info image{};
            if (!dladdr(symbol, &image) || !image.dli_fname) {
                std::fprintf(stderr, "Cannot identify a loaded compiler library\n");
                return 1;
            }
            std::puts(image.dli_fname);
        }
        return 0;
    }
    if (argc < 3) {
        std::fprintf(stderr, "Usage: armgt-recompile guest.elf output.o [--cfg image-base [--no-chain A,B] [--no-chain-exits] [--private-stack-stores]] [guest-offset ...]\n");
        return 2;
    }
    int first = 3;
    uint64_t base = 0;
    const bool cfg = first < argc && llvm::StringRef(argv[first]) == "--cfg";
    if (cfg) {
        if (++first == argc || llvm::StringRef(argv[first++]).getAsInteger(0, base) || !base) {
            std::fprintf(stderr, "--cfg requires a nonzero image base\n");
            return 2;
        }
    }
    // --no-chain A,B,... (absolute guest addresses): entries the runtime wraps; never chain into
    // or out of them. --no-chain-exits keeps every exit returning to the dispatcher.
    std::set<uint64_t> no_chain;
    bool chain = cfg;
    bool private_stack_stores = false;
    // --within LOW,HIGH (absolute) stops decoding outside a range, and --cpu NAME picks the arm64
    // code generator. tests/test_fused.py uses both to build a comparable reference.
    std::pair<uint64_t, uint64_t> within{};
    const char* cpu = "generic";
    while (first < argc && (llvm::StringRef(argv[first]).starts_with("--no-chain") ||
                            llvm::StringRef(argv[first]) == "--within" || llvm::StringRef(argv[first]) == "--cpu" ||
                            llvm::StringRef(argv[first]) == "--private-stack-stores")) {
        const llvm::StringRef flag(argv[first++]);
        if (flag == "--cpu" && first < argc) {
            cpu = argv[first++];
            continue;
        }
        if (flag == "--within" && first < argc) {
            const auto [low, high] = llvm::StringRef(argv[first++]).split(',');
            if (!low.getAsInteger(0, within.first) && !high.getAsInteger(0, within.second)) continue;
            std::fprintf(stderr, "--within requires LOW,HIGH\n");
            return 2;
        }
        if (flag == "--private-stack-stores") {
            private_stack_stores = true;
            continue;
        }
        if (flag == "--no-chain-exits") {
            chain = false;
            continue;
        }
        if (flag != "--no-chain" || first == argc) {
            std::fprintf(stderr, "--no-chain requires a comma-separated address list\n");
            return 2;
        }
        llvm::SmallVector<llvm::StringRef, 8> parts;
        llvm::StringRef(argv[first++]).split(parts, ',', -1, false);
        for (auto part : parts) {
            uint64_t value = 0;
            if (part.getAsInteger(0, value)) {
                std::fprintf(stderr, "invalid --no-chain address %s\n", part.str().c_str());
                return 2;
            }
            no_chain.insert(value);
        }
    }
    if (auto err = Compile(argv[1], argv[2], {argv + first, size_t(argc - first)}, base, cfg, chain, no_chain,
                           private_stack_stores, within, cpu)) {
        llvm::logAllUnhandledErrors(std::move(err), llvm::errs(), "armgt-recompile: ");
        return 1;
    }
    return 0;  // Not always called main, see above.
}
