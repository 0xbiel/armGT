// Native arm64 AOT implementation of PS4 libSceFiber.
// Because guest AOT threads execute inside Runtime::run with an explicit ThreadState,
// cooperative fiber switching simply saves/restores ThreadState without host stack swapping.

#include "aot_services.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace armgt::aot {
namespace {

constexpr int32_t ORBIS_OK = 0;
constexpr int32_t ORBIS_FIBER_ERROR_NULL = static_cast<int32_t>(0x80590001u);
constexpr int32_t ORBIS_FIBER_ERROR_ALIGNMENT = static_cast<int32_t>(0x80590002u);
constexpr int32_t ORBIS_FIBER_ERROR_RANGE = static_cast<int32_t>(0x80590003u);
constexpr int32_t ORBIS_FIBER_ERROR_INVALID = static_cast<int32_t>(0x80590004u);
constexpr int32_t ORBIS_FIBER_ERROR_PERMISSION = static_cast<int32_t>(0x80590005u);
constexpr int32_t ORBIS_FIBER_ERROR_STATE = static_cast<int32_t>(0x80590006u);

constexpr size_t ORBIS_FIBER_MAX_NAME_LENGTH = 31;
constexpr uint64_t ORBIS_FIBER_CONTEXT_MINIMUM_SIZE = 512;
constexpr uint32_t kFiberSignature0 = 0xdef1649cu;
constexpr uint32_t kFiberSignature1 = 0xb37592a0u;
constexpr uint32_t kFiberOptSignature = 0xbb40e64du;
constexpr uint64_t kFiberStackSignature = 0x7149f2ca7149f2caull;
constexpr uint64_t kFiberStackSizeCheck = 0xdeadbeefdeadbeefull;
constexpr uint32_t kFw350 = 0x03500000u;

enum FiberState : uint32_t {
    FiberRun = 1u,
    FiberIdle = 2u,
    FiberTerminated = 3u,
};

enum FiberFlags : uint32_t {
    FiberFlagNone = 0x0u,
    FiberFlagNoUlobjmgr = 0x1u,
    FiberFlagContextSizeCheck = 0x10u,
    FiberFlagSetFpuRegs = 0x100u,
};

struct OrbisFiber {
    uint32_t magic_start;
    std::atomic<uint32_t> state;
    uint64_t entry;
    uint64_t arg_on_initialize;
    void* addr_context;
    uint64_t size_context;
    char name[ORBIS_FIBER_MAX_NAME_LENGTH + 1];
    void* context;
    uint32_t flags;
    void* context_start;
    void* context_end;
    uint32_t magic_end;
};
static_assert(sizeof(OrbisFiber) <= 256);

struct OrbisFiberInfo {
    uint64_t size;
    uint64_t entry;
    uint64_t arg_on_initialize;
    void* addr_context;
    uint64_t size_context;
    char name[ORBIS_FIBER_MAX_NAME_LENGTH + 1];
    uint64_t size_context_margin;
    uint8_t pad[48];
};
static_assert(sizeof(OrbisFiberInfo) == 128);

struct OrbisFiberOptParam {
    uint32_t magic;
};

struct FiberRuntime {
    bool has_saved_state = false;
    ThreadState saved_state{};
    uint64_t* saved_arg_on_run_ptr = nullptr;
};

struct ThreadFiberContext {
    bool active = false;
    OrbisFiber* current_fiber = nullptr;
    OrbisFiber* prev_fiber = nullptr;
    ThreadState thread_saved{};
    uint64_t* thread_arg_on_return_ptr = nullptr;
    uint64_t thread_rbp = 0;
};

std::mutex g_fiber_mutex;
std::unordered_map<OrbisFiber*, std::unique_ptr<FiberRuntime>> g_fiber_runtimes;
std::atomic<uint32_t> g_context_size_check{0};
thread_local ThreadFiberContext t_fiber_ctx;

FiberRuntime* get_or_create_runtime(OrbisFiber* fiber, bool reset) {
    std::lock_guard lock(g_fiber_mutex);
    auto& slot = g_fiber_runtimes[fiber];
    if (!slot) slot = std::make_unique<FiberRuntime>();
    if (reset) {
        slot->has_saved_state = false;
        slot->saved_arg_on_run_ptr = nullptr;
    }
    return slot.get();
}

void destroy_runtime(OrbisFiber* fiber) {
    std::lock_guard lock(g_fiber_mutex);
    g_fiber_runtimes.erase(fiber);
}

int32_t attach_context(OrbisFiber* fiber, void* addr_context, uint64_t size_context) {
    if (size_context && size_context < ORBIS_FIBER_CONTEXT_MINIMUM_SIZE) {
        return ORBIS_FIBER_ERROR_RANGE;
    }
    if (size_context & 15u) {
        return ORBIS_FIBER_ERROR_INVALID;
    }
    if (!addr_context || !size_context) {
        return ORBIS_FIBER_ERROR_INVALID;
    }
    if (fiber->addr_context) {
        return ORBIS_FIBER_ERROR_INVALID;
    }
    fiber->addr_context = addr_context;
    fiber->size_context = size_context;
    fiber->context_start = addr_context;
    fiber->context_end = reinterpret_cast<uint8_t*>(addr_context) + size_context;

    *reinterpret_cast<uint64_t*>(addr_context) = kFiberStackSignature;
    if (fiber->flags & FiberFlagContextSizeCheck) {
        auto* start = reinterpret_cast<uint64_t*>(fiber->context_start);
        auto* end = reinterpret_cast<uint64_t*>(fiber->context_end);
        for (auto* p = start + 1; p < end; ++p) *p = kFiberStackSizeCheck;
    }
    return ORBIS_OK;
}

void check_stack_overflow(OrbisFiber* fiber) {
    if (!fiber || !fiber->addr_context) return;
    const uint64_t sig = *reinterpret_cast<const uint64_t*>(fiber->addr_context);
    if (sig != kFiberStackSignature) {
        std::fprintf(stderr, "[armgt-fiber] Stack overflow detected in fiber '%s' (size=%#llx, sig=%#llx)\n",
                     fiber->name, static_cast<unsigned long long>(fiber->size_context),
                     static_cast<unsigned long long>(sig));
        std::fflush(stderr);
    }
}

void release_prev_fiber() {
    if (t_fiber_ctx.prev_fiber) {
        t_fiber_ctx.prev_fiber->state.store(FiberIdle, std::memory_order_release);
        t_fiber_ctx.prev_fiber = nullptr;
    }
}

void enter_fiber(ServiceCall& call, OrbisFiber* fiber, uint64_t arg_on_run_to) {
    FiberRuntime* rt = get_or_create_runtime(fiber, false);
    const Address cur_fs = call.cpu.fsbase;
    const Address cur_gs = call.cpu.gsbase;

    if (rt->has_saved_state) {
        uint64_t* arg_out = rt->saved_arg_on_run_ptr;
        call.cpu = rt->saved_state;
        call.cpu.fsbase = cur_fs;
        call.cpu.gsbase = cur_gs;
        rt->has_saved_state = false;
        rt->saved_arg_on_run_ptr = nullptr;
        release_prev_fiber();
        if (arg_out) *arg_out = arg_on_run_to;
        call.cpu.gpr[AX] = 0;
        call.control_transferred = true;
        return;
    }

    Address stack_top = 0;
    if (fiber->addr_context != nullptr) {
        stack_top = (reinterpret_cast<Address>(fiber->addr_context) + fiber->size_context) & ~Address(15);
    } else {
        // Contextless fiber executes on the calling thread's stack below the saved caller frame.
        stack_top = (t_fiber_ctx.thread_saved.gpr[SP] - 128) & ~Address(15);
    }

    // System V AMD64 entry convention: RSP % 16 == 8 (return address slot pushed on stack).
    const Address entry_sp = stack_top - 8;
    *reinterpret_cast<Address*>(entry_sp) = 0;

    call.cpu.pc = fiber->entry;
    call.cpu.gpr.fill(0);
    call.cpu.gpr[SP] = entry_sp;
    call.cpu.gpr[DI] = fiber->arg_on_initialize;
    call.cpu.gpr[SI] = arg_on_run_to;
    call.cpu.flags = 0x202;
    call.cpu.fsbase = cur_fs;
    call.cpu.gsbase = cur_gs;
    if (fiber->flags & FiberFlagSetFpuRegs) {
        call.cpu.x87 = X87State{};
    }

    release_prev_fiber();
    call.control_transferred = true;
}

int32_t do_initialize(OrbisFiber* fiber, const char* name, uint64_t entry,
                      uint64_t arg_on_initialize, void* addr_context, uint64_t size_context,
                      const OrbisFiberOptParam* opt_param, uint32_t flags, uint32_t build_ver) {
    if (!fiber || !name || !entry) return ORBIS_FIBER_ERROR_NULL;
    if ((reinterpret_cast<uintptr_t>(fiber) & 7u) ||
        (reinterpret_cast<uintptr_t>(addr_context) & 15u)) {
        return ORBIS_FIBER_ERROR_ALIGNMENT;
    }
    if (opt_param && (reinterpret_cast<uintptr_t>(opt_param) & 7u)) {
        return ORBIS_FIBER_ERROR_ALIGNMENT;
    }
    if (size_context && size_context < ORBIS_FIBER_CONTEXT_MINIMUM_SIZE) {
        return ORBIS_FIBER_ERROR_RANGE;
    }
    if (size_context & 15u) return ORBIS_FIBER_ERROR_INVALID;
    if ((!addr_context && size_context) || (addr_context && !size_context)) {
        return ORBIS_FIBER_ERROR_INVALID;
    }
    if (opt_param && opt_param->magic != kFiberOptSignature) {
        return ORBIS_FIBER_ERROR_INVALID;
    }

    uint32_t user_flags = flags;
    if (build_ver >= kFw350) user_flags |= FiberFlagSetFpuRegs;
    if (g_context_size_check.load(std::memory_order_relaxed)) {
        user_flags |= FiberFlagContextSizeCheck;
    }

    std::strncpy(fiber->name, name, ORBIS_FIBER_MAX_NAME_LENGTH);
    fiber->name[ORBIS_FIBER_MAX_NAME_LENGTH] = '\0';
    fiber->entry = entry;
    fiber->arg_on_initialize = arg_on_initialize;
    fiber->addr_context = addr_context;
    fiber->size_context = size_context;
    fiber->context = nullptr;
    fiber->flags = user_flags;
    fiber->context_start = nullptr;
    fiber->context_end = nullptr;
    fiber->magic_start = kFiberSignature0;
    fiber->magic_end = kFiberSignature1;

    if (addr_context != nullptr) {
        fiber->context_start = addr_context;
        fiber->context_end = reinterpret_cast<uint8_t*>(addr_context) + size_context;
        *reinterpret_cast<uint64_t*>(addr_context) = kFiberStackSignature;
        if (user_flags & FiberFlagContextSizeCheck) {
            auto* start = reinterpret_cast<uint64_t*>(fiber->context_start);
            auto* end = reinterpret_cast<uint64_t*>(fiber->context_end);
            for (auto* p = start + 1; p < end; ++p) *p = kFiberStackSizeCheck;
        }
    }

    get_or_create_runtime(fiber, true);
    fiber->state.store(FiberIdle, std::memory_order_release);
    return ORBIS_OK;
}

bool do_run(ServiceCall& call, OrbisFiber* fiber, void* addr_context, uint64_t size_context,
            uint64_t arg_on_run_to, uint64_t* arg_on_return) {
    if (!fiber) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if ((reinterpret_cast<uintptr_t>(fiber) & 7u) ||
        (reinterpret_cast<uintptr_t>(addr_context) & 15u)) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    if (fiber->magic_start != kFiberSignature0 || fiber->magic_end != kFiberSignature1) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    if (t_fiber_ctx.active) {
        call.status(ORBIS_FIBER_ERROR_PERMISSION);
        return true;
    }
    if (addr_context != nullptr || size_context != 0) {
        int32_t res = attach_context(fiber, addr_context, size_context);
        if (res < 0) { call.status(res); return true; }
    }

    uint32_t expected = FiberIdle;
    if (!fiber->state.compare_exchange_strong(expected, FiberRun, std::memory_order_acq_rel)) {
        call.status(ORBIS_FIBER_ERROR_STATE);
        return true;
    }

    t_fiber_ctx.active = true;
    t_fiber_ctx.current_fiber = fiber;
    t_fiber_ctx.prev_fiber = nullptr;
    t_fiber_ctx.thread_saved = call.cpu;
    t_fiber_ctx.thread_saved.pc = *reinterpret_cast<const Address*>(call.cpu.gpr[SP]);
    t_fiber_ctx.thread_saved.gpr[SP] = call.cpu.gpr[SP] + sizeof(Address);
    t_fiber_ctx.thread_arg_on_return_ptr = arg_on_return;
    t_fiber_ctx.thread_rbp = call.cpu.gpr[5];

    enter_fiber(call, fiber, arg_on_run_to);
    return true;
}

bool do_switch(ServiceCall& call, OrbisFiber* fiber, void* addr_context, uint64_t size_context,
               uint64_t arg_on_run_to, uint64_t* arg_on_run) {
    if (!fiber) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if ((reinterpret_cast<uintptr_t>(fiber) & 7u) ||
        (reinterpret_cast<uintptr_t>(addr_context) & 15u)) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    if (fiber->magic_start != kFiberSignature0 || fiber->magic_end != kFiberSignature1) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    if (!t_fiber_ctx.active || !t_fiber_ctx.current_fiber) {
        call.status(ORBIS_FIBER_ERROR_PERMISSION);
        return true;
    }
    if (addr_context != nullptr || size_context != 0) {
        int32_t res = attach_context(fiber, addr_context, size_context);
        if (res < 0) { call.status(res); return true; }
    }

    uint32_t expected = FiberIdle;
    if (!fiber->state.compare_exchange_strong(expected, FiberRun, std::memory_order_acq_rel)) {
        call.status(ORBIS_FIBER_ERROR_STATE);
        return true;
    }

    OrbisFiber* cur_fiber = t_fiber_ctx.current_fiber;
    FiberRuntime* cur_rt = get_or_create_runtime(cur_fiber, false);
    if (cur_fiber->addr_context != nullptr) {
        cur_rt->saved_state = call.cpu;
        cur_rt->saved_state.pc = *reinterpret_cast<const Address*>(call.cpu.gpr[SP]);
        cur_rt->saved_state.gpr[SP] = call.cpu.gpr[SP] + sizeof(Address);
        cur_rt->saved_arg_on_run_ptr = arg_on_run;
        cur_rt->has_saved_state = true;
        check_stack_overflow(cur_fiber);
    } else {
        cur_rt->has_saved_state = false;
        cur_rt->saved_arg_on_run_ptr = nullptr;
    }

    t_fiber_ctx.prev_fiber = cur_fiber;
    t_fiber_ctx.current_fiber = fiber;
    enter_fiber(call, fiber, arg_on_run_to);
    return true;
}

ARMGT_SERVICE(sceFiberInitialize) {
    call.status(do_initialize(
        call.pointer<OrbisFiber>(0),
        call.pointer<const char>(1),
        call.arg(2),
        call.arg(3),
        call.pointer<void>(4),
        call.arg(5),
        call.pointer<const OrbisFiberOptParam>(6),
        0,
        static_cast<uint32_t>(call.arg(7))));
    return true;
}

ARMGT_SERVICE(_sceFiberInitializeWithInternalOptionImpl) {
    call.status(do_initialize(
        call.pointer<OrbisFiber>(0),
        call.pointer<const char>(1),
        call.arg(2),
        call.arg(3),
        call.pointer<void>(4),
        call.arg(5),
        call.pointer<const OrbisFiberOptParam>(6),
        static_cast<uint32_t>(call.arg(7)),
        static_cast<uint32_t>(call.arg(8))));
    return true;
}

ARMGT_SERVICE(sceFiberOptParamInitialize) {
    auto* opt_param = call.pointer<OrbisFiberOptParam>(0);
    if (!opt_param) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if (reinterpret_cast<uintptr_t>(opt_param) & 7u) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    opt_param->magic = kFiberOptSignature;
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberFinalize) {
    auto* fiber = call.pointer<OrbisFiber>(0);
    if (!fiber) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if (reinterpret_cast<uintptr_t>(fiber) & 7u) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    if (fiber->magic_start != kFiberSignature0 || fiber->magic_end != kFiberSignature1) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    uint32_t expected = FiberIdle;
    if (!fiber->state.compare_exchange_strong(expected, FiberTerminated, std::memory_order_acq_rel)) {
        call.status(ORBIS_FIBER_ERROR_STATE);
        return true;
    }
    destroy_runtime(fiber);
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberRun) {
    return do_run(call, call.pointer<OrbisFiber>(0), nullptr, 0,
                  call.arg(1), call.pointer<uint64_t>(2));
}

ARMGT_SERVICE(_sceFiberAttachContextAndRun) {
    return do_run(call, call.pointer<OrbisFiber>(0), call.pointer<void>(1),
                  call.arg(2), call.arg(3), call.pointer<uint64_t>(4));
}

ARMGT_SERVICE(sceFiberSwitch) {
    return do_switch(call, call.pointer<OrbisFiber>(0), nullptr, 0,
                     call.arg(1), call.pointer<uint64_t>(2));
}

ARMGT_SERVICE(_sceFiberAttachContextAndSwitch) {
    return do_switch(call, call.pointer<OrbisFiber>(0), call.pointer<void>(1),
                     call.arg(2), call.arg(3), call.pointer<uint64_t>(4));
}

ARMGT_SERVICE(sceFiberGetSelf) {
    auto** out_fiber = call.pointer<OrbisFiber*>(0);
    if (!out_fiber) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if (!t_fiber_ctx.active || !t_fiber_ctx.current_fiber) {
        call.status(ORBIS_FIBER_ERROR_PERMISSION);
        return true;
    }
    *out_fiber = t_fiber_ctx.current_fiber;
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberReturnToThread) {
    const uint64_t arg_on_return = call.arg(0);
    auto* arg_on_run = call.pointer<uint64_t>(1);
    if (!t_fiber_ctx.active || !t_fiber_ctx.current_fiber) {
        call.status(ORBIS_FIBER_ERROR_PERMISSION);
        return true;
    }

    OrbisFiber* cur_fiber = t_fiber_ctx.current_fiber;
    FiberRuntime* cur_rt = get_or_create_runtime(cur_fiber, false);
    if (cur_fiber->addr_context != nullptr) {
        cur_rt->saved_state = call.cpu;
        cur_rt->saved_state.pc = *reinterpret_cast<const Address*>(call.cpu.gpr[SP]);
        cur_rt->saved_state.gpr[SP] = call.cpu.gpr[SP] + sizeof(Address);
        cur_rt->saved_arg_on_run_ptr = arg_on_run;
        cur_rt->has_saved_state = true;
        check_stack_overflow(cur_fiber);
    } else {
        cur_rt->has_saved_state = false;
        cur_rt->saved_arg_on_run_ptr = nullptr;
    }

    const Address cur_fs = call.cpu.fsbase;
    const Address cur_gs = call.cpu.gsbase;
    uint64_t* thread_arg_out = t_fiber_ctx.thread_arg_on_return_ptr;
    call.cpu = t_fiber_ctx.thread_saved;
    call.cpu.fsbase = cur_fs;
    call.cpu.gsbase = cur_gs;
    if (thread_arg_out) *thread_arg_out = arg_on_return;
    call.cpu.gpr[AX] = 0;

    t_fiber_ctx.current_fiber = nullptr;
    t_fiber_ctx.prev_fiber = nullptr;
    t_fiber_ctx.thread_arg_on_return_ptr = nullptr;
    t_fiber_ctx.active = false;

    cur_fiber->state.store(FiberIdle, std::memory_order_release);
    call.control_transferred = true;
    return true;
}

ARMGT_SERVICE(sceFiberGetInfo) {
    auto* fiber = call.pointer<OrbisFiber>(0);
    auto* info = call.pointer<OrbisFiberInfo>(1);
    if (!fiber || !info) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if ((reinterpret_cast<uintptr_t>(fiber) & 7u) ||
        (reinterpret_cast<uintptr_t>(info) & 7u)) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    if (info->size != sizeof(OrbisFiberInfo)) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    if (fiber->magic_start != kFiberSignature0 || fiber->magic_end != kFiberSignature1) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    info->entry = fiber->entry;
    info->arg_on_initialize = fiber->arg_on_initialize;
    info->addr_context = fiber->addr_context;
    info->size_context = fiber->size_context;
    std::strncpy(info->name, fiber->name, ORBIS_FIBER_MAX_NAME_LENGTH);
    info->name[ORBIS_FIBER_MAX_NAME_LENGTH] = '\0';
    info->size_context_margin = static_cast<uint64_t>(-1);
    if ((fiber->flags & FiberFlagContextSizeCheck) && fiber->addr_context != nullptr) {
        auto* start = reinterpret_cast<uint64_t*>(fiber->context_start);
        auto* end = reinterpret_cast<uint64_t*>(fiber->context_end);
        uint64_t margin = 0;
        if (*start == kFiberStackSignature) {
            auto* p = start + 1;
            while (p < end && *p == kFiberStackSizeCheck) ++p;
            margin = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p) -
                                           reinterpret_cast<uintptr_t>(start + 1));
        }
        info->size_context_margin = margin;
    }
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberStartContextSizeCheck) {
    if (static_cast<uint32_t>(call.arg(0)) != 0) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    uint32_t expected = 0;
    if (!g_context_size_check.compare_exchange_strong(expected, 1u)) {
        call.status(ORBIS_FIBER_ERROR_STATE);
        return true;
    }
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberStopContextSizeCheck) {
    uint32_t expected = 1;
    if (!g_context_size_check.compare_exchange_strong(expected, 0u)) {
        call.status(ORBIS_FIBER_ERROR_STATE);
        return true;
    }
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberRename) {
    auto* fiber = call.pointer<OrbisFiber>(0);
    auto* name = call.pointer<const char>(1);
    if (!fiber || !name) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if (reinterpret_cast<uintptr_t>(fiber) & 7u) {
        call.status(ORBIS_FIBER_ERROR_ALIGNMENT);
        return true;
    }
    if (fiber->magic_start != kFiberSignature0 || fiber->magic_end != kFiberSignature1) {
        call.status(ORBIS_FIBER_ERROR_INVALID);
        return true;
    }
    std::strncpy(fiber->name, name, ORBIS_FIBER_MAX_NAME_LENGTH);
    fiber->name[ORBIS_FIBER_MAX_NAME_LENGTH] = '\0';
    call.status(ORBIS_OK);
    return true;
}

ARMGT_SERVICE(sceFiberGetThreadFramePointerAddress) {
    auto* out = call.pointer<uint64_t>(0);
    if (!out) { call.status(ORBIS_FIBER_ERROR_NULL); return true; }
    if (!t_fiber_ctx.active) {
        call.status(ORBIS_FIBER_ERROR_PERMISSION);
        return true;
    }
    *out = t_fiber_ctx.thread_rbp;
    call.status(ORBIS_OK);
    return true;
}

const NamedService services[] = {
#define S(name) {#name, name},
    S(sceFiberInitialize)
    S(_sceFiberInitializeWithInternalOptionImpl)
    S(sceFiberOptParamInitialize)
    S(sceFiberFinalize)
    S(sceFiberRun)
    S(_sceFiberAttachContextAndRun)
    S(sceFiberSwitch)
    S(_sceFiberAttachContextAndSwitch)
    S(sceFiberGetSelf)
    S(sceFiberReturnToThread)
    S(sceFiberGetInfo)
    S(sceFiberStartContextSizeCheck)
    S(sceFiberStopContextSizeCheck)
    S(sceFiberRename)
    S(sceFiberGetThreadFramePointerAddress)
#undef S
};

const bool registered = [] {
    register_services(std::begin(services), std::end(services));
    // Register exact PS4 libSceFiber NIDs directly (matches shadGT fiber.cpp).
    register_nid_service("hVYD7Ou2pCQ", sceFiberInitialize);
    register_nid_service("7+OJIpko9RY", _sceFiberInitializeWithInternalOptionImpl);
    register_nid_service("asjUJJ+aa8s", sceFiberOptParamInitialize);
    register_nid_service("JeNX5F-NzQU", sceFiberFinalize);
    register_nid_service("a0LLrZWac0M", sceFiberRun);
    register_nid_service("PFT2S-tJ7Uk", sceFiberSwitch);
    register_nid_service("p+zLIOg27zU", sceFiberGetSelf);
    register_nid_service("B0ZX2hx9DMw", sceFiberReturnToThread);
    register_nid_service("avfGJ94g36Q", _sceFiberAttachContextAndRun);
    register_nid_service("ZqhZFuzKT6U", _sceFiberAttachContextAndSwitch);
    register_nid_service("uq2Y5BFz0PE", sceFiberGetInfo);
    register_nid_service("Lcqty+QNWFc", sceFiberStartContextSizeCheck);
    register_nid_service("Kj4nXMpnM8Y", sceFiberStopContextSizeCheck);
    register_nid_service("JzyT91ucGDc", sceFiberRename);
    register_nid_service("0dy4JtMUcMQ", sceFiberGetThreadFramePointerAddress);
    return true;
}();

}  // namespace
}  // namespace armgt::aot
