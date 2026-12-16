#pragma once
// ABI boundary between the guest Mach-O executable (aot_entry.cpp + guest .o files)
// and the fast-relinkable native runtime shared library (libarmgt_runtime.dylib).

#include "aot_state.hpp"
#include "aot_threads.hpp"
#include "native_sync.hpp"

#include <cstddef>
#include <cstdint>

struct Target {
    Address pc;
    void (*function)(ThreadState*);
};
static_assert(sizeof(Target) == 16 && offsetof(Target, function) == 8);

struct Segment {
    Address start;
    size_t size;
    int protection;
    const char* file;
};

struct Module {
    const char* name;
    Address base, end, start, parameter;
};

enum class KernelFunction {
    Unavailable,
    SetThreadDestructor, TlsAddress,
    SetAtexitCount,
    SetAtexitReport,
    GetProcessParameter,
    GetSanitizerAllocator,
    SetApplicationHeap,
    HeapTraceInfo,
    Strchr, Strrchr, Strcmp, Strncmp, Strnlen, Memchr, Memset, Memcpy, Memmove, Memcmp, Strlen,
    AllocateDirect, AllocateMainDirect, ReserveVirtual, MapDirect, MapNamedDirect, EnableAliases,
    Unmap, CheckedRelease, Release, BatchMap,
    SemCreate, SemWait, SemSignal, SemPoll, SemCancel, SemDelete,
    CounterFrequency, Counter, ProcessMicros, ReadTsc, CompiledSdk,
    GetDirectMemorySize,
    IsNeoMode,
    SysmoduleIsLoaded, SysmoduleLoad, SysmoduleUnload
};

struct Import {
    Address pc;
    const char* name;
    KernelFunction function;
    armgt::aot::SyncOp sync;
    ThreadOp thread;
    bool orbis;
};

struct AotImageDesc {
    const Target* targets;
    size_t target_count;
    Address direct_memory_size;
    Address guard_address;
    Address executable_base;
    const TlsTemplate* tls_templates;
    size_t tls_template_count;
    const Segment* segments;
    size_t segment_count;
    const Module* images;
    size_t image_count;
    const Module* startup;
    size_t startup_count;
    const Import* imports;
    size_t import_count;
};

extern "C" int armgt_aot_main(int argc, char** argv, const AotImageDesc* image);
