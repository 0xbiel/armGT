#pragma once
// Native implementations of PS4 system-library functions.
// Services are registered by PS4 function name (ARMGT_SERVICES below); the generated
// aot_service_nids.inc maps import NIDs to those names (gen_service_nids.py). The runtime
// resolves an import at its first call, so adding a service only needs a relink
// (cpu-arm64/relink_aot.py), not a new stage.

#include "aot_state.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

namespace armgt::aot {

// A call from guest code, using the System V AMD64 calling convention of the PS4.
struct ServiceCall {
    ThreadState& cpu;
    const char* name;  // "('NID', ('library', version), 'module')"
    bool control_transferred = false;

    uint64_t arg(int index) const {
        static constexpr int registers[] = {DI, SI, DX, CX, R8, R9};
        if (index < 6) return cpu.gpr[registers[index]];
        // On entry the stack pointer addresses the return address; stack arguments follow it.
        uint64_t value;
        std::memcpy(&value, reinterpret_cast<const void*>(cpu.gpr[SP] + 8 + 8 * (index - 6)), 8);
        return value;
    }
    int32_t i32(int index) const { return int32_t(arg(index)); }
    template <class T>
    T* pointer(int index) const { return reinterpret_cast<T*>(arg(index)); }
    void result(uint64_t value) { cpu.gpr[AX] = value; }
    // 32-bit PS4 status codes are returned in EAX; callers that use 64-bit results see them
    // sign-extended, as with the retail libraries.
    void status(int32_t value) { cpu.gpr[AX] = uint64_t(int64_t(value)); }
};

// Returns false when the call cannot be serviced; the runtime then reports and stops.
using Service = bool (*)(ServiceCall&);

struct NamedService {
    const char* name;
    Service function;
};

// Registers services at static initialization; each service source file calls it once.
bool register_services(const NamedService* begin, const NamedService* end);

// Registers a single NID directly (used by shadGT HLE adapters that already carry exact NIDs).
bool register_nid_service(const char* nid, Service function);

// Looks up a native service for an import name of the form "('NID', ...)".
Service find_service(const char* import_name);

// errno of the calling guest thread, as returned by libkernel's __Error().
int* guest_errno();

// PS4 kernel error code for a host errno (FreeBSD and Darwin share these numbers).
inline int32_t kernel_error(int error) { return int32_t(0x80020000u | uint32_t(error)); }

// Runtime context accessors provided by aot_startup.cpp.
struct SegmentBacking {
    uint64_t guest_vaddr = 0;
    uint64_t size_bytes = 0;
    uint64_t file_offset = 0;
    uint32_t prot_flags = 0;
    std::string posix_path;
};

class DirectMemory;
class NativeSync;
DirectMemory* active_direct_memory();
NativeSync* active_native_sync();
std::span<const SegmentBacking> active_segment_backings();
void notify_runtime_ready();
uint32_t active_compiled_sdk_version();
// ARMGT_PS4_PRO=1 presents a PS4 Pro on a 4K TV: GT7 then uses its Pro graphics. ARMGT_PS4_PRO=2 has a 1080p TV.
inline int ps4_pro() {
    static const int mode = [] { const char* v = std::getenv("ARMGT_PS4_PRO"); return v && (*v == '1' || *v == '2') ? *v - '0' : 0; }();
    return mode;
}
// A PS4 Pro gives games 640 MiB more memory.
inline uint64_t ps4_pro_memory() { return ps4_pro() ? uint64_t(640) << 20 : 0; }
uint64_t active_process_time_us();
uint64_t active_tsc_frequency();
uint64_t active_read_tsc();
// Whether GT7 is photographing a car for a menu picture.
bool taking_garage_photo();
bool run_guest_callback(Address entry, uint64_t arg0 = 0);
bool run_guest_callback(Address entry, uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t& result);
// Loads a game module outside the stage, such as Logitech's wheel driver. Returns its ID, or 0.
int32_t load_optional_module(const char* guest_path);
bool optional_module_loaded();
uint64_t current_guest_thread();
uint64_t current_guest_pc();
uint64_t current_guest_sp();
// Registers and nearby stack of the guest code on this thread, for the crash log.
void write_guest_state(int fd);
// Ensures guest pages targeted by host kernel syscalls (read/pread/write/pwrite)
// have host read/write permissions lifted if GPU write-watch or ownership protected them.
bool prepare_guest_memory_access(const void* ptr, size_t size, bool is_write);

}  // namespace armgt::aot

// Defines `bool name(ServiceCall& call)` and records it for ARMGT_REGISTER_SERVICES.
#define ARMGT_SERVICE(name) static bool name(::armgt::aot::ServiceCall& call)
