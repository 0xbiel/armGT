// Native arm64 AOT runtime shared library (libarmgt_runtime.dylib).
#include "aot_runtime_api.hpp"
#include "aot_prx_module.hpp"
#include "aot_wheel.hpp"
#include "aot_direct_output.hpp"
#include "aot_target_index.hpp"
#include "aot_biquad.hpp"
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include "aot_livery.hpp"
#include "aot_local_shop.hpp"
#include "aot_garage_pictures.hpp"
#include "aot_local_style.hpp"
#include "aot_race_display.hpp"
#include "aot_race_options.hpp"
#include "aot_room_name.hpp"
#include "aot_lan.hpp"
#include "aot_server.hpp"
#include "native_direct_memory.hpp"
#include "aot_memory_access.hpp"
#include "aot_unwind.hpp"
#include <mach/mach_time.h>
#include "native_sync.hpp"
#include "aot_threads.hpp"
#include "aot_semaphore.hpp"
#include "aot_sysmodule_ids.hpp"
#include "aot_services.hpp"
#include <dlfcn.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>

#if !defined(__APPLE__) || !defined(__aarch64__)
#error This startup host requires Apple Silicon.
#endif

// libSceSysmodule: system libraries are provided natively, so loading a module only
// records a reference. Unknown ids report success, as the retail HLE does for GT7.
class SystemModules {
    static constexpr uint32_t NotLoaded = 0x80A90002, UnloadNotLoaded = 0x80A90003;
    std::mutex mutex;
    std::unordered_map<uint32_t, int> references;
    static bool known(uint32_t id) {
        return std::binary_search(std::begin(kSysmoduleIds), std::end(kSysmoduleIds), id);
    }
public:
    uint32_t is_loaded(uint32_t id) {
        if (!known(id)) return 0;
        std::lock_guard lock(mutex);
        auto it = references.find(id);
        return it != references.end() && it->second > 0 ? 0 : NotLoaded;
    }
    uint32_t load(uint32_t id) {
        if (!known(id)) return 0;
        std::lock_guard lock(mutex);
        ++references[id];
        return 0;
    }
    uint32_t unload(uint32_t id) {
        if (!known(id)) return 0;
        std::lock_guard lock(mutex);
        auto it = references.find(id);
        if (it == references.end() || it->second < 1) return UnloadNotLoaded;
        --it->second;
        return 0;
    }
};
using armgt::aot::SyncOp;

namespace {
std::vector<armgt::aot::SegmentBacking> g_segment_backings;
std::vector<std::string> g_temp_segment_files;
thread_local AotThread* t_current_thread = nullptr;

void cleanup_temp_segment_files() {
    for (const auto& p : g_temp_segment_files) {
        ::unlink(p.c_str());
    }
    g_temp_segment_files.clear();
}
}  // namespace

bool LoadData(const AotImageDesc& desc, const std::filesystem::path& directory) {
    mach_vm_address_t guard = desc.guard_address;
    if (mach_vm_allocate(mach_task_self(), &guard, sizeof(Address), VM_FLAGS_FIXED) != KERN_SUCCESS)
        return false;
    arc4random_buf(reinterpret_cast<void*>(guard), sizeof(Address));
    if (mprotect(reinterpret_cast<void*>(guard), sizeof(Address), PROT_READ))
        return false;
    const char* shm_env = std::getenv("ARMGT_SHM_PATH");
    const bool share_with_daemon = (shm_env && *shm_env);
    if (share_with_daemon) {
        std::atexit(cleanup_temp_segment_files);
    }
    for (size_t i = 0; i < desc.segment_count; ++i) {
        const auto& segment = desc.segments[i];
        mach_vm_address_t address = segment.start;
        const size_t aligned_size = (segment.size + 0x3fffull) & ~size_t(0x3fffull);
        if (mach_vm_allocate(mach_task_self(), &address, aligned_size, VM_FLAGS_FIXED) !=
            KERN_SUCCESS) {
            std::fprintf(stderr, "Cannot reserve data segment at %#llx\n", segment.start);
            return false;
        }
        const auto src_path = directory / segment.file;
        if (share_with_daemon && aligned_size > 0) {
            std::string backing_path;
            int fd = -1;
            const bool writable = (segment.protection & PROT_WRITE) != 0;
            if (!writable && segment.size == aligned_size) {
                backing_path = src_path.string();
                fd = ::open(backing_path.c_str(), O_RDONLY);
            } else {
                const char* tmp = std::getenv("TMPDIR");
                backing_path = (std::filesystem::path(tmp ? tmp : "/tmp") / "armgt-seg-XXXXXX").string();
                fd = ::mkstemp(backing_path.data());
                if (fd >= 0) {
                    g_temp_segment_files.push_back(backing_path);
                    if (::ftruncate(fd, static_cast<off_t>(aligned_size)) != 0) {
                        ::close(fd);
                        fd = -1;
                    } else {
                        std::ifstream in(src_path, std::ios::binary);
                        std::vector<char> buf(1024 * 1024);
                        size_t remaining = segment.size;
                        off_t off = 0;
                        while (remaining > 0 && in) {
                            size_t chunk = std::min(remaining, buf.size());
                            if (!in.read(buf.data(), static_cast<std::streamsize>(chunk))) {
                                ::close(fd);
                                fd = -1;
                                break;
                            }
                            if (::pwrite(fd, buf.data(), chunk, off) != static_cast<ssize_t>(chunk)) {
                                ::close(fd);
                                fd = -1;
                                break;
                            }
                            off += static_cast<off_t>(chunk);
                            remaining -= chunk;
                        }
                    }
                }
            }
            if (fd >= 0) {
                void* mapped = ::mmap(reinterpret_cast<void*>(address), aligned_size,
                                      segment.protection, MAP_FIXED | MAP_SHARED, fd, 0);
                ::close(fd);
                if (mapped != MAP_FAILED) {
                    g_segment_backings.push_back(armgt::aot::SegmentBacking{
                        segment.start, aligned_size, 0,
                        static_cast<uint32_t>(writable ? 3u : 1u), backing_path});
                    continue;
                }
            }
            std::fprintf(stderr, "Cannot share-map %s, falling back to private load\n", segment.file);
        }
        std::ifstream file(src_path, std::ios::binary);
        auto data = reinterpret_cast<char*>(address);
        if (!file.read(data, segment.size) || mprotect(data, aligned_size, segment.protection)) {
            std::fprintf(stderr, "Cannot load %s\n", segment.file);
            return false;
        }
    }
    return true;
}

struct BatchEntry {
    Address start, offset, length;
    uint8_t protection, type;
    uint16_t padding;
    int operation;
};
static_assert(sizeof(BatchEntry) == 32);

namespace armgt::aot { void (*ActiveTarget(Address pc))(ThreadState*); }

namespace armgt::aot { const PrxModule* active_optional_module(); }

struct Runtime {
    const AotImageDesc& image;
    armgt::aot::TargetIndex<Target> targets;
    std::span<const Module> images_span;
    std::span<const Module> startup_span;
    std::span<const Import> imports_span;
    std::span<const TlsTemplate> tls_span;

    // Development stages can feed observed indirect targets back to offline discovery.
    struct Coverage {
        std::span<const Module> images;
        FILE* file = nullptr;
        std::mutex lock;
        std::unordered_set<Address> seen;
        explicit Coverage(std::span<const Module> imgs) : images(imgs) {
            if (const char* path = std::getenv("ARMGT_AOT_COVERAGE")) {
                file = std::fopen(path, "wx");
                if (!file) { std::perror("AOT coverage"); std::exit(1); }
            }
        }
        ~Coverage() { if (file) std::fclose(file); }
        void record(Address pc) {
            std::lock_guard guard(lock);
            if (!seen.insert(pc).second) return;
            for (const auto& im : images)
                if (im.base <= pc && pc < im.end) {
                    std::fprintf(file, "%s+%#llx\n", im.name, pc - im.base);
                    break;
                }
        }
    } coverage;
    armgt::aot::NativeSync sync;
    AotSemaphores semaphores;
    armgt::aot::DirectMemory memory;

    using TargetFn = void (*)(ThreadState*);
    struct FastTarget {
        Address pc = 0;
        TargetFn fn = nullptr;
    };
    std::unordered_map<Address, const Import*> import_map;
    const bool trace_dmem = [] {
        const char* v = std::getenv("ARMGT_TRACE_DMEM");
        return v && *v && *v != '0';
    }();

    explicit Runtime(const AotImageDesc& desc)
        : image(desc),
          targets({desc.targets, desc.target_count}),
          images_span(desc.images, desc.image_count),
          startup_span(desc.startup, desc.startup_count),
          imports_span(desc.imports, desc.import_count),
          tls_span(desc.tls_templates, desc.tls_template_count),
          coverage(images_span),
          memory(desc.direct_memory_size + armgt::aot::ps4_pro_memory()),
          threads(tls_span, [this](AotThread& t, Address start, Address arg) {
              auto& state = t.cpu;
              state.pc = start;
              state.gpr[SP] = t.stack_top() - 8;
              *reinterpret_cast<Address*>(state.gpr[SP]) = returned;
              state.gpr[DI] = arg;
              return run(t);
          }) {
        import_map.reserve(imports_span.size() * 2 + 16);
        for (const auto& imp : imports_span) {
            import_map.emplace(imp.pc, &imp);
        }
    }

    static Address status(int err) { return err ? 0x80020000u | static_cast<unsigned>(err) : 0; }

    // Consecutive virtual pages frequently have descending or scattered backing
    // offsets. Keep the individual host mappings and publish their successful
    // prefix together. Fixed mappings leave the caller's start fields unchanged.
    bool try_map_pages(BatchEntry* entries, int count, int& done, int& err) {
        std::array<Address, 128> offsets;
        const int limit = std::min(count - done, static_cast<int>(offsets.size()));
        auto* first = entries + done;
        if (limit < 2 || !armgt::aot::accessible(first, limit * sizeof(BatchEntry), VM_PROT_READ)) return false;
        const auto table = reinterpret_cast<Address>(entries);
        const auto table_bytes = count * sizeof(BatchEntry);
        if (table > UINT64_MAX - table_bytes) return false;
        auto next = first->start;
        int n = 0;
        for (; n < limit; ++n) {
            const auto& e = first[n];
            if (e.operation != 0 || e.start != next || e.length != first->length ||
                e.protection != first->protection || e.length > UINT64_MAX - next ||
                (next < table + table_bytes && table < next + e.length)) break;
            offsets[n] = e.offset;
            next += e.length;
        }
        if (n < 2) return false;
        std::size_t mapped = 0;
        err = memory.map_fixed_pages(first->start, first->length, first->protection,
                                     std::span(offsets).first(n), mapped);
        done += static_cast<int>(mapped);
        return true;
    }

    bool batch_map(const ThreadState& state, int& err, int& done, int& operation) {
        auto entries = reinterpret_cast<BatchEntry*>(state.gpr[DI]);
        auto out = reinterpret_cast<int*>(state.gpr[DX]);
        if (out && !armgt::aot::accessible(out, sizeof(*out), VM_PROT_WRITE)) { err = EFAULT; return true; }
        for (; done < static_cast<int>(state.gpr[SI]); ++done) {
            if (entries && !armgt::aot::accessible(entries + done, sizeof(BatchEntry), VM_PROT_READ)) { err = EFAULT; break; }
            if (!entries || !entries[done].length) { err = EINVAL; break; }
            auto& e = entries[done];
            operation = e.operation;
            if (e.operation == 0) {
                // GT7 submits contiguous GPU pages as individual 64 KiB entries.
                // Register one physical span when all entries describe the same map.
                Address length = e.length;
                int next = done + 1;
                if (!(e.protection & 4) && !(length % memory.page)) {
                    for (; next < static_cast<int>(state.gpr[SI]); ++next) {
                        auto* candidate = entries + next;
                        if (!armgt::aot::accessible(candidate, sizeof(*candidate), VM_PROT_READ) ||
                            candidate->operation != 0 || candidate->protection != e.protection ||
                            !candidate->length || candidate->length % memory.page ||
                            length > UINT64_MAX - e.start || candidate->start != e.start + length ||
                            length > UINT64_MAX - e.offset || candidate->offset != e.offset + length ||
                            candidate->length > UINT64_MAX - length) break;
                        length += candidate->length;
                    }
                }
                if (next > done + 1) {
                    // A failed combined map must report the first failing entry and keep its prefix.
                    Address fixed = e.start;
                    err = memory.map(&fixed, length, e.protection, 0x10, e.offset, 0);
                    if (!err) {
                        if (trace_dmem) std::fprintf(stderr,
                            "[dmem] BatchMap mapped %d entries at %#llx+%#llx off=%#llx prot=%#x\n",
                            next - done, (unsigned long long)e.start, (unsigned long long)length,
                            (unsigned long long)e.offset, e.protection);
                        done = next - 1;
                        continue;
                    }
                }
                if (next == done + 1 && try_map_pages(entries, static_cast<int>(state.gpr[SI]), done, err)) {
                    if (err) break;
                    --done;
                    continue;
                }
                // Fixed addresses are input only; the batch table may be watched or read-only.
                Address fixed = e.start;
                err = memory.map(&fixed, e.length, e.protection, 0x10, e.offset, 0);
            }
            else if (e.operation == 1) {
                Address length = e.length;
                int next = done + 1;
                if (!(length % memory.page)) {
                    for (; next < static_cast<int>(state.gpr[SI]); ++next) {
                        auto* candidate = entries + next;
                        if (!armgt::aot::accessible(candidate, sizeof(*candidate), VM_PROT_READ) ||
                            candidate->operation != 1 || !candidate->length || candidate->length % memory.page ||
                            length > UINT64_MAX - e.start || candidate->start != e.start + length ||
                            candidate->length > UINT64_MAX - length) break;
                        length += candidate->length;
                    }
                }
                if (next > done + 1) {
                    err = memory.unmap_batch(e.start, length);
                    if (!err) {
                        done = next - 1;
                        continue;
                    }
                }
                err = memory.unmap_batch(e.start, e.length);
            }
            else if (e.operation == 2 || e.operation == 4) err = memory.protect(e.start, e.length, e.protection);
            else if (e.operation == 3) {
                Address fixed = e.start;
                err = memory.map_flexible(&fixed, e.length, e.protection, 0x10);
            }
            else {
                std::fprintf(stderr, "Unsupported batch operation %d at entry %d\n", e.operation, done);
                return false;
            }
            if (trace_dmem && (err || done < 8)) {
                std::fprintf(stderr, "[dmem] BatchMap entry=%d/%d op=%d start=%#llx off=%#llx len=%#llx prot=%#x err=%d\n",
                             done, static_cast<int>(state.gpr[SI]), e.operation,
                             static_cast<unsigned long long>(e.start),
                             static_cast<unsigned long long>(e.offset),
                             static_cast<unsigned long long>(e.length), e.protection, err);
            }
            if (err) break;
        }
        if (out) *out = done;
        return true;
    }

    Address heap_trace_mask = 0;
    std::array<Address, 64> heap_states{};
    Address application_heap_table = 0;
    const Address initial_ticks = mach_absolute_time();
    const mach_timebase_info_data_t timebase = [] { mach_timebase_info_data_t tb; mach_timebase_info(&tb); return tb; }();
    static constexpr Address returned = UINT64_MAX;
    AotThreads threads;
    Address atexit_count = 0;
    Address atexit_report = 0;
    SystemModules system_modules;
    // Imports resolved to native services by NID at their first call.
    std::mutex service_mutex;
    std::unordered_map<Address, armgt::aot::Service> services;
    std::unordered_set<Address> stubbed;
    // ARMGT_STUB_UNKNOWN=1 makes unimplemented imports return 0 (logged once each) so a
    // boot can be surveyed; it is a discovery aid, not a substitute for a service.
    const bool stub_unknown = [] {
        const char* value = std::getenv("ARMGT_STUB_UNKNOWN");
        return value && *value && *value != '0';
    }();

    bool CallService(const Import& symbol, ThreadState& state, bool& control_transferred) {
        struct TlsServiceSlot {
            const Runtime* owner = nullptr;
            Address pc = 0;
            armgt::aot::Service service = nullptr;
            bool resolved = false;
        };
        static constexpr size_t kTlsSlots = 64;
        thread_local std::array<TlsServiceSlot, kTlsSlots> tls_cache{};
        const size_t slot_idx = static_cast<size_t>((symbol.pc ^ (symbol.pc >> 6)) & (kTlsSlots - 1));
        auto& slot = tls_cache[slot_idx];
        armgt::aot::Service service = nullptr;
        bool first_stub = false;
        if (slot.resolved && slot.owner == this && slot.pc == symbol.pc) {
            service = slot.service;
        } else {
            {
                std::lock_guard lock(service_mutex);
                auto it = services.find(symbol.pc);
                if (it == services.end()) it = services.emplace(symbol.pc, armgt::aot::find_service(symbol.name)).first;
                service = it->second;
                if (!service && stub_unknown) first_stub = stubbed.insert(symbol.pc).second;
            }
            slot = {this, symbol.pc, service, true};
        }
        if (service) {
            armgt::aot::ServiceCall call{state, symbol.name};
            const bool ok = service(call);
            control_transferred = call.control_transferred;
            return ok;
        }
        if (!stub_unknown) return false;
        if (first_stub) {
            std::fprintf(stderr, "Stubbed %s (rdi=%#llx rsi=%#llx rdx=%#llx)\n", symbol.name,
                         static_cast<unsigned long long>(state.gpr[DI]), static_cast<unsigned long long>(state.gpr[SI]),
                         static_cast<unsigned long long>(state.gpr[DX]));
        }
        state.gpr[AX] = 0;
        return true;
    }

    bool Call(const Import &symbol, AotThread &thread) {
        auto& state = thread.cpu;
        auto& r = state.gpr;
        auto* out = reinterpret_cast<Address*>(r[DI]);
        static thread_local const char* last_import_name = nullptr;
        last_import_name = symbol.name;
        switch (symbol.function) {
        case KernelFunction::Strchr:
            r[AX] = reinterpret_cast<Address>(std::strchr(reinterpret_cast<const char*>(out),int(r[SI])));
            break;
        case KernelFunction::Strrchr:
            r[AX] = reinterpret_cast<Address>(std::strrchr(reinterpret_cast<const char*>(out),int(r[SI])));
            break;
        case KernelFunction::Strcmp:
            r[AX] = static_cast<uint32_t>(std::strcmp(reinterpret_cast<const char*>(out),reinterpret_cast<const char*>(r[SI])));
            break;
        case KernelFunction::Strncmp:
            r[AX] = static_cast<uint32_t>(std::strncmp(reinterpret_cast<const char*>(out),reinterpret_cast<const char*>(r[SI]),r[DX]));
            break;
        case KernelFunction::Strnlen:
            r[AX] = strnlen(reinterpret_cast<const char*>(out),r[SI]);
            break;
        case KernelFunction::Memchr:
            r[AX] = reinterpret_cast<Address>(std::memchr(out,int(r[SI]),r[DX]));
            break;
        case KernelFunction::Memset:
            r[AX] = reinterpret_cast<Address>(std::memset(out, int(r[SI]), r[DX]));
            break;
        case KernelFunction::Memcpy:
            r[AX] = reinterpret_cast<Address>(std::memcpy(out, reinterpret_cast<void*>(r[SI]), r[DX]));
            break;
        case KernelFunction::Memmove:
            r[AX] = reinterpret_cast<Address>(std::memmove(out, reinterpret_cast<void*>(r[SI]), r[DX]));
            break;
        case KernelFunction::Memcmp:
            r[AX] = static_cast<uint32_t>(std::memcmp(out, reinterpret_cast<void*>(r[SI]), r[DX]));
            break;
        case KernelFunction::Strlen:
            r[AX] = std::strlen(reinterpret_cast<const char*>(out));
            break;
        case KernelFunction::AllocateDirect:
            r[AX] = status(armgt::aot::allocate_guest_direct(memory, r[DI], r[SI], r[DX], r[CX], r[R8],
                                                            reinterpret_cast<Address*>(r[R9])));
            break;
        case KernelFunction::AllocateMainDirect:
            r[AX] = status(armgt::aot::allocate_guest_direct(memory, 0, image.direct_memory_size + armgt::aot::ps4_pro_memory(), r[DI], r[SI],
                                                            r[DX], reinterpret_cast<Address*>(r[CX])));
            break;
        case KernelFunction::ReserveVirtual: {
            Address in_addr = out ? *out : 0;
            r[AX] = status(memory.reserve(out, r[SI], r[DX], r[CX]));
            if (trace_dmem) {
                std::fprintf(stderr, "[dmem] ReserveVirtual in=%#llx out=%#llx len=%#llx flags=%#x align=%#llx -> %#llx\n",
                             static_cast<unsigned long long>(in_addr),
                             out ? static_cast<unsigned long long>(*out) : 0ull,
                             static_cast<unsigned long long>(r[SI]),
                             static_cast<unsigned>(r[DX]),
                             static_cast<unsigned long long>(r[CX]),
                             static_cast<unsigned long long>(r[AX]));
            }
            break;
        }
        case KernelFunction::MapNamedDirect: {
            const char* name = *reinterpret_cast<const char**>(r[SP]+8);
            if (!name || strnlen(name,32) == 32) {
                r[AX] = status(name ? ENAMETOOLONG : EFAULT);
                break;
            }
            [[fallthrough]];
        }
        case KernelFunction::MapDirect: {
            Address in_addr = out ? *out : 0;
            r[AX] = status(memory.map(out, r[SI], r[DX], r[CX], r[R8], r[R9]));
            if (trace_dmem) {
                std::fprintf(stderr, "[dmem] MapDirect in=%#llx out=%#llx len=%#llx prot=%#x flags=%#x off=%#llx align=%#llx -> %#llx\n",
                             static_cast<unsigned long long>(in_addr),
                             out ? static_cast<unsigned long long>(*out) : 0ull,
                             static_cast<unsigned long long>(r[SI]),
                             static_cast<unsigned>(r[DX]), static_cast<unsigned>(r[CX]),
                             static_cast<unsigned long long>(r[R8]),
                             static_cast<unsigned long long>(r[R9]),
                             static_cast<unsigned long long>(r[AX]));
            }
            break;
        }
        case KernelFunction::BatchMap: {
            int err = 0;
            int done = 0, operation = -1;
            if (!batch_map(state, err, done, operation)) return false;
            r[AX] = status(err);
            if (err && !trace_dmem) {
                static std::atomic_uint64_t failures{};
                const auto n = failures.fetch_add(1, std::memory_order_relaxed) + 1;
                if (std::has_single_bit(n))
                    std::fprintf(stderr, "[armgt-dmem] op=batch errno=%d n=%llu entries=%d done=%d operation=%d\n",
                                 err, static_cast<unsigned long long>(n), static_cast<int>(r[SI]), done, operation);
            }
            if (trace_dmem && err) {
                std::fprintf(stderr, "[dmem] BatchMap FAILED err=%d -> %#llx\n",
                             err, static_cast<unsigned long long>(r[AX]));
                std::fflush(stderr);
            }
            break;
        }
        case KernelFunction::Unmap:
            r[AX] = status(memory.unmap(r[DI],r[SI]));
            break;
        case KernelFunction::Release:
        case KernelFunction::CheckedRelease:
            r[AX] = status(memory.release(r[DI],r[SI],symbol.function == KernelFunction::CheckedRelease));
            break;
        case KernelFunction::EnableAliases:
            memory.enable_aliases();
            r[AX] = 0;
            break;
        case KernelFunction::TlsAddress: {
            if (!out || !out[0] || out[0] > tls_span.size() ||
                out[1] >= tls_span[out[0] - 1].size) {
                std::fprintf(stderr, "Invalid ELF TLS index\n");
                return false;
            }
            r[AX] = thread.dtv[out[0] + 1] + out[1];
            break;
        }
        case KernelFunction::SetThreadDestructor:
            threads.thread_destructor.store(state.gpr[DI]);
            break;
        case KernelFunction::SetAtexitCount:
            atexit_count = state.gpr[DI];
            break;
        case KernelFunction::SetAtexitReport:
            atexit_report = state.gpr[DI];
            break;
        case KernelFunction::HeapTraceInfo: {
            struct HeapInfo {
                Address size;
                uint32_t flags, segment_info;
                Address *mask;
                Address *table;
            };
            auto info = reinterpret_cast<HeapInfo *>(state.gpr[DI]);
            info->segment_info = 0;
            info->mask = &heap_trace_mask;
            info->table = heap_states.data();
            break;
        }
        case KernelFunction::SetApplicationHeap:
            application_heap_table = state.gpr[DI];
            break;
        case KernelFunction::SemCreate:
            r[AX] = status(r[SI] ? semaphores.create(reinterpret_cast<uint32_t*>(out),r[DX],r[CX],r[R8]) : EINVAL);
            break;
        case KernelFunction::SemWait:
        case KernelFunction::SemPoll: {
            bool poll = symbol.function == KernelFunction::SemPoll;
            r[AX] = status(semaphores.wait(r[DI],r[SI],thread.attr.priority,
                poll ? nullptr : reinterpret_cast<uint32_t*>(r[DX]),poll));
            break;
        }
        case KernelFunction::SemSignal:
            r[AX] = status(semaphores.signal(r[DI],r[SI]));
            break;
        case KernelFunction::SemCancel:
            r[AX] = status(semaphores.cancel(r[DI],r[SI],reinterpret_cast<int*>(r[DX])));
            break;
        case KernelFunction::SemDelete:
            r[AX] = status(semaphores.remove(r[DI]));
            break;
        case KernelFunction::CounterFrequency:
            r[AX] = uint64_t(1000000000) * timebase.denom / timebase.numer;
            break;
        case KernelFunction::Counter:
            r[AX] = mach_absolute_time() - initial_ticks;
            break;
        case KernelFunction::ReadTsc:
            r[AX] = mach_absolute_time();
            break;
        case KernelFunction::ProcessMicros:
            r[AX] = static_cast<__uint128_t>(mach_absolute_time()-initial_ticks) * timebase.numer / timebase.denom / 1000;
            break;
        case KernelFunction::CompiledSdk:
            if (!out || !images_span[0].parameter) r[AX] = status(EINVAL);
            else if (!armgt::aot::accessible(out, 4, VM_PROT_WRITE)) r[AX] = status(EFAULT);
            else {
                std::memcpy(out, reinterpret_cast<void*>(images_span[0].parameter + 16), 4);
                r[AX] = 0;
            }
            break;
        case KernelFunction::GetDirectMemorySize:
            state.gpr[AX] = image.direct_memory_size + armgt::aot::ps4_pro_memory();
            break;
        case KernelFunction::SysmoduleIsLoaded:
            if (!(r[DI] & 0xffff)) {
                std::fprintf(stderr, "sceSysmoduleIsLoaded: invalid id 0\n");
                return false;
            }
            r[AX] = system_modules.is_loaded(r[DI] & 0xffff);
            break;
        case KernelFunction::SysmoduleLoad:
            if (!(r[DI] & 0xffff)) {
                std::fprintf(stderr, "sceSysmoduleLoadModule: invalid id 0\n");
                return false;
            }
            r[AX] = system_modules.load(r[DI] & 0xffff);
            break;
        case KernelFunction::SysmoduleUnload:
            if (!(r[DI] & 0xffff)) {
                std::fprintf(stderr, "sceSysmoduleUnloadModule: invalid id 0\n");
                return false;
            }
            r[AX] = system_modules.unload(r[DI] & 0xffff);
            break;
        case KernelFunction::IsNeoMode:
            state.gpr[AX] = 0;  // See ps4_pro(): only the graphics setup hears that this is a Pro.
            break;
        case KernelFunction::GetProcessParameter:
            state.gpr[AX] = images_span[0].parameter;
            break;
        case KernelFunction::GetSanitizerAllocator:
            state.gpr[AX] = 0;
            break;
        case KernelFunction::Unavailable: {
            if (symbol.thread != ThreadOp::None) {
                bool error;
                auto value = threads.call(thread,symbol.thread,error);
                r[AX] = error && symbol.orbis ? status(static_cast<int>(value)) : value;
                if (thread.exiting) { state.pc = returned; return true; }
                break;
            }
            if (symbol.sync == SyncOp::None) {
                bool control_transferred = false;
                if (!CallService(symbol, state, control_transferred)) return false;
                if (control_transferred) return true;
                break;
            }
            int err = sync.call(symbol.sync, out, r[SI], thread.handle());
            r[AX] = symbol.orbis ? status(err) : err;
            break;
        }
        }
        std::memcpy(&state.pc, reinterpret_cast<void *>(state.gpr[SP]), sizeof(Address));
        state.gpr[SP] += sizeof(Address);
        return true;
    }
    std::filesystem::path stage_dir;
    std::mutex jit_mutex;
    std::unordered_map<Address, TargetFn> jit_targets;
    std::atomic<size_t> jit_target_count{0};

    void load_jit_dylib_locked(const std::filesystem::path& dylib_path) {
        void* handle = ::dlopen(dylib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "[armgt-jit] dlopen(%s) failed: %s\n", dylib_path.c_str(), ::dlerror());
            return;
        }
        std::ifstream syms(dylib_path.parent_path() / (dylib_path.stem().string() + ".syms"));
        std::string line;
        while (std::getline(syms, line)) {
            constexpr std::string_view prefix = "_armgt_guest_";
            if (!line.starts_with(prefix)) continue;
            // dlsym omits the leading underscore on Mach-O.
            void* fn = ::dlsym(handle, line.c_str() + 1);
            if (!fn) continue;
            Address pc = std::strtoull(line.c_str() + prefix.size(), nullptr, 16);
            if (jit_targets.emplace(pc, reinterpret_cast<TargetFn>(fn)).second) {
                jit_target_count.fetch_add(1, std::memory_order_release);
            }
        }
    }

    // Writable cache for on-demand JIT dylibs. A packaged app keeps its stage read-only
    // (inside the signed bundle) and points ARMGT_JIT_CACHE_DIR at its data folder.
    std::filesystem::path writable_jit_cache_dir() const {
        if (const char* dir = std::getenv("ARMGT_JIT_CACHE_DIR"); dir && *dir) return dir;
        return stage_dir / "runtime/jit-cache";
    }

    void preload_jit_cache() {
        std::lock_guard lock(jit_mutex);
        size_t files = 0;
        const auto stage_cache = stage_dir / "runtime/jit-cache";
        const auto user_cache = writable_jit_cache_dir();
        std::vector<std::filesystem::path> cache_dirs{stage_cache};
        if (std::error_code eq_ec; !std::filesystem::equivalent(user_cache, stage_cache, eq_ec)) {
            cache_dirs.push_back(user_cache);
        }
        for (const auto& cache_dir : cache_dirs) {
            std::error_code ec;
            if (!std::filesystem::is_directory(cache_dir, ec)) continue;
            for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
                if (entry.path().extension() == ".dylib") {
                    load_jit_dylib_locked(entry.path());
                    ++files;
                }
            }
        }
        if (files > 0) {
            std::fprintf(stderr, "[armgt-jit] Preloaded %zu cached JIT dylibs (%zu targets)\n",
                         files, jit_targets.size());
        }
    }

    TargetFn jit_compile_target(const Module& im, Address pc) {
        std::lock_guard lock(jit_mutex);
        if (auto it = jit_targets.find(pc); it != jit_targets.end()) return it->second;

        const char* elf_dir_env = std::getenv("ARMGT_ELF_DIR");
        const char* app0_env = std::getenv("ARMGT_APP0");
        std::filesystem::path elf_dir = (elf_dir_env && *elf_dir_env) ? std::filesystem::path(elf_dir_env)
            : (app0_env && *app0_env) ? std::filesystem::path(app0_env) / "elf"
                                      : std::filesystem::path();
        std::filesystem::path elf_path = (std::strcmp(im.name, "eboot.bin") == 0)
            ? (elf_dir / im.name)
            : (elf_dir / "sce_module" / im.name);
        if (!std::filesystem::is_regular_file(elf_path)) {
            if (const char* app0 = std::getenv("ARMGT_APP0")) {
                auto alt = (std::strcmp(im.name, "eboot.bin") == 0)
                    ? (std::filesystem::path(app0) / "elf" / im.name)
                    : (std::filesystem::path(app0) / "elf/sce_module" / im.name);
                if (std::filesystem::is_regular_file(alt)) elf_path = alt;
            }
        }
        if (!std::filesystem::is_regular_file(elf_path)) return nullptr;

        auto cache_dir = writable_jit_cache_dir();
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "%s-%llx.dylib",
                      im.name, static_cast<unsigned long long>(pc - im.base));
        auto dylib_path = cache_dir / name_buf;
        if (!std::filesystem::is_regular_file(dylib_path)) {
            const char* py_env = std::getenv("ARMGT_JIT_PYTHON");
            std::string py = (py_env && *py_env)
                ? py_env
                : "local/native-cpu-tools/venv/bin/python";
            const char* script_env = std::getenv("ARMGT_JIT_SCRIPT");
            std::string script = (script_env && *script_env)
                ? script_env
                : "cpu-arm64/jit_one.py";
            char base_hex[32], off_hex[32];
            std::snprintf(base_hex, sizeof(base_hex), "0x%llx", static_cast<unsigned long long>(im.base));
            std::snprintf(off_hex, sizeof(off_hex), "0x%llx", static_cast<unsigned long long>(pc - im.base));
            pid_t pid = ::fork();
            if (pid == 0) {
                ::execl(py.c_str(), py.c_str(), script.c_str(),
                        elf_path.c_str(), base_hex, off_hex, dylib_path.c_str(), nullptr);
                ::_exit(127);
            }
            int st = 0;
            if (pid < 0 || ::waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                return nullptr;
            }
        }
        load_jit_dylib_locked(dylib_path);
        auto it = jit_targets.find(pc);
        if (it != jit_targets.end()) {
            std::fprintf(stderr, "[armgt-jit] Compiled %s+%#llx on demand (cache=%zu targets)\n",
                         im.name, static_cast<unsigned long long>(pc - im.base), jit_targets.size());
            std::fflush(stderr);
            return it->second;
        }
        return nullptr;
    }

    // A module that prx_module.py compiled. It is loaded once and never removed.
    std::atomic<const PrxModule*> optional_module{nullptr};

    const Import* optional_import(Address pc) const {
        const auto* module = optional_module.load(std::memory_order_acquire);
        if (!module || pc < module->imports[0].pc) return nullptr;
        const auto index = (pc - module->imports[0].pc) / 0x4000;
        return index < module->import_count && module->imports[index].pc == pc ? &module->imports[index] : nullptr;
    }

    // ARMGT_WHEEL_TRACE: log each driver call's result when it changes, and call counts every five seconds.
    static bool TraceModuleCall(armgt::aot::ServiceCall& call, const PrxModule& module, size_t index) {
        double number;
        std::memcpy(&number, &call.cpu.xmm[0], sizeof(number));
        const uint64_t a = call.arg(0), b = call.arg(1), c = call.arg(2);
        uint64_t result = 0;
        if (!armgt::aot::run_guest_callback(module.exports[index].pc, a, b, c, result)) return false;
        call.result(result);
        if (module.exports[index].pc - module.base == 0x3e130 && b && uint32_t(result) == 0) {
            // logiWheelRead: buttons, and the wheel's extra buttons (+, -, dial).
            static std::atomic<uint64_t> last{0};
            uint32_t buttons, extra;
            std::memcpy(&buttons, reinterpret_cast<const void*>(b + 0x13), 4);
            std::memcpy(&extra, reinterpret_cast<const void*>(b + 0x1b), 4);
            const uint64_t now = uint64_t(extra) << 32 | buttons;
            if (last.exchange(now) != now) std::fprintf(stderr, "[armgt-wheel] buttons %#x extra %#x\n", buttons, extra);
        }
        struct Seen { uint64_t calls = 0; uint32_t result = ~0u; double number = 0; };
        static std::mutex mutex;
        static std::vector<Seen> seen(module.export_count);
        static auto since = std::chrono::steady_clock::now();
        std::lock_guard lock(mutex);
        auto& s = seen[index];
        const auto offset = (unsigned long long)(module.exports[index].pc - module.base);
        if (s.result != uint32_t(result))
            std::fprintf(stderr, "[armgt-wheel] driver+%#llx(%#llx, %#llx, %#llx; %g) = %#x\n", offset, (unsigned long long)a,
                         (unsigned long long)b, (unsigned long long)c, number, unsigned(result));
        s.result = uint32_t(result);
        s.number = number;
        ++s.calls;
        if (const auto now = std::chrono::steady_clock::now(); now - since >= std::chrono::seconds(5)) {
            since = now;
            std::string line;
            char text[96];
            for (size_t i = 0; i < seen.size(); ++i) {
                if (!seen[i].calls) continue;
                std::snprintf(text, sizeof(text), " %llx:%llu(%.3g)", (unsigned long long)(module.exports[i].pc - module.base),
                              (unsigned long long)seen[i].calls, seen[i].number);
                line += text;
                seen[i].calls = 0;
            }
            std::fprintf(stderr, "[armgt-wheel] driver calls:%s\n", line.c_str());
        }
        return true;
    }

    // The game's import of a module function continues in the module's own code.
    static bool EnterOptionalModule(armgt::aot::ServiceCall& call) {
        const auto* module = armgt::aot::active_optional_module();
        const char* nid = std::strchr(call.name, '\'');
        if (!module || !nid) return false;
        ++nid;
        const size_t length = std::strcspn(nid, "'");
        for (size_t i = 0; i < module->export_count; ++i) {
            const auto& e = module->exports[i];
            if (std::strlen(e.nid) == length && std::memcmp(e.nid, nid, length) == 0) {
                static const bool tracing = [] { const char* v = std::getenv("ARMGT_WHEEL_TRACE"); return v && *v && *v != '0'; }();
                if (tracing) return TraceModuleCall(call, *module, i);
                call.cpu.pc = e.pc;
                call.control_transferred = true;
                return true;
            }
        }
        return false;
    }

    std::filesystem::path build_optional_module(const std::string& name, bool build) {
        const char* elf = std::getenv("ARMGT_ELF_DIR");
        const char* app0 = std::getenv("ARMGT_APP0");
        const auto elf_dir = elf && *elf ? std::filesystem::path(elf) : app0 && *app0 ? std::filesystem::path(app0) / "elf" : "";
        std::error_code ec;
        const auto size = std::filesystem::file_size(elf_dir / name, ec);
        if (ec) return {};
        const auto cache = writable_jit_cache_dir();
        const auto library = cache / (name + "-" + std::to_string(size) + "-v" + std::to_string(PrxModule::current) + ".armgt-module");
        if (std::filesystem::is_regular_file(library, ec)) return library;
        const auto setting = [](const char* name) -> std::string { const char* v = std::getenv(name); return v ? v : ""; };
        std::string python = setting("ARMGT_MODULE_PYTHON"), script = setting("ARMGT_MODULE_SCRIPT");
        std::string compiler = setting("ARMGT_MODULE_COMPILER");
        if (script.empty() && !setting("ARMGT_JIT_SCRIPT").empty()) {
            python = setting("ARMGT_JIT_PYTHON");
            script = std::filesystem::path(setting("ARMGT_JIT_SCRIPT")).parent_path() / "prx_module.py";
            compiler = setting("ARMGT_RECOMPILER");
        }
        if (!build || python.empty() || script.empty() || compiler.empty()) return {};
        std::filesystem::create_directories(cache, ec);
        std::fprintf(stderr, "[armgt-wheel] Preparing the game's own wheel driver\n");
        const pid_t pid = ::fork();
        if (pid == 0) {
            // Keep the signed app unchanged: Python must not write its bytecode there.
            ::execl(python.c_str(), python.c_str(), "-B", script.c_str(), elf_dir.c_str(), name.c_str(), library.c_str(),
                    "--compiler", compiler.c_str(), nullptr);
            ::_exit(127);
        }
        int status = 0;
        while (pid > 0 && ::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (pid < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
            std::fprintf(stderr, "[armgt-wheel] The wheel driver could not be prepared\n");
            return {};
        }
        return library;
    }

    int32_t load_module(const std::filesystem::path& library) {
        void* handle = ::dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
        const auto* module = handle ? static_cast<const PrxModule*>(::dlsym(handle, "armgt_prx_module")) : nullptr;
        if (!module || module->version != PrxModule::current) {
            std::fprintf(stderr, "[armgt-wheel] Cannot load %s: %s\n", library.c_str(), module ? "wrong version" : ::dlerror());
            return 0;
        }
        for (const auto& im : images_span) {
            if (module->base < im.end && im.base < module->end) {
                std::fprintf(stderr, "[armgt-wheel] The wheel driver doesn't fit this stage\n");
                return 0;
            }
        }
        for (size_t i = 0; i < module->segment_count; ++i) {
            const auto& segment = module->segments[i];
            mach_vm_address_t address = segment.start;
            if (mach_vm_allocate(mach_task_self(), &address, (segment.size + 0x3fff) & ~size_t(0x3fff), VM_FLAGS_FIXED) != KERN_SUCCESS) {
                std::fprintf(stderr, "[armgt-wheel] Cannot place the wheel driver at %#llx\n", (unsigned long long)segment.start);
                return 0;
            }
            std::memcpy(reinterpret_cast<void*>(segment.start), segment.data, segment.size);
            ::mprotect(reinterpret_cast<void*>(segment.start), segment.size, segment.protection);
        }
        {
            std::lock_guard lock(jit_mutex);
            for (size_t i = 0; i < module->target_count; ++i) jit_targets.emplace(module->targets[i].pc, module->targets[i].function);
            jit_target_count.fetch_add(module->target_count, std::memory_order_release);
        }
        optional_module.store(module, std::memory_order_release);
        for (size_t i = 0; i < module->export_count; ++i) armgt::aot::register_nid_service(module->exports[i].nid, EnterOptionalModule);
        uint64_t result = 0;
        if (module->start && (!armgt::aot::run_guest_callback(module->start, 0, 0, 0, result) || int32_t(result) < 0)) {
            std::fprintf(stderr, "[armgt-wheel] The wheel driver did not start: %#x\n", unsigned(result));
            return 0;
        }
        std::fprintf(stderr, "[armgt-wheel] Loaded %s (%zu entry points)\n", module->name, module->target_count);
        return 0x40;
    }

    TargetFn lookup_fast_target(Address pc) const {
        return targets.lookup(pc);
    }

    TargetFn override_fast_target(Address pc, TargetFn replacement) {
        return targets.replace(pc, replacement);
    }

    static constexpr unsigned kL1Bits = 14;

    // Fused functions call each other natively. Leave room for services and signal handlers.
    static Address HostStackLimit() {
        const auto self = pthread_self();
        const auto top = reinterpret_cast<Address>(pthread_get_stackaddr_np(self));
        return top - pthread_get_stacksize_np(self) + (160 << 10);
    }

    // Run the target of a fused function's indirect call. Imports, wrapped or missing targets
    // are left for run(): pc still names them when the caller gives up and returns.
    static void Step(ThreadState* state) {
        const Address pc = state->pc;
        auto& slot = static_cast<FastTarget*>(state->host.dispatch_cache)[(pc * 0x9E3779B97F4A7C15ull) >> (64 - kL1Bits)];
        if (slot.pc != pc) [[unlikely]] {
            const TargetFn fn = armgt::aot::ActiveTarget(pc);
            if (!fn) return;
            slot = {pc, fn};
        }
        [[clang::musttail]] return slot.fn(state);
    }

    bool run(AotThread& thread) {
        AotThread* prev_thread = t_current_thread;
        t_current_thread = &thread;
        struct ResetThread {
            AotThread* prev;
            ~ResetThread() { t_current_thread = prev; }
        } reset_thread{prev_thread};
        auto& state = thread.cpu;
        const bool record_cov = (coverage.file != nullptr);
        // Per-thread direct-mapped target cache. A miss falls back to the global table
        // (tens of MB, DRAM-resident), so size it for hot loops spanning many blocks
        // (256 KB per thread) and spread nearby addresses with a multiplicative hash.
        static thread_local std::array<FastTarget, size_t{1} << kL1Bits> l1_cache{};
        state.host.dispatch_cache = l1_cache.data();
        state.host.stack_limit = HostStackLimit();
        // Import call sites (OS services) always missed l1_cache and paid a global table probe
        // plus an unordered_map lookup per call. import_map never changes after construction,
        // and an entry is cached only after the compiled-target table missed for that pc.
        struct ImportSlot {
            Address pc;
            const Import* import;
        };
        constexpr unsigned kImportBits = 10;
        static thread_local std::array<ImportSlot, size_t{1} << kImportBits> import_cache{};
        while (state.pc != returned) {
            const Address pc = state.pc;
            if (record_cov) coverage.record(pc);
            auto& slot = l1_cache[(pc * 0x9E3779B97F4A7C15ull) >> (64 - kL1Bits)];
            if (slot.pc == pc) [[likely]] {
                slot.fn(&state);
                continue;
            }
            auto& import_slot = import_cache[(pc * 0x9E3779B97F4A7C15ull) >> (64 - kImportBits)];
            if (import_slot.pc == pc) {
                if (Call(*import_slot.import, thread)) continue;
                std::fprintf(stderr, "Missing macOS implementation of %s\n", import_slot.import->name);
                return false;
            }
            if (TargetFn fn = lookup_fast_target(pc)) [[likely]] {
                slot = {pc, fn};
                fn(&state);
                continue;
            }
            if (auto imp_it = import_map.find(pc); imp_it != import_map.end()) {
                import_slot = {pc, imp_it->second};
                if (Call(*imp_it->second, thread))
                    continue;
                std::fprintf(stderr, "Missing macOS implementation of %s\n", imp_it->second->name);
                return false;
            }
            if (const auto* late = optional_import(pc)) {
                import_slot = {pc, late};
                if (Call(*late, thread)) continue;
                std::fprintf(stderr, "Missing macOS implementation of %s\n", late->name);
                return false;
            }
            if (jit_target_count.load(std::memory_order_acquire) > 0) {
                TargetFn jit_fn = nullptr;
                {
                    std::lock_guard lock(jit_mutex);
                    if (auto jit_it = jit_targets.find(pc); jit_it != jit_targets.end()) {
                        jit_fn = jit_it->second;
                    }
                }
                if (jit_fn) {
                    slot = {pc, jit_fn};
                    jit_fn(&state);
                    continue;
                }
            }
            for (auto& im : images_span) {
                if (im.base <= pc && pc < im.end) {
                    if (auto compiled = jit_compile_target(im, pc)) {
                        slot = {pc, compiled};
                        compiled(&state);
                        goto next_iter;
                    }
                    std::fprintf(stderr, "Missing compiled code at %s+%#llx\n", im.name,
                                 pc - im.base);
                    return false;
                }
            }
            std::fprintf(stderr, "Unknown native branch target %#llx\n", pc);
            return false;
        next_iter:;
        }
        return true;
    }
};

namespace armgt::aot {
namespace {
Runtime* g_active_runtime = nullptr;
}  // namespace

const PrxModule* active_optional_module() {
    return g_active_runtime ? g_active_runtime->optional_module.load(std::memory_order_acquire) : nullptr;
}

static std::atomic<bool> g_optional_module_running{false};
bool optional_module_loaded() { return g_optional_module_running.load(std::memory_order_relaxed); }

int32_t load_optional_module(const char* guest_path) {
    constexpr std::string_view driver = "/app0/logiWheel.prx";
    if (!g_active_runtime || guest_path != driver) return 0;
    static std::once_flag once;
    static int32_t id = 0;
    std::call_once(once, [] {
        // Prepare the driver when a wheel is there. Once prepared, a wheel can also be connected later.
        const bool connected = wheel::wait_connected(1000);
        const auto library = g_active_runtime->build_optional_module("logiWheel.prx", connected);
        if (!library.empty()) id = g_active_runtime->load_module(library);
        g_optional_module_running = id > 0;
    });
    return id;
}

void (*ActiveTarget(Address pc))(ThreadState*) {
    return g_active_runtime->lookup_fast_target(pc);
}

DirectMemory* active_direct_memory() {
    return g_active_runtime ? &g_active_runtime->memory : nullptr;
}

NativeSync* active_native_sync() {
    return g_active_runtime ? &g_active_runtime->sync : nullptr;
}

std::span<const SegmentBacking> active_segment_backings() {
    return g_segment_backings;
}

uint32_t active_compiled_sdk_version() {
    if (!g_active_runtime || g_active_runtime->images_span.empty() || !g_active_runtime->images_span[0].parameter)
        return 0x09008000u;
    uint32_t ver = 0;
    std::memcpy(&ver, reinterpret_cast<const void*>(g_active_runtime->images_span[0].parameter + 16), 4);
    return ver ? ver : 0x09008000u;
}

uint64_t active_process_time_us() {
    if (!g_active_runtime) return 0;
    return static_cast<uint64_t>(
        static_cast<__uint128_t>(mach_absolute_time() - g_active_runtime->initial_ticks) *
        g_active_runtime->timebase.numer / g_active_runtime->timebase.denom / 1000);
}

uint64_t active_tsc_frequency() {
    if (!g_active_runtime) return 1000000000ull;
    return uint64_t(1000000000) * g_active_runtime->timebase.denom / g_active_runtime->timebase.numer;
}

uint64_t active_read_tsc() {
    return mach_absolute_time();
}

bool run_guest_callback(Address entry, uint64_t arg0) {
    uint64_t ignored;
    return run_guest_callback(entry, arg0, 0, 0, ignored);
}

bool run_guest_callback(Address entry, uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t& result) {
    if (!g_active_runtime || !t_current_thread || !entry) return false;
    AotThread& thread = *t_current_thread;
    const ThreadState saved = thread.cpu;
    const Address cb_sp = ((saved.gpr[SP] - 128) & ~Address(15)) - sizeof(Address);
    *reinterpret_cast<Address*>(cb_sp) = Runtime::returned;
    thread.cpu.pc = entry;
    thread.cpu.gpr[SP] = cb_sp;
    thread.cpu.gpr[DI] = arg0;
    thread.cpu.gpr[SI] = arg1;
    thread.cpu.gpr[DX] = arg2;
    const bool ok = g_active_runtime->run(thread);
    if (ok) result = thread.cpu.gpr[AX];
    thread.cpu = saved;
    return ok;
}

bool taking_garage_photo() { return garage_pictures::takingPhoto(); }

uint64_t current_guest_thread() {
    return t_current_thread ? t_current_thread->handle() : 0;
}

uint64_t current_guest_pc() {
    return t_current_thread ? t_current_thread->cpu.pc : 0;
}

uint64_t current_guest_sp() {
    return t_current_thread ? t_current_thread->cpu.gpr[SP] : 0;
}

void write_guest_state(int fd) {
    if (!t_current_thread) return;
    const auto& cpu = t_current_thread->cpu;
    static constexpr const char* names[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                            "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"};
    char line[160];
    const auto put = [&](int n) { if (n > 0) (void)::write(fd, line, std::min<size_t>(size_t(n), sizeof(line) - 1)); };
    for (int i = 0; i < 16; i += 4) {
        put(std::snprintf(line, sizeof(line), "[armgt-crash] %s=%#llx %s=%#llx %s=%#llx %s=%#llx\n",
                          names[i], (unsigned long long)cpu.gpr[i], names[i + 1], (unsigned long long)cpu.gpr[i + 1],
                          names[i + 2], (unsigned long long)cpu.gpr[i + 2], names[i + 3], (unsigned long long)cpu.gpr[i + 3]));
    }
    // Below RSP are the registers that the last calls saved. They show whether a wrong value was
    // already wrong on the stack. The stack itself may be unreadable, so let the kernel copy it.
    for (int first = -16; first < 24; first += 4) {
        uint64_t words[4]{};
        mach_vm_size_t copied = 0;
        const auto at = cpu.gpr[SP] + int64_t(first) * 8;
        if (mach_vm_read_overwrite(mach_task_self(), at, sizeof(words), reinterpret_cast<mach_vm_address_t>(words), &copied)) continue;
        put(std::snprintf(line, sizeof(line), "[armgt-crash] rsp%+d: %#llx %#llx %#llx %#llx\n", first * 8,
                          (unsigned long long)words[0], (unsigned long long)words[1],
                          (unsigned long long)words[2], (unsigned long long)words[3]));
    }
}

}  // namespace armgt::aot

// Hot guest functions joined back into single native functions (fuse_stage.py). The library's
// table names each guest address where one can be entered. In such a stage the original entries
// only return to the dispatcher, so starting without the library would loop forever.
static bool LoadFusedFunctions(Runtime& runtime) {
    std::error_code ec;
    if (!std::filesystem::exists(runtime.stage_dir / "runtime/fused.txt", ec)) return true;
    struct Row { Address pc; Runtime::TargetFn function; };
    const auto path = runtime.stage_dir / "runtime/libarmgt_fused.dylib";
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    const void* anchor = handle ? ::dlsym(handle, "armgt_fused_anchor") : nullptr;
    auto* step = handle ? static_cast<Runtime::TargetFn*>(::dlsym(handle, "armgt_fused_step")) : nullptr;
    Dl_info info{};
    unsigned long bytes = 0;
    const Row* rows = anchor && ::dladdr(anchor, &info) ? reinterpret_cast<const Row*>(::getsectiondata(
        static_cast<const mach_header_64*>(info.dli_fbase), "__DATA", "__armgt_fused", &bytes)) : nullptr;
    if (!rows || !step) {
        std::fprintf(stderr, "[armgt-fused] Cannot load this stage's joined functions: %s\n"
                             "[armgt-fused] Run cpu-arm64/fuse_stage.py again, or undo it with --undo.\n",
                     handle ? "no function table" : ::dlerror());
        return false;
    }
    *step = &Runtime::Step;
    size_t installed = 0;
    for (size_t i = 0; i < bytes / sizeof(Row); ++i)
        installed += runtime.override_fast_target(rows[i].pc, rows[i].function) != nullptr;
    std::fprintf(stderr, "[armgt-fused] %zu entry points installed\n", installed);
    return true;
}

extern "C" int armgt_aot_main(int argc, char** argv, const AotImageDesc* desc) {
    if (argc != 1 || !desc)
        return 2;
    const auto stage_path = std::filesystem::canonical(argv[0]).parent_path();
#ifdef __APPLE__
    // The game window belongs to armgt-daemon, so macOS leaves this process at the default
    // darwin role, which caps every thread at priority 31 whatever QoS it asks for: GT7's
    // frame-building thread then loses Performance cores to the daemon (46) and to other
    // apps. Declare the process UI-focal so USER_INTERACTIVE/USER_INITIATED threads get
    // 46-47/37 as in a foreground app. ARMGT_GUEST_UI_ROLE=0 keeps the default role.
    if (const char* env = std::getenv("ARMGT_GUEST_UI_ROLE"); !env || std::atoi(env) != 0) {
        constexpr int kPrioDarwinRole = 6, kRoleUiFocal = 1;  // <sys/resource.h> private values
        if (setpriority(kPrioDarwinRole, 0, kRoleUiFocal) != 0)
            std::fprintf(stderr, "[armgt-thread] setpriority(PRIO_DARWIN_ROLE, UI_FOCAL) failed: %s\n",
                         std::strerror(errno));
    }
#endif
    if (!LoadData(*desc, stage_path))
        return 1;
    constexpr Address returned = UINT64_MAX;
    Runtime runtime{*desc};
    runtime.stage_dir = stage_path;
    runtime.preload_jit_cache();
    armgt::aot::g_active_runtime = &runtime;
    armgt::aot::unwind::locate({desc->images, desc->image_count}, {desc->segments, desc->segment_count});
    armgt::aot::register_nid_service("RpQJJVKTiFM", armgt::aot::unwind::moduleInfo);
    // On Apple Silicon macOS, XNU reserves 0x0fc0000000..0x7000000000 as an immutable
    // GPU carveout guard, which blocks PS4's hardcoded 0x1000000000 virtual-arena base
    // and GT7's 0x3000000000 CPU+GPU streamed PRT texture aperture (prot=0x12).
    // Relocate GT7's initial arena bump pointer (eboot+0x58fc088) to 0x8000000000 and
    // its streamed PRT aperture 1 (eboot+0x271c3e7 / eboot+0x271c905) to 0x9000000000
    // (open 40-bit space above xzone_malloc 0x70..0x7f and below GT7's 0xe4..0xf4 arenas).
    {
        constexpr Address kPs4ArenaStart = 0x1000000000ull;
        constexpr Address kMacArenaStart = 0x8000000000ull;
        const Address bump_addr = desc->executable_base + 0x58fc088ull;
        if (armgt::aot::accessible(reinterpret_cast<void*>(bump_addr), 8, VM_PROT_READ | VM_PROT_WRITE)) {
            Address current = 0;
            std::memcpy(&current, reinterpret_cast<const void*>(bump_addr), sizeof(current));
            if (current == kPs4ArenaStart) {
                mach_vm_address_t probe = kPs4ArenaStart;
                if (mach_vm_map(mach_task_self(), &probe, 0x4000, 0, VM_FLAGS_FIXED,
                                MEMORY_OBJECT_NULL, 0, false, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE,
                                VM_INHERIT_NONE) != KERN_SUCCESS) {
                    std::memcpy(reinterpret_cast<void*>(bump_addr), &kMacArenaStart, sizeof(kMacArenaStart));
                    std::fprintf(stderr, "[armgt-native] Relocated PS4 arena base %#llx -> %#llx (avoiding XNU GPU carveout)\n",
                                 static_cast<unsigned long long>(kPs4ArenaStart),
                                 static_cast<unsigned long long>(kMacArenaStart));
                } else {
                    mach_vm_deallocate(mach_task_self(), probe, 0x4000);
                }
            }
        }

        static constexpr Address kPs4PrtAperture1 = 0x3000000000ull;
        static constexpr Address kMacPrtAperture1 = 0x9000000000ull;
        static constexpr unsigned kRegBp = 5;
        static Runtime::TargetFn g_orig_prt_init_3d3 = nullptr;
        static Runtime::TargetFn g_orig_prt_init_3d7 = nullptr;
        static Runtime::TargetFn g_orig_prt_init_3df = nullptr;
        static Runtime::TargetFn g_orig_prt_init_3e7 = nullptr;
        static Runtime::TargetFn g_orig_prt_texture_base = nullptr;
        const Address init_3d3 = desc->executable_base + 0x271c3d3ull;
        const Address init_3d7 = desc->executable_base + 0x271c3d7ull;
        const Address init_3df = desc->executable_base + 0x271c3dfull;
        const Address init_3e7 = desc->executable_base + 0x271c3e7ull;
        const Address base_pc = desc->executable_base + 0x271c905ull;
        if (runtime.lookup_fast_target(init_3e7) && runtime.lookup_fast_target(base_pc)) {
            mach_vm_address_t probe = kPs4PrtAperture1;
            if (mach_vm_map(mach_task_self(), &probe, 0x4000, 0, VM_FLAGS_FIXED,
                            MEMORY_OBJECT_NULL, 0, false, VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE,
                            VM_INHERIT_NONE) != KERN_SUCCESS) {
                // Vector-lowered blocks at 0x271c3d3/3d7/3df tail-chain directly into 0x271c3e7
                // via a direct branch, bypassing the hook at 0x271c3e7. Wrap all four entries.
                if (runtime.lookup_fast_target(init_3d3)) {
                    g_orig_prt_init_3d3 = runtime.override_fast_target(init_3d3, [](ThreadState* s) {
                        g_orig_prt_init_3d3(s);
                        if (s->gpr[SI] == kPs4PrtAperture1) s->gpr[SI] = kMacPrtAperture1;
                    });
                }
                if (runtime.lookup_fast_target(init_3d7)) {
                    g_orig_prt_init_3d7 = runtime.override_fast_target(init_3d7, [](ThreadState* s) {
                        g_orig_prt_init_3d7(s);
                        if (s->gpr[SI] == kPs4PrtAperture1) s->gpr[SI] = kMacPrtAperture1;
                    });
                }
                if (runtime.lookup_fast_target(init_3df)) {
                    g_orig_prt_init_3df = runtime.override_fast_target(init_3df, [](ThreadState* s) {
                        g_orig_prt_init_3df(s);
                        if (s->gpr[SI] == kPs4PrtAperture1) s->gpr[SI] = kMacPrtAperture1;
                    });
                }
                g_orig_prt_init_3e7 = runtime.override_fast_target(init_3e7, [](ThreadState* s) {
                    g_orig_prt_init_3e7(s);
                    if (s->gpr[SI] == kPs4PrtAperture1) s->gpr[SI] = kMacPrtAperture1;
                });
                g_orig_prt_texture_base = runtime.override_fast_target(base_pc, [](ThreadState* s) {
                    g_orig_prt_texture_base(s);
                    auto* slot = reinterpret_cast<Address*>(s->gpr[kRegBp] - 0x60);
                    if (armgt::aot::accessible(slot, sizeof(*slot), VM_PROT_READ | VM_PROT_WRITE) &&
                        *slot == kPs4PrtAperture1) {
                        *slot = kMacPrtAperture1;
                    }
                });
                std::fprintf(stderr, "[armgt-native] Relocated PS4 PRT aperture 1 %#llx -> %#llx (avoiding XNU GPU carveout)\n",
                             static_cast<unsigned long long>(kPs4PrtAperture1),
                             static_cast<unsigned long long>(kMacPrtAperture1));
            } else {
                mach_vm_deallocate(mach_task_self(), probe, 0x4000);
            }
        }
    }
    if (!LoadFusedFunctions(runtime)) return 1;
    if (!std::getenv("ARMGT_DISABLE_LIVERY_SIMD") && !runtime.coverage.file) {
        namespace liv = armgt::aot::livery;
        static Runtime::TargetFn original, finish;
        const auto pc = desc->executable_base + liv::entry;
        finish = runtime.lookup_fast_target(desc->executable_base + liv::last);
        const auto* text = reinterpret_cast<const unsigned char*>(pc);
        constexpr size_t length = liv::end - liv::entry;
        if (finish && runtime.lookup_fast_target(pc) && armgt::aot::accessible(text, length, VM_PROT_READ) &&
            liv::matches({text, length})) {
            original = runtime.override_fast_target(pc, [](ThreadState* s) {
                if (armgt::aot::livery::project(*s)) finish(s);
                else original(s);
            });
            static Runtime::TargetFn fitOriginal, fitFinish;
            static Address guard;
            const auto base = desc->executable_base;
            const auto* fitText = reinterpret_cast<const unsigned char*>(base + liv::fit);
            const auto* slot = reinterpret_cast<const void*>(base + liv::guardSlot);
            constexpr size_t fitLength = liv::entry - liv::fit;
            fitFinish = runtime.lookup_fast_target(base + liv::fitLast);
            if (fitFinish && runtime.lookup_fast_target(base + liv::fit) &&
                armgt::aot::accessible(fitText, fitLength, VM_PROT_READ) &&
                armgt::aot::accessible(slot, sizeof(Address), VM_PROT_READ) &&
                liv::load<Address>(base + liv::guardSlot) == desc->guard_address &&
                armgt::aot::accessible(reinterpret_cast<const void*>(base + liv::scales), 64, VM_PROT_READ) &&
                liv::matchesFit({fitText, fitLength}, base + liv::scales)) {
                guard = desc->guard_address;
                fitOriginal = runtime.override_fast_target(base + liv::fit, [](ThreadState* s) {
                    if (armgt::aot::livery::covariance(*s, guard)) fitFinish(s);
                    else fitOriginal(s);
                });
            }
        }
    }
    if (!std::getenv("ARMGT_DISABLE_BIQUAD_SIMD") && !runtime.coverage.file) {
        namespace bq = armgt::aot::biquad;
        static Runtime::TargetFn original;
        const auto pc = desc->executable_base + bq::entry;
        const auto* text = reinterpret_cast<const unsigned char*>(pc);
        constexpr size_t length = bq::end - bq::entry;
        if (runtime.lookup_fast_target(pc) && armgt::aot::accessible(text, length, VM_PROT_READ) &&
            bq::matches({text, length})) {
            original = runtime.override_fast_target(pc, [](ThreadState* s) {
                if (!armgt::aot::biquad::run(*s)) original(s);
            });
        }
    }
    if (std::getenv("ARMGT_LOCAL_SHOP_FILE")) {
        namespace shop = armgt::aot::local_shop;
        static Runtime::TargetFn original;
        static const Address base = desc->executable_base;
        if (runtime.lookup_fast_target(base + shop::entry) && shop::compatible(base)) {
            original = runtime.override_fast_target(base + shop::entry, [](ThreadState* s) {
                if (armgt::aot::local_shop::supply(*s, base)) {
                    static std::atomic_flag logged;
                    if (!logged.test_and_set()) std::fprintf(stderr, "[armgt-shop] Loading local dealership stock\n");
                }
                original(s);
            });
        }
    }
    {
        namespace style = armgt::aot::local_style;
        static Runtime::TargetFn finished, inspected;
        static const Address base = desc->executable_base;
        const char* data = std::getenv("ARMGT_GUEST_DATA");
        if (data && *data && runtime.lookup_fast_target(base + style::finished) &&
            style::compatible(base)) {
            static style::Store store{data};
            static const auto call = [](Address function, uint64_t a, uint64_t b, uint64_t c) {
                uint64_t ignored;
                return armgt::aot::run_guest_callback(function, a, b, c, ignored);
            };
            inspected = runtime.override_fast_target(base + style::inspected, [](ThreadState* s) {
                if (!style::approve(*s, base, store, call)) inspected(s);
            });
            namespace pictures = armgt::aot::garage_pictures;
            static pictures::Album album{data};
            static Runtime::TargetFn picture, changed, photograph;
            if (runtime.lookup_fast_target(base + pictures::picture) && pictures::compatible(base)) {
                picture = runtime.override_fast_target(base + pictures::picture, [](ThreadState* s) {
                    if (!pictures::answer(*s, base, album, [](Address function, uint64_t a, uint64_t b) {
                            return call(function, a, b, 0); })) picture(s);
                });
                changed = runtime.override_fast_target(base + pictures::changed, [](ThreadState* s) {
                    const auto* arguments = reinterpret_cast<const Address*>(s->gpr[SI]);
                    if (armgt::aot::accessible(arguments, 16, VM_PROT_READ) &&
                        armgt::aot::accessible(reinterpret_cast<const void*>(arguments[1]), 2, VM_PROT_READ))
                        pictures::changedCar = *reinterpret_cast<const uint16_t*>(arguments[1]);
                    changed(s);
                });
                photograph = runtime.override_fast_target(base + pictures::photograph, [](ThreadState* s) {
                    pictures::startPhoto();
                    photograph(s);
                });
            }
            finished = runtime.override_fast_target(base + style::finished, [](ThreadState* s) {
                // The style of a car that leaves GT Auto comes with a photo of it.
                if (changed) for (const auto& file : style::uploads(s->gpr[DI])) {
                    if (!file.path.ends_with("/thumbnail.png")) continue;
                    if (album.keep(pictures::changedCar.exchange(pictures::noCar), store.host(file.path)))
                        std::fprintf(stderr, "[armgt-garage] Updated a car's picture.\n");
                }
                if (style::succeed(*s, base, store, call))
                    std::fprintf(stderr, "[armgt-style] Kept a new look on this Mac.\n");
                else finished(s);
            });
        }
    }
    {
        namespace display = armgt::aot::race_display;
        static const Address base = desc->executable_base;
        static Runtime::TargetFn read, set, script, unit, zoom;
        static const int chosen = display::unit(std::getenv("ARMGT_SPEED_UNIT"));
        if (chosen >= 0 && display::unitCompatible(base) &&
            std::ranges::all_of(std::array{display::languageRead, display::languageSet, display::scriptLanguage, display::scriptUnit},
                                [&](Address at) { return runtime.lookup_fast_target(base + at) != nullptr; })) {
            read = runtime.override_fast_target(base + display::languageRead, [](ThreadState* s) {
                display::setUnit(base, chosen);
                read(s);
            });
            set = runtime.override_fast_target(base + display::languageSet, [](ThreadState* s) {
                display::setUnit(base, chosen);
                set(s);
            });
            script = runtime.override_fast_target(base + display::scriptLanguage, [](ThreadState* s) {
                const auto* name = reinterpret_cast<const Address*>(s->gpr[SI]);
                uint64_t ignored;
                if (!armgt::aot::accessible(name, sizeof(*name), VM_PROT_READ) ||
                    !armgt::aot::run_guest_callback(base + display::setLanguage, *name, 0, 0, ignored) || !display::leave(*s))
                    script(s);
                display::setUnit(base, chosen);
            });
            unit = runtime.override_fast_target(base + display::scriptUnit, [](ThreadState* s) {
                if (!display::leave(*s)) unit(s);
                display::setUnit(base, chosen);
            });
            std::fprintf(stderr, "[armgt] Speed and distance in %s.\n", chosen ? "miles" : "kilometers");
        }
        if (runtime.lookup_fast_target(base + display::zoom) &&
            runtime.lookup_fast_target(base + display::zoomStored) && display::radarCompatible(base)) {
            zoom = runtime.override_fast_target(base + display::zoom, [](ThreadState* s) {
                if (!display::zoomRadar(*s, base)) zoom(s);
            });
        }
    }
    {
        namespace race = armgt::aot::race_options;
        static const Address base = desc->executable_base;
        static Runtime::TargetFn regions, option;
        const auto* debug = std::getenv("ARMGT_DEBUG_SETTINGS");
        if (debug && !std::strcmp(debug, "0") && race::forcedDebugSettings(base)) {
            if (!runtime.lookup_fast_target(base + race::debugEnabled) ||
                !runtime.lookup_fast_target(base + race::debugAvailable)) {
                std::fprintf(stderr, "[armgt] Cannot disable Debug Settings on this stage.\n");
                return 2;
            }
            static Runtime::TargetFn enabled, available;
            enabled = runtime.override_fast_target(base + race::debugEnabled, [](ThreadState* s) {
                if (!race::returnDebugOff(*s)) enabled(s);
            });
            available = runtime.override_fast_target(base + race::debugAvailable, [](ThreadState* s) {
                if (!race::returnDebugOff(*s)) available(s);
            });
            if (race::forcedStarterFleet(base)) {
                if (!runtime.lookup_fast_target(base + race::starterFleet) ||
                    !runtime.lookup_fast_target(base + race::afterFleet)) {
                    std::fprintf(stderr, "[armgt] Cannot disable the starter fleet on this stage.\n");
                    return 2;
                }
                static Runtime::TargetFn fleet;
                fleet = runtime.override_fast_target(base + race::starterFleet, [](ThreadState* s) {
                    if (!race::skipStarterFleet(*s, base)) fleet(s);
                    else std::fprintf(stderr, "[armgt-starter-fleet] Automatic car grant disabled.\n");
                });
            }
            std::fprintf(stderr, "[armgt] Debug Settings disabled for this session.\n");
        }
        if ((race::country(false) || race::country(true)) && race::regionsCompatible(base) &&
            runtime.lookup_fast_target(base + race::localRegions)) {
            regions = runtime.override_fast_target(base + race::localRegions, [](ThreadState* s) {
                race::setLocalRegions(*s);
                regions(s);
            });
        }
        if (armgt::aot::lan::network().enabled && race::lanCompatible(base) &&
            runtime.lookup_fast_target(base + race::lanOption)) {
            namespace names = armgt::aot::room_name;
            static Runtime::TargetFn filter;
            // Only the designated host needs the offline room-name dictionary.
            const auto* experimentalHost = std::getenv("ARMGT_LAN_HOST");
            if (experimentalHost && !std::strcmp(experimentalHost,"1") &&
                runtime.lookup_fast_target(base + names::complete) && names::compatible(base) &&
                runtime.lookup_fast_target(base + names::filter)) {
                filter = runtime.override_fast_target(base + names::filter, [](ThreadState* s) {
                    // The generated completion block uses its PC for relative loads.
                    if (names::local(*s)) s->pc = base + names::complete;
                    else filter(s);
                });
            }
            // Nobody watches a server. Its launcher controls the room instead.
            namespace server = armgt::aot::server;
            if (const char* folder = std::getenv("ARMGT_SERVER_DIR"); folder && *folder && server::compatible(base)) {
                static server::Control control{folder, base};
                static Runtime::TargetFn role, permit;
                static std::unordered_map<Address, Runtime::TargetFn> parts;
                role = runtime.override_fast_target(base + server::roleWrapper, [](ThreadState* s) {
                    control.seen("open");
                    role(s);
                });
                permit = runtime.override_fast_target(base + server::permitWrapper, [](ThreadState* s) {
                    control.seen("practice");
                    permit(s);
                });
                for (Address part = server::firstPart; part <= server::lastPart; part += 0x10) {
                    if (const auto original = runtime.lookup_fast_target(base + part)) parts.emplace(base + part, original);
                }
                for (const auto& [part, original] : parts) {
                    runtime.override_fast_target(part, [](ThreadState* s) {
                        const auto original = parts.find(s->pc)->second;
                        const auto* arguments = reinterpret_cast<const Address*>(s->gpr[SI]);
                        if (armgt::aot::accessible(arguments, sizeof(Address), VM_PROT_READ)) {
                            const ThreadState saved = *s;
                            control.part(*arguments);
                            *s = saved;
                        }
                        original(s);
                    });
                }
                // The USB steering wheel thread is idle on a server. Its own stack may be small.
                static const Address stack = [] {
                    constexpr size_t size = 4 << 20;
                    void* memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                    return memory == MAP_FAILED ? Address{0} : reinterpret_cast<Address>(memory) + size;
                }();
                if (stack) server::poll = [] {
                    if (!control.opened() || !t_current_thread) return;
                    auto& state = t_current_thread->cpu;
                    const ThreadState saved = state;
                    state.gpr[SP] = stack;
                    control.run();
                    state = saved;
                };
                control.watch();
            }
            option = runtime.override_fast_target(base + race::lanOption, [](ThreadState* s) {
                if (!race::readLan(*s, base)) option(s);
            });
        }
    }
    // GT7 1.71 asks about 90 times whether this is a PS4 Pro. One answer selects its Pro graphics profile and
    // resolution. The others select the Pro's 16-pipe memory layouts and commands, which the renderer
    // doesn't have and which a Pro doesn't require. The answer to the first arrives here.
    if (armgt::aot::ps4_pro()) {
        // Each hook sits after a call. Match that call and the code after it, so another game version stays unchanged.
        const auto hookable = [&](Address offset, const std::array<unsigned char, 12>& code) {
            const auto pc = desc->executable_base + offset;
            const auto* text = reinterpret_cast<const unsigned char*>(pc - 5);
            return runtime.lookup_fast_target(pc) && armgt::aot::accessible(text, code.size(), VM_PROT_READ) &&
                   std::equal(code.begin(), code.end(), text);
        };
        const bool available = hookable(0x1797413, {0xe8, 0x6d, 0xfb, 0x2f, 0xff, 0x83, 0xf8, 0x01, 0xbb, 0x80, 0x07, 0x00});
        if (available) {
            static Runtime::TargetFn chosen = nullptr;
            chosen = runtime.override_fast_target(desc->executable_base + 0x1797413, [](ThreadState* s) {
                s->gpr[AX] = 1;
                chosen(s);
            });
        }
        // On a 4K TV the Pro renders half the pixels and rebuilds the rest (checkerboard). The 1080p TV profile
        // renders every pixel, at the size stored here, into the same 3840x2160 images.
        static const uint32_t lines = [] { const char* v = std::getenv("ARMGT_PS4_PRO_LINES"); return v ? uint32_t(std::atoi(v)) : 0u; }();
        const bool larger = available && armgt::aot::ps4_pro() == 2 && lines > 1080 && lines <= 2160;
        const bool resizable = larger &&
            hookable(0x179748f, {0xe8, 0xf1, 0xfa, 0x2f, 0xff, 0x4c, 0x8d, 0xb5, 0x6c, 0xff, 0xff, 0xff}) &&
            hookable(0x27baa2b, {0xe8, 0x85, 0x01, 0x00, 0x00, 0x48, 0x8b, 0x05, 0xe6, 0x18, 0xc5, 0x03}) &&
            hookable(0x27bad86, {0xe8, 0x5a, 0x25, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x17, 0x8b, 0x45, 0xd4});
        if (resizable) {
            static Runtime::TargetFn sized = nullptr, laid_out = nullptr;
            static const Address size = desc->executable_base + 0x594f610;
            sized = runtime.override_fast_target(desc->executable_base + 0x179748f, [](ThreadState* s) {
                const uint32_t value[] = {(lines * 16 / 9 + 7) & ~7u, lines};
                std::memcpy(reinterpret_cast<void*>(size), value, sizeof(value));
                sized(s);
            });
            // The 443 MiB for these images hold the 4K profile's half-width ones. The full ones need 48 MiB more.
            static Runtime::TargetFn pooled = nullptr;
            static const Address pool = desc->executable_base + 0x640c318;
            pooled = runtime.override_fast_target(desc->executable_base + 0x27baa2b, [](ThreadState* s) {
                *reinterpret_cast<uint64_t*>(*reinterpret_cast<const Address*>(pool) + 0x210) += uint64_t(96) << 20;
                pooled(s);
            });
            // The scene's images are 1920x1080 in this profile. Give them the size that is drawn. GT7 has just
            // compared the new layout (on its stack) with the current one (R14); AL says whether they match.
            laid_out = runtime.override_fast_target(desc->executable_base + 0x27bad86, [](ThreadState* s) {
                auto* layout = reinterpret_cast<uint32_t*>(s->gpr[5] - 0x4c);
                if (layout[0] == 1920 && layout[1] == 1080 && layout[7] > 1920) {
                    layout[0] = layout[7];
                    layout[1] = layout[8];
                    s->gpr[AX] = std::memcmp(layout, reinterpret_cast<const void*>(s->gpr[14]), 36) == 0;
                }
                laid_out(s);
            });
        }
        if (available) {
            // GT7 doesn't check whether a scene image got its memory, and then draws over other data. Report it.
            static constexpr Address created[] = {
                0x27bb3c0, 0x27bb4ec, 0x27bb617, 0x27bb750, 0x27bb9c2, 0x27bbb87, 0x27bbd33, 0x27bbddb,
                0x27bbfcc, 0x27bc08b, 0x27bc4b9, 0x27bc693, 0x27bc84c, 0x27bc9f0, 0x27bcb22};
            static Runtime::TargetFn after[std::size(created)];
            [&]<size_t... I>(std::index_sequence<I...>) {
                ((after[I] = runtime.override_fast_target(desc->executable_base + created[I], [](ThreadState* s) {
                    if (!(s->gpr[AX] & 255))
                        std::fprintf(stderr, "[armgt-native] PS4 Pro graphics: no memory for scene image %zu\n", I);
                    after[I](s);
                })), ...);
            }(std::make_index_sequence<std::size(created)>());
        }
        std::fprintf(stderr, "[armgt-native] PS4 Pro graphics %s%s\n", available ? "requested" : "unavailable in this stage",
                     larger && !resizable ? " at 1080p only" : "");
    }
    armgt::aot::notify_runtime_ready();
    auto& thread = *runtime.threads.entry;
    auto& state = thread.cpu;
    for (auto& module : runtime.startup_span) {
        std::printf("Entering ahead-of-time compiled %s at %#llx\n", module.name,
                    module.start - module.base);
        std::fflush(stdout);
        state.pc = module.start;
        state.gpr[SP] = thread.stack_top() - 8;
        *reinterpret_cast<Address*>(state.gpr[SP]) = returned;
        state.gpr[DI] = state.gpr[SI] = 0;
        state.gpr[DX] = module.parameter;
        if (module.base == desc->executable_base) {
            // The PS4 entry ABI also supplies argc/argv on the stack.
            static const char path[] = "/app0/eboot.bin";
            static std::array<Address, 35> args{1, reinterpret_cast<Address>(path)};
            args.back() = module.start;
            state.gpr[SP] -= 16;
            std::memcpy(reinterpret_cast<void*>(state.gpr[SP]), args.data(), 2 * sizeof(Address));
            state.gpr[DI] = reinterpret_cast<Address>(args.data());
            state.gpr[SI] = returned;
        }
        if (!runtime.run(thread)) std::exit(1);
        if (thread.exiting) {
            auto exit_status = thread.result;
            if (!runtime.threads.finish(thread, runtime.threads.thread_destructor.load())) std::exit(1);
            runtime.threads.await_workers();
            std::fprintf(stderr, "Entry thread exited with %#llx\n", exit_status);
            return 1;
        }
        if (module.base == desc->executable_base || uint32_t(state.gpr[AX]) != 0) {
            std::fprintf(stderr, "%s returned %#x\n", module.name, uint32_t(state.gpr[AX]));
            return module.base == desc->executable_base ? 1 : 2;
        }
        std::printf("Initialized %s\n", module.name);
    }
    return 1;
}
