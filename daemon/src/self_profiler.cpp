#include "self_profiler.hpp"

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace armgt {
namespace {

constexpr int kMaxDepth = 32;
constexpr int kMaxThreads = 256;
constexpr std::uint64_t kAddrMask = 0x0000FFFFFFFFFFFFull;  // strip PAC/tag bits

struct Sample {
    thread_t thread = 0;
    int depth = 0;
    std::array<std::uint64_t, kMaxDepth> frames{};
};

// Copies one suspended thread's pc + frame-pointer chain. No allocation, no locks.
int CaptureStack(thread_t thread, std::uint64_t stack_lo, std::uint64_t stack_hi,
                 std::array<std::uint64_t, kMaxDepth>& out) {
    arm_thread_state64_t state{};
    mach_msg_type_number_t count = ARM_THREAD_STATE64_COUNT;
    if (thread_get_state(thread, ARM_THREAD_STATE64, reinterpret_cast<thread_state_t>(&state), &count) !=
        KERN_SUCCESS) {
        return 0;
    }
    int depth = 0;
    out[depth++] = static_cast<std::uint64_t>(arm_thread_state64_get_pc(state)) & kAddrMask;
    out[depth++] = static_cast<std::uint64_t>(arm_thread_state64_get_lr(state)) & kAddrMask;
    std::uint64_t fp = static_cast<std::uint64_t>(arm_thread_state64_get_fp(state)) & kAddrMask;
    while (depth < kMaxDepth && fp >= stack_lo && fp + 16 <= stack_hi && (fp & 7) == 0) {
        const auto* frame = reinterpret_cast<const std::uint64_t*>(fp);
        const std::uint64_t next = frame[0] & kAddrMask;
        const std::uint64_t ret = frame[1] & kAddrMask;
        if (!ret) break;
        // The first frame record usually repeats lr; keep the chain monotonic either way.
        if (depth == 2 && ret == out[1]) {
            if (next <= fp) break;
            fp = next;
            continue;
        }
        out[depth++] = ret;
        if (next <= fp) break;
        fp = next;
    }
    return depth;
}

void RunProfile(const std::string& out_path, double seconds) {
    const thread_t self = mach_thread_self();
    std::vector<Sample> samples;
    samples.reserve(static_cast<std::size_t>(seconds * 1000.0 * 64.0));
    std::array<thread_t, kMaxThreads> ids{};
    std::array<std::uint64_t, kMaxThreads> lo{}, hi{};
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < end) {
        thread_act_array_t list = nullptr;
        mach_msg_type_number_t n = 0;
        if (task_threads(mach_task_self(), &list, &n) != KERN_SUCCESS) break;
        const auto count = std::min<mach_msg_type_number_t>(n, kMaxThreads);
        for (mach_msg_type_number_t i = 0; i < count; ++i) {
            ids[i] = list[i];
            lo[i] = hi[i] = 0;
            if (pthread_t pt = pthread_from_mach_thread_np(list[i])) {
                hi[i] = reinterpret_cast<std::uint64_t>(pthread_get_stackaddr_np(pt));
                lo[i] = hi[i] - pthread_get_stacksize_np(pt);
            }
        }
        for (mach_msg_type_number_t i = 0; i < count; ++i) {
            if (ids[i] == self || !hi[i]) continue;
            if (samples.size() == samples.capacity()) break;  // never reallocate while sampling
            // Only threads on a CPU right now; the state must be read before suspending.
            thread_basic_info_data_t info{};
            mach_msg_type_number_t info_count = THREAD_BASIC_INFO_COUNT;
            if (thread_info(ids[i], THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&info), &info_count) !=
                    KERN_SUCCESS || info.run_state != TH_STATE_RUNNING) {
                continue;
            }
            Sample& s = samples.emplace_back();
            s.thread = ids[i];
            if (thread_suspend(ids[i]) != KERN_SUCCESS) {
                samples.pop_back();
                continue;
            }
            s.depth = CaptureStack(ids[i], lo[i], hi[i], s.frames);
            thread_resume(ids[i]);
            if (!s.depth) samples.pop_back();
        }
        for (mach_msg_type_number_t i = 0; i < n; ++i) mach_port_deallocate(mach_task_self(), list[i]);
        vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(list), n * sizeof(thread_t));
        std::this_thread::sleep_for(std::chrono::microseconds(1000));
    }
    mach_port_deallocate(mach_task_self(), self);

    // Aggregate per thread name, then per stack.
    std::map<std::string, std::map<std::vector<std::uint64_t>, std::uint32_t>> by_thread;
    std::map<std::string, std::uint32_t> totals;
    for (const auto& s : samples) {
        char name[64] = "?";
        if (pthread_t pt = pthread_from_mach_thread_np(s.thread)) pthread_getname_np(pt, name, sizeof(name));
        if (!name[0]) std::snprintf(name, sizeof(name), "tid-%u", s.thread);
        std::vector<std::uint64_t> key(s.frames.begin(), s.frames.begin() + s.depth);
        ++by_thread[name][key];
        ++totals[name];
    }
    FILE* f = std::fopen(out_path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "slide %#lx\n", static_cast<unsigned long>(_dyld_get_image_vmaddr_slide(0)));
    // Name frames outside the main image here (atos only gets the daemon binary offline).
    const auto* main_header = _dyld_get_image_header(0);
    std::map<std::uint64_t, bool> named;
    for (const auto& [name, stacks] : by_thread) {
        for (const auto& [stack, c] : stacks) {
            for (auto a : stack) {
                if (named.count(a)) continue;
                named[a] = true;
                Dl_info dl{};
                if (dladdr(reinterpret_cast<void*>(a - 1), &dl) && dl.dli_fbase != main_header && dl.dli_sname) {
                    const char* lib = dl.dli_fname ? std::strrchr(dl.dli_fname, '/') : nullptr;
                    std::fprintf(f, "A %#llx %s`%s\n", static_cast<unsigned long long>(a),
                                 lib ? lib + 1 : "?", dl.dli_sname);
                }
            }
        }
    }
    for (const auto& [name, stacks] : by_thread) {
        std::fprintf(f, "T %s %u\n", name.c_str(), totals[name]);
        for (const auto& [stack, c] : stacks) {
            std::fprintf(f, "S %u", c);
            for (auto a : stack) std::fprintf(f, " %#llx", static_cast<unsigned long long>(a));
            std::fprintf(f, "\n");
        }
    }
    std::fclose(f);
    std::fprintf(stderr, "[armgt-self-profile] wrote %zu samples to %s\n", samples.size(), out_path.c_str());
}

}  // namespace

void StartSelfProfilerFromEnv() {
    const char* env = std::getenv("ARMGT_SELF_PROFILE");
    if (!env || !*env) return;
    std::string trigger = env;
    std::thread([trigger] {
        pthread_setname_np("armgt-self-profiler");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            FILE* f = std::fopen(trigger.c_str(), "r");
            if (!f) continue;
            double seconds = 5.0;
            if (std::fscanf(f, "%lf", &seconds) != 1 || seconds <= 0.0 || seconds > 120.0) seconds = 5.0;
            std::fclose(f);
            ::unlink(trigger.c_str());
            std::fprintf(stderr, "[armgt-self-profile] sampling %.1f s\n", seconds);
            RunProfile(trigger + ".out", seconds);
        }
    }).detach();
}

}  // namespace armgt
