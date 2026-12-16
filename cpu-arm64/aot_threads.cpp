#include "aot_threads.hpp"
#include <sys/mman.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#include <pthread.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <array>
#include <cerrno>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>

namespace {
constexpr Address page = 0x4000;
Address align(Address value, Address n) { return (value + n-1) & ~(n-1); }

#ifdef __APPLE__
// PS4 priorities run from 256 (highest) to 767 (lowest, default 700). Guest threads used to
// all share USER_INITIATED, so macOS could not tell GT7's render/submit/sim threads from its
// dozens of job workers. Threads GT7 asks to run above this cutoff get USER_INTERACTIVE;
// nothing is demoted. ARMGT_GUEST_QOS_CUTOFF=0 disables the mapping.
qos_class_t GuestQos(int priority) {
    static const int cutoff = [] {
        const char* env = std::getenv("ARMGT_GUEST_QOS_CUTOFF");
        return env ? std::atoi(env) : 480;
    }();
    return priority > 0 && priority <= cutoff ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED;
}
#endif
}

AotThread::AotThread(ThreadAttrs attributes, std::span<const TlsTemplate> images) : attr(attributes) {
    // ELF variant II puts the executable template immediately below FS.base.
    auto main = images[0];
    Address tcb_offset = align(main.size,std::max<Address>(main.alignment,16));
    Address cursor = tcb_offset + 64, alignment = std::max<Address>(16,main.alignment);
    dtv.resize(images.size()+2);
    dtv[0] = 1;
    dtv[1] = images.size();
    for (size_t i=1; i<images.size(); ++i) {
        auto t = images[i];
        if (!t.size) continue;
        alignment = std::max(alignment,t.alignment);
        cursor = align(cursor,t.alignment);
        dtv[i+2] = cursor;
        cursor += t.size;
    }
    if (posix_memalign(&tls,alignment,cursor)) throw std::bad_alloc();
    std::memset(tls,0,cursor);
    auto base = reinterpret_cast<Address>(tls);
    for (size_t i=0; i<images.size(); ++i) {
        if (!images[i].size) continue;
        dtv[i+2] += base;
        std::memcpy(reinterpret_cast<void*>(dtv[i+2]),reinterpret_cast<void*>(images[i].address), images[i].initialized);
    }
    cpu.fsbase = base + tcb_offset;
    auto tcb = reinterpret_cast<Address*>(cpu.fsbase);
    tcb[0] = cpu.fsbase;
    tcb[1] = reinterpret_cast<Address>(dtv.data());
    tcb[2] = handle();
    arc4random_buf(tcb+5,8);
    if (!attr.stack) {
        const Address effective_size = std::max<Address>(align(attr.size, page), 2ull << 20);
        attr.size = effective_size;
        mapped_size = effective_size + page;
        owned_stack = mmap(nullptr,mapped_size,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
        if (owned_stack == MAP_FAILED || mprotect(owned_stack,page,PROT_NONE)) {
            if (owned_stack != MAP_FAILED) munmap(owned_stack,mapped_size);
            free(tls);
            throw std::bad_alloc();
        }
        attr.stack = reinterpret_cast<Address>(owned_stack)+page;
    }
}
AotThread::~AotThread() {
    if (owned_stack) munmap(owned_stack,mapped_size);
    free(tls);
}

AotThreads::AotThreads(std::span<const TlsTemplate> templates, Invoke invoke) :
    images_(templates), invoke_(std::move(invoke)) {
    entry = std::make_shared<AotThread>(ThreadAttrs{.size=2<<20},images_);
    threads_.emplace(entry->handle(),entry);
    start_spin_probe();
}

// Diagnostics: ARMGT_SPIN_PROBE=<lo>:<hi> (guest pcs, hex) logs, twice a second, the registers of
// every guest thread whose pc is in [lo,hi) plus the words its GT7 job-wait loop at 0x333cfe0
// compares ([rbx+0x40..0x98] and the per-context pairs), read with mach_vm_read_overwrite so a
// bad pointer cannot fault.
void AotThreads::start_spin_probe() {
#ifdef __APPLE__
    const char* env = std::getenv("ARMGT_SPIN_PROBE");
    if (!env || !*env) return;
    char* end = nullptr;
    const Address lo = std::strtoull(env, &end, 16);
    const Address hi = (end && *end == ':') ? std::strtoull(end + 1, nullptr, 16) : lo + 0x100;
    std::thread([this, lo, hi] {
        const auto read64 = [](Address addr, uint64_t& out) {
            mach_vm_size_t got = 0;
            return mach_vm_read_overwrite(mach_task_self(), addr, sizeof(out),
                                          reinterpret_cast<mach_vm_address_t>(&out), &got) == KERN_SUCCESS &&
                   got == sizeof(out);
        };
        const auto read8 = [](Address addr, int8_t& out) {
            mach_vm_size_t got = 0;
            return mach_vm_read_overwrite(mach_task_self(), addr, 1,
                                          reinterpret_cast<mach_vm_address_t>(&out), &got) == KERN_SUCCESS && got == 1;
        };
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            std::vector<std::pair<Address, std::array<Address,16>>> hits;
            {
                std::lock_guard guard(lock_);
                for (const auto& [id, t] : threads_) {
                    const Address pc = t->cpu.pc;
                    if (pc >= lo && pc < hi) hits.push_back({pc, t->cpu.gpr});
                }
            }
            for (const auto& [pc, g] : hits) {
                const Address rbx = g[3], r14 = g[14];
                char line[1024];
                int n = std::snprintf(line, sizeof(line), "[armgt-spin-probe] pc=%#llx rbx=%#llx r14=%#llx",
                                      (unsigned long long)pc, (unsigned long long)rbx, (unsigned long long)r14);
                uint64_t v = 0;
                for (Address off = 0x40; off < 0x98; off += 8) {
                    if (!read64(rbx + off, v)) v = 0xdeadbeef;
                    n += std::snprintf(line + n, sizeof(line) - n, " g%llx=%#llx", (unsigned long long)off, (unsigned long long)v);
                }
                uint64_t base = 0;
                int8_t idx = 0;
                if (read64(rbx + 0x138c0, base) && read8(r14 + 0x1a, idx)) {
                    const Address ctx = base + Address(int64_t(idx) * 0xcc0);
                    n += std::snprintf(line + n, sizeof(line) - n, " ctx=%#llx idx=%d", (unsigned long long)ctx, idx);
                    for (Address off : {0x40, 0x48, 0x50, 0x80, 0x88, 0x90}) {
                        if (!read64(ctx + off, v)) v = 0xdeadbeef;
                        n += std::snprintf(line + n, sizeof(line) - n, " c%llx=%#llx", (unsigned long long)off, (unsigned long long)v);
                    }
                }
                std::fprintf(stderr, "%s\n", line);
            }
        }
    }).detach();
#endif
}

Address AotThreads::call(AotThread& t, ThreadOp op, bool& error) {
    const auto& r = t.cpu.gpr;
    Address arg = r[DI], second = r[SI];
    error = true;
    std::unique_lock lock(lock_);
    switch (op) {
    case ThreadOp::Self:
        error = false;
        return t.handle();
    case ThreadOp::KeyCreate:
        if (!arg) return EFAULT;
        for (uint32_t i=0; i<keys_.size(); ++i) {
            if (keys_[i].active) continue;
            keys_[i] = {true, second, keys_[i].sequence+1};
            *reinterpret_cast<uint32_t*>(arg) = i;
            return 0;
        }
        return EAGAIN;
    case ThreadOp::KeyDelete:
    case ThreadOp::GetSpecific:
    case ThreadOp::SetSpecific: {
        auto key = static_cast<uint32_t>(arg);
        if (op == ThreadOp::GetSpecific) {
            error = false;
            return key < keys_.size() && keys_[key].active && keys_[key].sequence == t.specific[key].sequence
                ? t.specific[key].value : 0;
        }
        if (key >= keys_.size() || !keys_[key].active) return EINVAL;
        if (op == ThreadOp::KeyDelete) keys_[key].active = false;
        else t.specific[key] = {keys_[key].sequence, second};
        return 0;
    }
    case ThreadOp::Exit:
        t.exiting = true;
        t.result = arg;
        return 0;
    case ThreadOp::AttrInit:
        if (!arg) return EINVAL;
        attributes_.emplace(next_attr_,ThreadAttrs{});
        *reinterpret_cast<Address*>(arg) = next_attr_++;
        return 0;
    case ThreadOp::AttrCurrent: {
        auto thread = threads_.find(arg);
        if (thread == threads_.end()) return ESRCH;
        if (!second) return EINVAL;
        auto attr = attributes_.find(*reinterpret_cast<Address*>(second));
        if (attr == attributes_.end()) return EINVAL;
        attr->second = thread->second->attr;
        return 0;
    }
    case ThreadOp::AttrSetDetach:
    case ThreadOp::AttrGetDetach:
    case ThreadOp::AttrSetInherit:
    case ThreadOp::AttrGetInherit:
    case ThreadOp::AttrSetPolicy:
    case ThreadOp::AttrGetPolicy:
    case ThreadOp::AttrSetParam:
    case ThreadOp::AttrGetParam:
    case ThreadOp::AttrGetSize: {
        if (!arg) return EINVAL;
        auto it = attributes_.find(*reinterpret_cast<Address*>(arg));
        if (it == attributes_.end()) return EINVAL;
        auto& a = it->second;
        int value = int(second);
        auto store = [&](auto field) {
            if (!second) return EINVAL;
            std::memcpy(reinterpret_cast<void*>(second), &field, sizeof(field));
            return 0;
        };
        switch (op) {
        case ThreadOp::AttrSetDetach:
            if (value != 0 && value != 1) return EINVAL;  // JOINABLE, DETACHED
            a.detach = value;
            return 0;
        case ThreadOp::AttrSetInherit:
            if (value != 0 && value != 4) return EINVAL;  // EXPLICIT_SCHED, INHERIT_SCHED
            a.inherit = value;
            return 0;
        case ThreadOp::AttrSetPolicy:
            if (value < 1 || value > 3) return EINVAL;  // SCHED_FIFO, SCHED_OTHER, SCHED_RR
            a.policy = value;
            return 0;
        case ThreadOp::AttrSetParam:  // struct sched_param { int sched_priority; }
            if (!second) return EINVAL;
            std::memcpy(&a.priority, reinterpret_cast<const void*>(second), sizeof(int));
            return 0;
        case ThreadOp::AttrGetDetach: return store(a.detach);
        case ThreadOp::AttrGetInherit: return store(a.inherit);
        case ThreadOp::AttrGetPolicy: return store(a.policy);
        case ThreadOp::AttrGetParam: return store(a.priority);
        default: return store(uint64_t(a.size));
        }
    }
    case ThreadOp::AttrGetStack:
    case ThreadOp::AttrGetMask:
    case ThreadOp::AttrSetMask:
    case ThreadOp::AttrSetSize:
    case ThreadOp::AttrDestroy: {
        if (!arg) return EINVAL;
        auto slot = reinterpret_cast<Address*>(arg);
        auto it = attributes_.find(*slot);
        if (it == attributes_.end()) return EINVAL;
        if (op == ThreadOp::AttrDestroy) { attributes_.erase(it); *slot = 0; }
        else if (op == ThreadOp::AttrSetMask) it->second.affinity = second;
        else if (op == ThreadOp::AttrSetSize) {
            if (second < page || second > SIZE_MAX - 2*page) return EINVAL;
            it->second.size = second;
        } else if (op == ThreadOp::AttrGetMask) {
            if (!second) return EINVAL;
            *reinterpret_cast<Address*>(second) = it->second.affinity;
        } else {
            if (!second || !r[DX]) return EINVAL;
            *reinterpret_cast<Address*>(second) = it->second.stack;
            *reinterpret_cast<Address*>(r[DX]) = it->second.size;
        }
        return 0;
    }
    case ThreadOp::Create: {
        if (!arg || !r[DX]) return EINVAL;
        ThreadAttrs attr;
        if (second) {
            auto it = attributes_.find(*reinterpret_cast<Address*>(second));
            if (it == attributes_.end()) return EINVAL;
            attr = it->second;
        }
        std::array<char, 32> name{};
        if (const auto* guest_name = reinterpret_cast<const char*>(r[R8])) {
            std::strncpy(name.data(), guest_name, name.size() - 1);
        }
        std::fprintf(stderr, "[armgt-thread] create #%zu name=\"%s\" prio=%d policy=%d inherit=%d affinity=%#llx entry=%#llx\n",
                     threads_.size(), name.data(), attr.priority, attr.policy, attr.inherit,
                     static_cast<unsigned long long>(attr.affinity), static_cast<unsigned long long>(r[DX]));
        try {
            auto peer = std::make_shared<AotThread>(attr,images_);
            auto id = peer->handle();
            threads_.emplace(id,peer);
            try {
                std::thread([this,peer, start=r[DX], argument=r[CX], name] {
#ifdef __APPLE__
                    // Keep guest game/job threads on Apple Silicon Performance cores even on battery,
                    // and the threads GT7 marks high priority ahead of its job workers.
                    pthread_set_qos_class_self_np(GuestQos(peer->attr.priority), 0);
                    if (name[0]) pthread_setname_np(name.data());
#endif
                    { std::lock_guard ready(lock_); }  // creator publishes handle first
                    if (!invoke_(*peer,start,argument)) std::_Exit(1);
                    if (!peer->exiting) peer->result = peer->cpu.gpr[AX];
                    if (!finish(*peer,thread_destructor.load())) std::_Exit(1);
                    std::lock_guard done(lock_);
                    peer->done = true;
                    --live_;
                    finished_.notify_all();
                }).detach();
            } catch (const std::system_error&) { threads_.erase(id); return EAGAIN; }
            ++live_;
            *reinterpret_cast<Address*>(arg) = id;
            return 0;
        } catch (const std::bad_alloc&) { return EAGAIN; }
    }
    case ThreadOp::Join: {
        auto it = threads_.find(arg);
        if (it == threads_.end()) return ESRCH;
        auto peer = it->second;
        if (arg == t.handle()) return EDEADLK;
        if (peer->joining) return EINVAL;
        peer->joining = true;
        finished_.wait(lock,[&]{return peer->done;});
        if (second) *reinterpret_cast<Address*>(second) = peer->result;
        threads_.erase(arg);
        return 0;
    }
    default: return EINVAL;
    }
}

bool AotThreads::finish(AotThread& t, Address destructor) {
    t.exiting = false;
    if (destructor && !invoke_(t,destructor,0)) return false;
    for (int i=0; i<4; ++i) {
        bool called = false;
        for (size_t k=0; k<keys_.size(); ++k) {
            auto value = t.specific[k];
            t.specific[k] = {};
            if (!value.value) continue;
            Address fn;
            { std::lock_guard guard(lock_);
              fn = keys_[k].active && keys_[k].sequence == value.sequence ? keys_[k].callback : 0; }
            if (fn) {
                if (!invoke_(t,fn,value.value)) return false;
                called = true;
            }
        }
        if (!called) break;
    }
    return true;
}

void AotThreads::await_workers() {
    std::unique_lock lock(lock_);
    entry->done = true;
    finished_.notify_all();
    finished_.wait(lock,[&]{return !live_;});
}
