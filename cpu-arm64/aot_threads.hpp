#pragma once

#include "aot_state.hpp"
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

struct TlsTemplate { Address address, initialized, size, alignment; };
struct ThreadAttrs {
    // Match the runtime's seven-core user mode. Games size their job
    // pools from the set bits in the main thread's affinity mask.
    static constexpr Address kDefaultAffinity = 0x7f;
    Address stack = 0, size = 1 << 20, affinity = kDefaultAffinity;
    int priority = 0x2bc;  // PS4 default (700)
    int detach = 0, inherit = 4, policy = 1;  // PTHREAD_CREATE_JOINABLE, PTHREAD_INHERIT_SCHED, SCHED_FIFO
};

struct AotThread {
    ThreadState cpu{};
    ThreadAttrs attr;
    Address result = 0;
    bool exiting = false, done = false, joining = false;
    struct Specific { uint64_t sequence = 0; Address value = 0; };
    std::array<Specific,256> specific{};
    std::vector<Address> dtv;
    void* tls = nullptr;
    void* owned_stack = nullptr;
    size_t mapped_size = 0;
    AotThread(ThreadAttrs attributes, std::span<const TlsTemplate> images);
    ~AotThread();
    Address stack_top() const { return (attr.stack + attr.size) & ~Address(15); }
    Address handle() const { return reinterpret_cast<Address>(this); }
};

enum class ThreadOp {
    None, Self, KeyCreate, KeyDelete, GetSpecific, SetSpecific, Exit, Create, Join,
    AttrInit, AttrDestroy, AttrCurrent, AttrGetMask, AttrSetMask, AttrGetStack, AttrSetSize,
    AttrSetDetach, AttrGetDetach, AttrSetInherit, AttrGetInherit, AttrSetPolicy, AttrGetPolicy,
    AttrSetParam, AttrGetParam, AttrGetSize
};

class AotThreads {
public:
    using Invoke = std::function<bool(AotThread&,Address,Address)>;
    AotThreads(std::span<const TlsTemplate> templates, Invoke invoke);
    std::shared_ptr<AotThread> entry;
    Address call(AotThread& current, ThreadOp op, bool& error);
    bool finish(AotThread& thread, Address destructor);
    void await_workers();
    std::atomic<Address> thread_destructor{0};
private:
    void start_spin_probe();
    struct Key { bool active = false; Address callback = 0; uint64_t sequence = 0; };
    std::array<Key,256> keys_{};
    std::map<Address,std::shared_ptr<AotThread>> threads_;
    std::map<Address,ThreadAttrs> attributes_;
    Address next_attr_ = 1;
    size_t live_ = 0;
    std::condition_variable finished_;
    std::mutex lock_;
    std::span<const TlsTemplate> images_;
    Invoke invoke_;
};
