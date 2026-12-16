#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace armgt::aot {
enum class SyncOp {
    None, MutexInit, MutexLock, MutexTry, MutexUnlock, MutexDestroy,
    MutexAttrInit, MutexAttrDestroy, MutexAttrType, CondInit, CondWait,
    CondSignal, CondBroadcast, CondDestroy, CondAttrInit, CondAttrDestroy, CondAttrClock
};

// Each guest mutex and condition has its own wait queue. The table lock is
// released before a host thread waits on either object.
class NativeSync {
    using Handle = uint64_t;
    struct Mutex {
        std::mutex gate;
        std::condition_variable available;
        std::thread::id owner;
        unsigned depth = 0;
        int kind;
        explicit Mutex(int type) : kind(type) {}
    };
    struct Condition {
        std::mutex gate;
        std::condition_variable changed;
        int clock;
        explicit Condition(int value) : clock(value) {}
    };
    std::mutex table_;
    Handle next_ = 3;
    std::unordered_map<Handle, std::shared_ptr<Mutex>> mutexes_;
    std::unordered_map<Handle, std::shared_ptr<Condition>> conditions_;
    std::unordered_map<Handle, int> mutex_attributes_, condition_attributes_;
public:
    int call(SyncOp op, Handle* slot, Handle arg);
    int cond_timedwait_us(Handle* cond_slot, Handle* mutex_slot, uint64_t rel_us);
    int cond_timedwait_abs(Handle* cond_slot, Handle* mutex_slot, int64_t tv_sec, int64_t tv_nsec);
};
}
