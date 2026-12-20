#include "native_sync.hpp"
#include <cerrno>
#include <chrono>
#include <limits>
#ifdef ARMGT_TRACE_SYNC
#include <cstdio>
#include <pthread.h>
#endif

namespace armgt::aot {
int NativeSync::call(SyncOp op, Handle* slot, Handle arg, Handle thread) {
    if (!slot) return EFAULT;
    std::unique_lock table(table_);
    if (op == SyncOp::MutexAttrInit || op == SyncOp::CondAttrInit) {
        bool mutex = op == SyncOp::MutexAttrInit;
        auto& attrs = mutex ? mutex_attributes_ : condition_attributes_;
        attrs.emplace(next_, mutex ? 1 : 0);
        *slot = next_++;
        return 0;
    }
    if (op == SyncOp::MutexAttrDestroy || op == SyncOp::CondAttrDestroy) {
        auto& attrs = op == SyncOp::MutexAttrDestroy ? mutex_attributes_ : condition_attributes_;
        if (!attrs.erase(*slot)) return EINVAL;
        *slot = 0;
        return 0;
    }
    if (op == SyncOp::MutexAttrType || op == SyncOp::CondAttrClock) {
        bool mutex = op == SyncOp::MutexAttrType;
        auto& attrs = mutex ? mutex_attributes_ : condition_attributes_;
        auto it = attrs.find(*slot);
        int value = static_cast<int>(arg);
        if (it == attrs.end() || (mutex ? value < 1 || value > 4 :
              value != 0 && value != 1 && value != 2 && value != 4)) return EINVAL;
        it->second = value;
        return 0;
    }
    if (op == SyncOp::MutexInit || op == SyncOp::CondInit) {
        bool mutex = op == SyncOp::MutexInit;
        auto& attrs = mutex ? mutex_attributes_ : condition_attributes_;
        int attr = mutex ? 1 : 0;
        if (arg && *reinterpret_cast<Handle*>(arg)) {
            auto it = attrs.find(*reinterpret_cast<Handle*>(arg));
            if (it == attrs.end()) return EINVAL;
            attr = it->second;
        }
        if (mutex) mutexes_.emplace(next_,std::make_shared<Mutex>(attr));
        else conditions_.emplace(next_,std::make_shared<Condition>(attr));
        *slot = next_++;
        return 0;
    }
    bool cond = op == SyncOp::CondWait || op == SyncOp::CondBroadcast ||
                op == SyncOp::CondSignal || op == SyncOp::CondSignalTo || op == SyncOp::CondDestroy;
    if (op == SyncOp::MutexDestroy || op == SyncOp::CondDestroy) {
        if (*slot <= (cond ? 0u : 1u)) return 0;
        if (cond) {
            auto it = conditions_.find(*slot);
            if (it == conditions_.end()) return EINVAL;
            if (it->second.use_count() > 1) return EBUSY;
            conditions_.erase(it);
        } else {
            auto it = mutexes_.find(*slot);
            if (it == mutexes_.end()) return EINVAL;
            if (it->second.use_count() > 1) return EBUSY;
            { std::lock_guard guard(it->second->gate);
              if (it->second->depth) return EBUSY; }
            mutexes_.erase(it);
        }
        *slot = cond ? 1 : 2;
        return 0;
    }
    std::shared_ptr<Condition> cv;
    if (cond) {
        if (*slot == 0) {
            conditions_.emplace(next_,std::make_shared<Condition>(0));
            *slot = next_++;
        }
        auto it = conditions_.find(*slot);
        if (it == conditions_.end()) return EINVAL;
        cv = it->second;
        if (op != SyncOp::CondWait) {
            table.unlock();
            std::lock_guard guard(cv->gate);
            const Handle target = op == SyncOp::CondSignalTo ? arg : 0;
            for (auto* waiter : cv->queue) {
                if (waiter->signaled || (target && waiter->thread != target)) continue;
#ifdef ARMGT_TRACE_SYNC
                if (target) {
                    static const bool logged = [] { std::fprintf(stderr, "[armgt-sync] targeted wake active\n"); return true; }();
                    (void)logged;
                }
#endif
                waiter->signaled = true;
                waiter->wake.notify_one();
                if (op != SyncOp::CondBroadcast) return 0;
            }
            return target ? EPERM : 0;
        }
        slot = reinterpret_cast<Handle*>(arg);
        if (!slot) return EFAULT;
    }
    if (*slot <= 1) {
        if (op == SyncOp::MutexUnlock || cond) return EPERM;
        mutexes_.emplace(next_,std::make_shared<Mutex>(*slot == 1 ? 4 : 1));
        *slot = next_++;
    }
    auto it = mutexes_.find(*slot);
    if (it == mutexes_.end()) return EINVAL;
    auto mutex = it->second;
    table.unlock();
    std::unique_lock lock(mutex->gate);
    auto self = std::this_thread::get_id();
    if (cond) return cv->wait(*mutex, lock, thread, nullptr);
    if (op == SyncOp::MutexUnlock) {
        if (self != mutex->owner) return EPERM;
        if (!--mutex->depth) {
            mutex->owner = {};
            mutex->available.notify_one();
        }
        return 0;
    }
    if (self == mutex->owner && mutex->kind == 2) {
        if (mutex->depth == std::numeric_limits<unsigned>::max()) return EAGAIN;
        ++mutex->depth;
        return 0;
    }
    if (op == SyncOp::MutexTry && mutex->depth) return EBUSY;
    if (self == mutex->owner && mutex->kind == 1) return EDEADLK;
    mutex->available.wait(lock,[&] { return !mutex->depth; });
    mutex->owner = self;
    mutex->depth = 1;
    return 0;
}

int NativeSync::cond_timedwait_us(Handle* cond_slot, Handle* mutex_slot, uint64_t rel_us, Handle thread) {
    if (!cond_slot || !mutex_slot) return EFAULT;
    std::shared_ptr<Condition> cv;
    std::shared_ptr<Mutex> mutex;
    {
        std::unique_lock table(table_);
        if (*cond_slot == 0) {
            conditions_.emplace(next_, std::make_shared<Condition>(0));
            *cond_slot = next_++;
        }
        auto cit = conditions_.find(*cond_slot);
        if (cit == conditions_.end()) return EINVAL;
        cv = cit->second;
        if (*mutex_slot <= 1) return EPERM;
        auto mit = mutexes_.find(*mutex_slot);
        if (mit == mutexes_.end()) return EINVAL;
        mutex = mit->second;
    }
    std::unique_lock lock(mutex->gate);
    return cv->wait(*mutex, lock, thread, &rel_us);
}

// Register before releasing the guest mutex. A signal consumes exactly one
// eligible waiter, even if it cannot reacquire the guest mutex immediately.
int NativeSync::Condition::wait(Mutex& mutex, std::unique_lock<std::mutex>& lock,
                                Handle thread, const uint64_t* timeout) {
    const auto self = std::this_thread::get_id();
    if (self != mutex.owner) return EPERM;
    Waiter waiter(thread);
    std::unique_lock guard(gate);
    auto position = queue.insert(queue.end(), &waiter);
    const auto depth = mutex.depth;
    mutex.depth = 0;
    mutex.owner = {};
    mutex.available.notify_one();
    lock.unlock();
    const auto ready = [&] { return waiter.signaled; };
    if (timeout) waiter.wake.wait_for(guard, std::chrono::microseconds(*timeout), ready);
    else {
#ifdef ARMGT_TRACE_SYNC
        if (!waiter.wake.wait_for(guard, std::chrono::seconds(8), ready)) {
            char name[64]{};
            pthread_getname_np(pthread_self(), name, sizeof(name));
            std::fprintf(stderr, "[armgt-sync] blocked 8s: %s thread=%p condition=%p waiters=%zu\n",
                         name, reinterpret_cast<void*>(thread), static_cast<void*>(this), queue.size());
        }
#endif
        waiter.wake.wait(guard, ready);
    }
    queue.erase(position);
    guard.unlock();
    lock.lock();
    mutex.available.wait(lock, [&] { return !mutex.depth; });
    mutex.owner = self;
    mutex.depth = depth;
    return waiter.signaled ? 0 : ETIMEDOUT;
}

int NativeSync::cond_timedwait_abs(Handle* cond_slot, Handle* mutex_slot, int64_t tv_sec, int64_t tv_nsec, Handle thread) {
    if (tv_nsec < 0 || tv_nsec >= 1000000000) return EINVAL;
    auto target = std::chrono::system_clock::time_point(
        std::chrono::duration_cast<std::chrono::system_clock::duration>(
            std::chrono::seconds(tv_sec) + std::chrono::nanoseconds(tv_nsec)));
    auto now = std::chrono::system_clock::now();
    uint64_t rel_us = (target > now)
        ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(target - now).count())
        : 0;
    return cond_timedwait_us(cond_slot, mutex_slot, rel_us, thread);
}
}
