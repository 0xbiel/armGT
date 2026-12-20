#include "native_sync.hpp"
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <thread>

using namespace armgt::aot;
static void check(bool ok) { if (!ok) std::abort(); }

int main() {
    NativeSync sync;
    uint64_t cv = 0, mutex = 0;
    const auto address = reinterpret_cast<uint64_t>(&mutex);
    auto lock = [&] { check(sync.call(SyncOp::MutexLock, &mutex, 0) == 0); };
    auto unlock = [&] { check(sync.call(SyncOp::MutexUnlock, &mutex, 0) == 0); };
    std::atomic<unsigned> ready{0}, finished{0};
    auto worker = [&](unsigned id) {
        lock();
        ready.fetch_or(id);
        int result = id == 1 ? sync.call(SyncOp::CondWait, &cv, address, id)
                             : sync.cond_timedwait_us(&cv, &mutex, 2000000, id);
        check(result == 0);
        finished.fetch_or(id);
        unlock();
    };
    std::thread first(worker, 1);
    while (ready.load() != 1) std::this_thread::yield();
    std::thread second(worker, 2);
    while (ready.load() != 3) std::this_thread::yield();
    lock(); // Both workers have released the mutex and registered their waits.
    check(sync.call(SyncOp::CondSignalTo, &cv, 4) == EPERM);
    check(sync.call(SyncOp::CondSignalTo, &cv, 2) == 0);
    check(sync.call(SyncOp::CondSignalTo, &cv, 2) == EPERM);
    unlock();
    second.join();
    check(finished.load() == 2);
    check(sync.call(SyncOp::CondSignal, &cv, 0) == 0);
    first.join();
    check(finished.load() == 3);
    lock();
    check(sync.cond_timedwait_us(&cv, &mutex, 100, 8) == ETIMEDOUT);
    check(sync.call(SyncOp::CondSignalTo, &cv, 8) == EPERM);
    unlock();
    ready = finished = 0;
    std::thread a(worker, 1), b(worker, 2);
    while (ready.load() != 3) std::this_thread::yield();
    lock();
    check(sync.call(SyncOp::CondBroadcast, &cv, 0) == 0);
    unlock();
    a.join(); b.join();
    check(finished.load() == 3);
    check(sync.call(SyncOp::CondDestroy, &cv, 0) == 0);
    check(sync.call(SyncOp::MutexDestroy, &mutex, 0) == 0);
}
