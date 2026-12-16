// Native macOS implementation of PS4 kernel event queues (OrbisKernelEqueue)
// and event flags (OrbisKernelEventFlag).

#include "aot_equeue.hpp"
#include "aot_services.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace armgt::aot {
namespace {

struct EqueueItem {
    OrbisKernelEvent event{};
    bool triggered = false;
    bool is_timer = false;
    bool one_shot = false;
    std::chrono::nanoseconds interval{0};
    std::chrono::steady_clock::time_point next_fire{};

    void clear() {
        triggered = false;
        event.fflags = 0;
        event.data = 0;
    }

    void trigger_display(void* trigger_data) {
        triggered = true;
        if (trigger_data != nullptr) {
            uint64_t hint_raw = reinterpret_cast<uint64_t>(trigger_data);
            uint64_t event_id = hint_raw & 0xffull;
            if (event_id == event.ident && event.ident != 0xfe) {
                uint64_t time = active_read_tsc() & 0xfffull;
                uint64_t counter = (event.data >> 12) & 0xfull;
                if (counter != 0xf) ++counter;
                event.data = time | (counter << 12) | (hint_raw & 0xffffffffffff0000ull);
            }
        }
    }
};

struct EqueueObj {
    int64_t handle = 0;
    std::string name;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<EqueueItem> items;

    bool add_event(uint64_t ident, int16_t filter, uint16_t flags, uint32_t fflags,
                   uint64_t data, void* udata, std::chrono::nanoseconds timer_interval = {}) {
        std::lock_guard lock(mutex);
        auto it = std::find_if(items.begin(), items.end(), [&](const EqueueItem& e) {
            return e.event.ident == ident && e.event.filter == filter;
        });
        const bool is_timer = (filter == EventFilter::Timer || filter == EventFilter::HrTimer);
        const auto now = std::chrono::steady_clock::now();
        if (it != items.end()) {
            it->event.udata = udata;
            if (is_timer) {
                it->interval = timer_interval;
                it->next_fire = now + timer_interval;
                it->one_shot = (flags & EventFlags::OneShot) != 0;
            }
            cv.notify_all();
            return true;
        }
        EqueueItem item{};
        item.event.ident = ident;
        item.event.filter = filter;
        item.event.flags = flags & ~EventFlags::Add;
        if (filter != EventFilter::User) {
            item.event.flags |= EventFlags::Clear;
        }
        item.event.fflags = fflags;
        item.event.data = 0;
        item.event.udata = udata;
        item.is_timer = is_timer;
        item.one_shot = (flags & EventFlags::OneShot) != 0;
        if (is_timer) {
            item.interval = timer_interval;
            item.next_fire = now + timer_interval;
        }
        items.push_back(item);
        cv.notify_all();
        return true;
    }

    bool remove_event(uint64_t ident, int16_t filter) {
        std::lock_guard lock(mutex);
        auto it = std::find_if(items.begin(), items.end(), [&](const EqueueItem& e) {
            return e.event.ident == ident && e.event.filter == filter;
        });
        if (it == items.end()) return false;
        items.erase(it);
        cv.notify_all();
        return true;
    }

    bool trigger_event(uint64_t ident, int16_t filter, void* trigger_data) {
        bool found = false;
        {
            std::lock_guard lock(mutex);
            for (auto& item : items) {
                if (item.event.ident == ident && item.event.filter == filter) {
                    if (filter == EventFilter::VideoOut) {
                        item.trigger_display(trigger_data);
                    } else if (filter == EventFilter::User) {
                        item.triggered = true;
                        item.event.udata = trigger_data;
                    } else if (filter == EventFilter::Timer || filter == EventFilter::HrTimer) {
                        item.triggered = true;
                        item.event.data++;
                    } else {
                        item.triggered = true;
                        item.event.data = reinterpret_cast<uint64_t>(trigger_data);
                    }
                    found = true;
                }
            }
        }
        if (found) cv.notify_all();
        return found;
    }

    void fire_due_timers_locked(std::chrono::steady_clock::time_point now) {
        for (auto& item : items) {
            if (!item.is_timer) continue;
            if (now >= item.next_fire) {
                item.triggered = true;
                item.event.data++;
                if (!item.one_shot && item.interval.count() > 0) {
                    auto elapsed = now - item.next_fire;
                    auto steps = elapsed / item.interval + 1;
                    item.next_fire += item.interval * steps;
                } else {
                    item.next_fire = std::chrono::steady_clock::time_point::max();
                }
            }
        }
    }

    std::chrono::steady_clock::time_point earliest_timer_locked() const {
        auto earliest = std::chrono::steady_clock::time_point::max();
        for (const auto& item : items) {
            if (item.is_timer && !item.triggered && item.next_fire < earliest) {
                earliest = item.next_fire;
            }
        }
        return earliest;
    }

    int collect_locked(OrbisKernelEvent* out, int max_events) {
        int count = 0;
        for (auto it = items.begin(); it != items.end() && count < max_events;) {
            if (it->triggered) {
                out[count++] = it->event;
                if (it->event.flags & EventFlags::Clear) {
                    it->clear();
                }
                if (it->event.flags & EventFlags::OneShot) {
                    it = items.erase(it);
                } else {
                    ++it;
                }
            } else {
                ++it;
            }
        }
        return count;
    }

    int wait_events(OrbisKernelEvent* out, int num, const uint32_t* timeout_us) {
        std::unique_lock lock(mutex);
        const bool has_timeout = (timeout_us != nullptr);
        const auto deadline = has_timeout
            ? std::chrono::steady_clock::now() + std::chrono::microseconds(*timeout_us)
            : std::chrono::steady_clock::time_point::max();

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            fire_due_timers_locked(now);
            int count = collect_locked(out, num);
            if (count > 0) return count;
            if (has_timeout && (*timeout_us == 0 || now >= deadline)) return 0;

            auto next_timer = earliest_timer_locked();
            auto wake_at = std::min(deadline, next_timer);
            if (wake_at == std::chrono::steady_clock::time_point::max()) {
                cv.wait(lock);
            } else {
                cv.wait_until(lock, wake_at);
            }
        }
    }
};

std::mutex g_eq_table_mutex;
std::unordered_map<int64_t, std::shared_ptr<EqueueObj>> g_equeues;
std::atomic<int64_t> g_next_eq_handle{1000};

std::shared_ptr<EqueueObj> lookup_eq(int64_t eq) {
    std::lock_guard lock(g_eq_table_mutex);
    auto it = g_equeues.find(eq);
    return it == g_equeues.end() ? nullptr : it->second;
}

// --- Event Flags ---
struct EventFlagObj {
    std::mutex mutex;
    std::condition_variable cv;
    uint64_t bits = 0;
    uint32_t attr = 0;
    bool cancelled = false;
    bool deleted = false;
    int waiters = 0;
};

constexpr uint32_t EF_WAIT_AND = 0x01u;
constexpr uint32_t EF_WAIT_OR = 0x02u;
constexpr uint32_t EF_WAIT_CLEAR = 0x10u;
constexpr uint32_t EF_WAIT_CLEAR_PAT = 0x20u;

std::mutex g_ef_mutex;
std::unordered_map<uint64_t, std::shared_ptr<EventFlagObj>> g_event_flags;
std::atomic<uint64_t> g_next_ef_handle{1};

std::shared_ptr<EventFlagObj> lookup_ef(uint64_t handle) {
    std::lock_guard lock(g_ef_mutex);
    auto it = g_event_flags.find(handle);
    return it == g_event_flags.end() ? nullptr : it->second;
}

bool ef_matches(uint64_t bits, uint64_t pat, uint32_t mode) {
    if (mode & EF_WAIT_OR) return (bits & pat) != 0;
    return (bits & pat) == pat;
}

}  // namespace

bool equeue_exists(int64_t eq) {
    return lookup_eq(eq) != nullptr;
}

bool equeue_add_event(int64_t eq, uint64_t ident, int16_t filter, uint16_t flags,
                      uint32_t fflags, uint64_t data, void* udata) {
    auto obj = lookup_eq(eq);
    return obj && obj->add_event(ident, filter, flags, fflags, data, udata);
}

bool equeue_remove_event(int64_t eq, uint64_t ident, int16_t filter) {
    auto obj = lookup_eq(eq);
    return obj && obj->remove_event(ident, filter);
}

bool equeue_trigger_event(int64_t eq, uint64_t ident, int16_t filter, void* trigger_data) {
    auto obj = lookup_eq(eq);
    return obj && obj->trigger_event(ident, filter, trigger_data);
}

namespace {

ARMGT_SERVICE(sceKernelCreateEqueue) {
    auto* eq_out = call.pointer<int64_t>(0);
    const char* name = call.pointer<const char>(1);
    if (!eq_out || !name) {
        call.status(kernel_error(EINVAL));
        return true;
    }
    if (strnlen(name, 33) > 32) {
        call.status(kernel_error(ENAMETOOLONG));
        return true;
    }
    auto obj = std::make_shared<EqueueObj>();
    obj->handle = g_next_eq_handle.fetch_add(1);
    obj->name = name;
    {
        std::lock_guard lock(g_eq_table_mutex);
        g_equeues.emplace(obj->handle, obj);
    }
    *eq_out = obj->handle;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelDeleteEqueue) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    std::lock_guard lock(g_eq_table_mutex);
    if (g_equeues.erase(eq) == 0) {
        call.status(kernel_error(EBADF));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelWaitEqueue) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    auto* ev = call.pointer<OrbisKernelEvent>(1);
    int num = call.i32(2);
    auto* out = call.pointer<int32_t>(3);
    auto* timo = call.pointer<uint32_t>(4);
    auto obj = lookup_eq(eq);
    if (!obj) {
        call.status(kernel_error(EBADF));
        return true;
    }
    if (!ev || !out) {
        call.status(kernel_error(EFAULT));
        return true;
    }
    if (num < 1) {
        *out = 0;
        call.status(kernel_error(EINVAL));
        return true;
    }
    int count = obj->wait_events(ev, num, timo);
    *out = count;
    if (count == 0) {
        call.status(kernel_error(ETIMEDOUT));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelAddUserEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    obj->add_event(id, EventFilter::User, EventFlags::Add, 0, 0, nullptr);
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelAddUserEventEdge) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    obj->add_event(id, EventFilter::User, EventFlags::Add | EventFlags::Clear, 0, 0, nullptr);
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelTriggerUserEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    void* udata = call.pointer<void>(2);
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    if (!obj->trigger_event(id, EventFilter::User, udata)) {
        call.status(kernel_error(ENOENT));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelDeleteUserEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    if (!obj->remove_event(id, EventFilter::User)) {
        call.status(kernel_error(ENOENT));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelAddTimerEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    uint32_t usec = static_cast<uint32_t>(call.arg(2));
    void* udata = call.pointer<void>(3);
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    obj->add_event(id, EventFilter::Timer, EventFlags::Add, 0, usec / 1000, udata,
                   std::chrono::microseconds(usec));
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelDeleteTimerEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    if (!obj->remove_event(id, EventFilter::Timer)) {
        call.status(kernel_error(ENOENT));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelAddHRTimerEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    const auto* ts = call.pointer<int64_t>(2);
    void* udata = call.pointer<void>(3);
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    if (!ts) { call.status(kernel_error(EFAULT)); return true; }
    int64_t ns = ts[0] * 1000000000ll + ts[1];
    if (ns < 0) ns = 0;
    obj->add_event(id, EventFilter::HrTimer, EventFlags::Add | EventFlags::OneShot, 0, 0, udata,
                   std::chrono::nanoseconds(ns));
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelDeleteHRTimerEvent) {
    int64_t eq = static_cast<int64_t>(call.arg(0));
    uint64_t id = static_cast<uint64_t>(static_cast<int64_t>(call.i32(1)));
    auto obj = lookup_eq(eq);
    if (!obj) { call.status(kernel_error(EBADF)); return true; }
    if (!obj->remove_event(id, EventFilter::HrTimer)) {
        call.status(kernel_error(ENOENT));
        return true;
    }
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventId) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.result(ev ? ev->ident : 0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventFilter) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.status(ev ? static_cast<int32_t>(ev->filter) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventData) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.result(ev ? ev->data : 0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventFflags) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.result(ev ? ev->fflags : 0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventUserData) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.result(ev ? reinterpret_cast<uint64_t>(ev->udata) : 0);
    return true;
}

ARMGT_SERVICE(sceKernelGetEventError) {
    const auto* ev = call.pointer<OrbisKernelEvent>(0);
    call.status(ev && (ev->flags & 0x4000u) ? static_cast<int32_t>(ev->data) : 0);
    return true;
}

// --- Event Flags ---
ARMGT_SERVICE(sceKernelCreateEventFlag) {
    auto* out = call.pointer<uint64_t>(0);
    const char* name = call.pointer<const char>(1);
    uint32_t attr = static_cast<uint32_t>(call.arg(2));
    uint64_t init = call.arg(3);
    if (!out || !name) { call.status(kernel_error(EINVAL)); return true; }
    auto obj = std::make_shared<EventFlagObj>();
    obj->bits = init;
    obj->attr = attr;
    uint64_t h = g_next_ef_handle.fetch_add(1);
    {
        std::lock_guard lock(g_ef_mutex);
        g_event_flags.emplace(h, obj);
    }
    *out = h;
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelDeleteEventFlag) {
    uint64_t h = call.arg(0);
    std::shared_ptr<EventFlagObj> obj;
    {
        std::lock_guard lock(g_ef_mutex);
        auto it = g_event_flags.find(h);
        if (it == g_event_flags.end()) { call.status(kernel_error(ESRCH)); return true; }
        obj = it->second;
        g_event_flags.erase(it);
    }
    {
        std::lock_guard lock(obj->mutex);
        obj->deleted = true;
    }
    obj->cv.notify_all();
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelSetEventFlag) {
    auto obj = lookup_ef(call.arg(0));
    if (!obj) { call.status(kernel_error(ESRCH)); return true; }
    {
        std::lock_guard lock(obj->mutex);
        obj->bits |= call.arg(1);
    }
    obj->cv.notify_all();
    call.result(0);
    return true;
}

ARMGT_SERVICE(sceKernelClearEventFlag) {
    auto obj = lookup_ef(call.arg(0));
    if (!obj) { call.status(kernel_error(ESRCH)); return true; }
    {
        std::lock_guard lock(obj->mutex);
        obj->bits &= call.arg(1);
    }
    call.result(0);
    return true;
}

static int32_t wait_event_flag_impl(uint64_t h, uint64_t pat, uint32_t mode, uint64_t* result,
                                    uint32_t* timeout_us, bool poll_only) {
    if (pat == 0) return kernel_error(EINVAL);
    auto obj = lookup_ef(h);
    if (!obj) return kernel_error(ESRCH);
    std::unique_lock lock(obj->mutex);
    auto finish = [&] {
        if (result) *result = obj->bits;
        if (mode & EF_WAIT_CLEAR) obj->bits = 0;
        else if (mode & EF_WAIT_CLEAR_PAT) obj->bits &= ~pat;
    };
    if (ef_matches(obj->bits, pat, mode)) {
        finish();
        return 0;
    }
    if (poll_only) {
        if (result) *result = obj->bits;
        return kernel_error(EBUSY);
    }
    if (timeout_us && *timeout_us == 0) {
        if (result) *result = obj->bits;
        return kernel_error(ETIMEDOUT);
    }
    auto pred = [&] { return obj->deleted || obj->cancelled || ef_matches(obj->bits, pat, mode); };
    obj->waiters++;
    bool ok = true;
    if (timeout_us) {
        auto start = std::chrono::steady_clock::now();
        ok = obj->cv.wait_for(lock, std::chrono::microseconds(*timeout_us), pred);
        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        *timeout_us = (elapsed >= *timeout_us) ? 0u : static_cast<uint32_t>(*timeout_us - elapsed);
    } else {
        obj->cv.wait(lock, pred);
    }
    obj->waiters--;
    if (obj->deleted) return kernel_error(EACCES);
    if (obj->cancelled) {
        if (obj->waiters == 0) obj->cancelled = false;
        return kernel_error(ECANCELED);
    }
    if (!ok) {
        if (result) *result = obj->bits;
        return kernel_error(ETIMEDOUT);
    }
    finish();
    return 0;
}

ARMGT_SERVICE(sceKernelWaitEventFlag) {
    call.status(wait_event_flag_impl(call.arg(0), call.arg(1), static_cast<uint32_t>(call.arg(2)),
                                     call.pointer<uint64_t>(3), call.pointer<uint32_t>(4), false));
    return true;
}

ARMGT_SERVICE(sceKernelPollEventFlag) {
    call.status(wait_event_flag_impl(call.arg(0), call.arg(1), static_cast<uint32_t>(call.arg(2)),
                                     call.pointer<uint64_t>(3), nullptr, true));
    return true;
}

ARMGT_SERVICE(sceKernelCancelEventFlag) {
    auto obj = lookup_ef(call.arg(0));
    if (!obj) { call.status(kernel_error(ESRCH)); return true; }
    int32_t waiting = 0;
    {
        std::lock_guard lock(obj->mutex);
        obj->bits = call.arg(1);
        waiting = obj->waiters;
        if (waiting > 0) obj->cancelled = true;
    }
    if (auto* out = call.pointer<int32_t>(2)) *out = waiting;
    obj->cv.notify_all();
    call.result(0);
    return true;
}

const NamedService services[] = {
#define S(name) {#name, name},
    S(sceKernelCreateEqueue) S(sceKernelDeleteEqueue) S(sceKernelWaitEqueue)
    S(sceKernelAddUserEvent) S(sceKernelAddUserEventEdge) S(sceKernelTriggerUserEvent)
    S(sceKernelDeleteUserEvent) S(sceKernelAddTimerEvent) S(sceKernelDeleteTimerEvent)
    S(sceKernelAddHRTimerEvent) S(sceKernelDeleteHRTimerEvent)
    S(sceKernelGetEventId) S(sceKernelGetEventFilter) S(sceKernelGetEventData)
    S(sceKernelGetEventFflags) S(sceKernelGetEventUserData) S(sceKernelGetEventError)
    S(sceKernelCreateEventFlag) S(sceKernelDeleteEventFlag) S(sceKernelSetEventFlag)
    S(sceKernelClearEventFlag) S(sceKernelWaitEventFlag) S(sceKernelPollEventFlag)
    S(sceKernelCancelEventFlag)
#undef S
};
const bool registered = register_services(std::begin(services), std::end(services));

}  // namespace
}  // namespace armgt::aot
