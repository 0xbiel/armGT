#include "aot_semaphore.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>

int AotSemaphores::create(uint32_t* out,unsigned attr,int initial,int maximum) {
    if (!out) return EFAULT;
    if (attr>2 || initial<0 || maximum<=0 || initial>maximum) return EINVAL;
    std::unique_lock guard(table_);
    auto id = next_++;
    objects_.emplace(id,std::make_shared<Sem>(initial,maximum,attr==1));
    *out = id;
    return 0;
}
std::shared_ptr<AotSemaphores::Sem> AotSemaphores::find(uint32_t id) {
    std::shared_lock guard(table_);
    auto it = objects_.find(id);
    return it == objects_.end() ? nullptr : it->second;
}
void AotSemaphores::wake_list(const std::vector<std::shared_ptr<Waiter>>& woken, int error) {
    for (const auto& w : woken) {
        {
            std::lock_guard wg(w->lock);
            w->result = error;
        }
        w->ready.notify_one();
    }
}
int AotSemaphores::wait(uint32_t id,int n,int priority,uint32_t* timeout,bool poll) {
    auto s = find(id);
    if (!s) return ESRCH;
    thread_local std::shared_ptr<Waiter> tls_waiter;
    if (!tls_waiter) tls_waiter = std::make_shared<Waiter>();
    auto w = tls_waiter;
    std::list<std::shared_ptr<Waiter>>::iterator entry;
    {
        std::unique_lock guard(s->lock);
        if (s->deleted) return ESRCH;
        if (n<=0 || n>s->maximum) return EINVAL;
        if (s->count>=n) { s->count-=n; return 0; }
        if (poll) return EBUSY;
        if (timeout && !*timeout) return ETIMEDOUT;
        {
            std::lock_guard wg(w->lock);
            w->count = n;
            w->priority = priority;
            w->result = -1;
        }
        auto pos = s->waiting.end();
        if (!s->fifo) pos = std::find_if(s->waiting.begin(),s->waiting.end(),[&](const auto& v){return v->priority>priority;});
        entry = s->waiting.insert(pos, w);
    }
    // Wait on per-waiter mutex/cv so waking N threads never causes a lock convoy on s->lock.
    std::unique_lock wg(w->lock);
    if (timeout) {
        using namespace std::chrono;
        auto until = steady_clock::now()+microseconds(*timeout);
        if (!w->ready.wait_until(wg,until,[&]{return w->result!=-1;})) {
            wg.unlock();
            bool erased = false;
            {
                std::lock_guard guard(s->lock);
                auto it = std::find(s->waiting.begin(), s->waiting.end(), w);
                if (it != s->waiting.end()) {
                    s->waiting.erase(it);
                    erased = true;
                }
            }
            if (erased) {
                *timeout=0;
                return ETIMEDOUT;
            }
            // Another thread already popped w from s->waiting and is waking us right now.
            wg.lock();
            w->ready.wait(wg, [&]{ return w->result != -1; });
        }
        *timeout=static_cast<uint32_t>(std::max<int64_t>(0,duration_cast<microseconds>(until-steady_clock::now()).count()));
    } else {
        w->ready.wait(wg,[&]{return w->result!=-1;});
    }
    return w->result;
}
int AotSemaphores::signal(uint32_t id,int n) {
    auto s = find(id);
    if (!s) return ESRCH;
    std::vector<std::shared_ptr<Waiter>> woken;
    {
        std::lock_guard guard(s->lock);
        if (s->deleted) return ESRCH;
        if (n<=0 || n>s->maximum-s->count) return EINVAL;
        s->count+=n;
        for (auto it=s->waiting.begin(); it!=s->waiting.end();) {
            auto& w = *it;
            if (w->count>s->count) { ++it; continue; }
            s->count-=w->count;
            woken.push_back(std::move(w));
            it=s->waiting.erase(it);
        }
    }
    if (!woken.empty()) wake_list(woken, 0);
    return 0;
}
int AotSemaphores::cancel(uint32_t id,int n,int* waiting) {
    auto s = find(id);
    if (!s) return ESRCH;
    std::vector<std::shared_ptr<Waiter>> woken;
    {
        std::lock_guard guard(s->lock);
        if (s->deleted) return ESRCH;
        if (n>s->maximum) return EINVAL;
        if (waiting) *waiting=static_cast<int>(s->waiting.size());
        s->count=n<0?s->initial:n;
        woken.assign(s->waiting.begin(), s->waiting.end());
        s->waiting.clear();
    }
    if (!woken.empty()) wake_list(woken, 85); // Orbis ECANCELED
    return 0;
}
int AotSemaphores::remove(uint32_t id) {
    std::shared_ptr<Sem> s;
    {
        std::unique_lock table(table_);
        auto it=objects_.find(id);
        if (it==objects_.end()) return ESRCH;
        s=std::move(it->second);
        objects_.erase(it);
    }
    std::vector<std::shared_ptr<Waiter>> woken;
    {
        std::lock_guard guard(s->lock);
        s->deleted=true;
        woken.assign(s->waiting.begin(), s->waiting.end());
        s->waiting.clear();
    }
    if (!woken.empty()) wake_list(woken, EACCES);
    return 0;
}
