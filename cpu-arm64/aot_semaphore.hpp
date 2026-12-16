#pragma once
#include <condition_variable>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

class AotSemaphores {
public:
    int create(uint32_t* out, unsigned attr, int initial, int maximum);
    int wait(uint32_t id, int count, int priority, uint32_t* timeout, bool poll);
    int signal(uint32_t id, int count);
    int cancel(uint32_t id, int count, int* waiting);
    int remove(uint32_t id);
private:
    struct Waiter {
        int count = 0;
        int priority = 0;
        int result = -1;
        std::mutex lock;
        std::condition_variable ready;
    };
    struct Sem {
        std::mutex lock;
        std::list<std::shared_ptr<Waiter>> waiting;
        int count, initial, maximum;
        bool fifo, deleted = false;
        Sem(int n, int max, bool ordered) : count(n),initial(n),maximum(max),fifo(ordered) {}
    };
    std::shared_mutex table_;
    uint32_t next_ = 1;
    std::map<uint32_t,std::shared_ptr<Sem>> objects_;
    std::shared_ptr<Sem> find(uint32_t id);
    static void wake_list(const std::vector<std::shared_ptr<Waiter>>& woken, int error);
};
