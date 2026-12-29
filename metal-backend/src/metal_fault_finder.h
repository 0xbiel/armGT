#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace armgt::metal {

// Shaders that ran in one command buffer: G(eometry), T(essellation), D(epth), R(aster), C(ompute)
// or O(ther work of the renderer). Only the first four can run alone or be left out.
struct FaultItem {
    char kind = 0;
    std::uint64_t first = 0;   // vertex, geometry, hull or compute shader
    std::uint64_t second = 0;  // pixel shader
    bool copied = false;       // drew from copies instead of the game's own memory
    bool operator==(const FaultItem& other) const {
        return kind == other.kind && first == other.first && second == other.second;
    }
    bool Drawing() const { return kind != 'C' && kind != 'O'; }
};

// A GPU fault names a command buffer, not a draw. Macs with an M1 or M2 stop a command buffer for memory
// accesses that newer ones ignore, and macOS stops listening to a queue that keeps causing them. This
// finds the shader responsible: everything in the faulted command buffer becomes a suspect, each
// suspect then runs in a command buffer of its own. The one that faults there twice draws from copies of
// the game's memory from then on, and is left out if it still faults.
class FaultFinder {
public:
    static constexpr unsigned kCleanRuns = 4;
    static constexpr unsigned kFaultsAlone = 2;
    static constexpr unsigned kMaxCopies = 4;  // shaders drawn from copies: a race with copies only runs at 4 FPS

    // Called by Metal on any thread when a command buffer ends.
    void Completed(std::vector<FaultItem> items, bool faulted) {
        if (!faulted && (!searching_.load(std::memory_order_acquire) || items.size() != 1)) return;
        std::lock_guard lock(mutex_);
        reports_.push_back({std::move(items), faulted});
        pending_.store(true, std::memory_order_release);
    }

    // The rest belongs to the render thread.
    void Update() {
        if (!pending_.load(std::memory_order_acquire)) return;
        std::vector<Report> reports;
        {
            std::lock_guard lock(mutex_);
            reports.swap(reports_);
            pending_.store(false, std::memory_order_release);
        }
        for (auto& report : reports) report.faulted ? Faulted(report.items) : Clean(report.items.front());
        searching_.store(!suspects_.empty(), std::memory_order_release);
        active_ = !suspects_.empty() || !skipped_.empty() || !copied_.empty();
    }
    bool Active() const { return active_; }
    bool Skip(const FaultItem& item) const { return active_ && std::ranges::find(skipped_, item) != skipped_.end(); }
    bool Alone(const FaultItem& item) const { return active_ && Suspect(item) != suspects_.end(); }
    bool Copy(const FaultItem& item) const {
        if (!active_ || !item.Drawing()) return false;
        if (Copied(item)) return true;
        const auto it = Suspect(item);
        return it != suspects_.end() && it->copy;
    }
    bool Searching() const { return active_ && !suspects_.empty(); }

private:
    struct Report {
        std::vector<FaultItem> items;
        bool faulted;
    };
    struct Entry {
        FaultItem item;
        unsigned clean = 0;
        unsigned faults = 0; // while it ran alone
        bool copy = false;   // now tried with copies
    };
    std::vector<Entry>::const_iterator Suspect(const FaultItem& item) const {
        return std::ranges::find(suspects_, item, &Entry::item);
    }
    void Faulted(std::vector<FaultItem>& items) {
        std::vector<FaultItem> distinct;
        for (const auto& item : items) {
            if (!Skipped(item) && std::ranges::find(distinct, item) == distinct.end()) distinct.push_back(item);
        }
        if (distinct.size() == 1 && distinct.front().Drawing()) {
            const auto item = distinct.front();
            auto it = std::ranges::find(suspects_, item, &Entry::item);
            if (it == suspects_.end()) it = suspects_.insert(it, {item, 0, 0, item.copied});
            if (it->copy && !item.copied) return;  // submitted before it got copies
            it->clean = 0;
            if (++it->faults < kFaultsAlone) return;
            if (!it->copy && copied_.size() < kMaxCopies) {
                it->copy = true;
                it->faults = 0;
                Log("faults the GPU. Trying copies of its memory", item);
                return;
            }
            std::erase_if(suspects_, [&](const Entry& e) { return e.item == item; });
            std::erase(copied_, item);
            skipped_.push_back(item);
            Log(item.copied ? "still faults the GPU with copies. Leaving it out" : "faults the GPU. Leaving it out", item);
            return;
        }
        std::fprintf(stderr, "[armgt-gpu-fault] %zu shaders shared the faulted commands\n", distinct.size());
        for (const auto& item : distinct) {
            if (const auto it = std::ranges::find(suspects_, item, &Entry::item); it != suspects_.end()) it->clean = 0;
            else if (item.Drawing()) suspects_.push_back({item});
            if (logged_ < 400) {
                ++logged_;
                std::fprintf(stderr, "[armgt-gpu-fault]   suspect %c %#llx %#llx\n", item.kind,
                             static_cast<unsigned long long>(item.first), static_cast<unsigned long long>(item.second));
            }
        }
    }
    void Clean(const FaultItem& item) {
        const auto it = std::ranges::find(suspects_, item, &Entry::item);
        if (it == suspects_.end() || (it->copy && !item.copied) || ++it->clean < kCleanRuns) return;
        if (it->copy && !Copied(item)) {
            copied_.push_back(item);
            Log("works with copies of its memory", item);
        }
        suspects_.erase(it);
        if (suspects_.empty()) std::fprintf(stderr, "[armgt-gpu-fault] Every suspect ran without a fault\n");
    }
    bool Skipped(const FaultItem& item) const { return std::ranges::find(skipped_, item) != skipped_.end(); }
    bool Copied(const FaultItem& item) const { return std::ranges::find(copied_, item) != copied_.end(); }
    static void Log(const char* what, const FaultItem& item) {
        std::fprintf(stderr, "[armgt-gpu-fault] Shader %c %#llx %#llx %s\n", item.kind,
                     static_cast<unsigned long long>(item.first), static_cast<unsigned long long>(item.second), what);
    }

    std::mutex mutex_;
    std::vector<Report> reports_;
    std::atomic<bool> pending_{false}, searching_{false};
    std::vector<Entry> suspects_;
    std::vector<FaultItem> skipped_;
    std::vector<FaultItem> copied_;
    bool active_ = false;
    unsigned logged_ = 0;
};

} // namespace armgt::metal
