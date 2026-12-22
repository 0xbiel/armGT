#pragma once
#include "aot_memory_access.hpp"
#include "aot_race_options.hpp"
#include "aot_services.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>

// Controls for a LAN Battle server. GT7 1.71 describes a race as JSON. A LAN room keeps the race it
// was created with, so its track and rules are set just before that. Sessions start and stop with
// GT7's own host requests. The launcher uses files in ARMGT_SERVER_DIR:
//   race        what to change in a new room's race: "<section> <key> <JSON value>" lines
//   setup.json  the race GT7 is using, written once the room is open
//   step        GT7's number for the current part of the event, see Step
//   command     "<number> <word>": practice, qualifier, race or cancel
//   reply       "<number> ok" or why not
//   room        "open" once the room exists, "practice" once drivers may enter the track
namespace armgt::aot::server {
// GT7's own std::string: an allocator, 15 inline characters or a pointer, a size and a capacity.
struct Text {
    uint64_t allocator = 0;
    union { char bytes[16]; const char* pointer; };
    uint64_t size = 0, capacity = 0;
    Text() { std::memset(bytes, 0, sizeof(bytes)); }
    std::string_view view() const {
        const char* p = capacity > 15 ? pointer : bytes;
        if (size > (1u << 22) || size > capacity || !accessible(p, size + 1, VM_PROT_READ)) return {};
        return {p, size};
    }
};
static_assert(sizeof(Text) == 40);

constexpr Address readJson = 0x10ac3a0, writeJson = 0x10ab500, permit = 0x3912d50, qualifier = 0x39120e0,
                  start = 0x39123e0, cancel = 0x39126e0, sequence = 0x3930130, schedulerThread = 0x2c1c910,
                  animation = 0x3930100, finishAnimation = 0x390fe00;
// GT7's steps for LAN rooms (GTGameSystem::Race::CSL...Op). Each takes only some requests, and a
// request in the wrong step would wait forever.
enum Step : uint16_t { beforePractice = 140, inPractice = 141, inQualifier = 162, beforeRace = 170, inRace = 182 };
// GT7's script calls these through its wrappers, each with a pointer to its arguments.
constexpr Address roleWrapper = 0x1c5ea0, permitWrapper = 0x1c5f40, firstPart = 0x108f910, lastPart = 0x1090020;

inline bool compatible(Address base) {
    using race_options::matches;
    return matches(base + readJson, "\x55\x48\x89\xe5\x41\x57\x41\x56\x53\x48\x83\xec\x28\x4c\x8b\x3d\x2c\x29") &&
           matches(base + writeJson, "\x55\x48\x89\xe5\x41\x57\x41\x56\x53\x48\x83\xec\x28\x4c\x8b\x3d\xcc\x37") &&
           matches(base + permit, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x78") &&
           matches(base + start, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x78\x4c\x8b\x25") &&
           matches(base + cancel, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x78\x4c\x8b\x25") &&
           matches(base + qualifier, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x78\x4c\x8b\x25") &&
           matches(base + schedulerThread, "\x55\x48\x89\xe5\x41\x57\x41\x56\x53\x48\x83\xec\x18") &&
           matches(base + finishAnimation, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x50\x41\x89\xfe") &&
           matches(base + permitWrapper, "\x48\x8b\x36\xe9\x58\xa5\x76\x03");
}

// Replace one simple value in a section of GT7's JSON. Returns whether the text has it.
inline bool replace(std::string& json, std::string_view section, std::string_view key, std::string_view value) {
    const auto from = json.find("\"GTParameter::" + std::string(section) + "Parameter\"");
    if (from == json.npos) return false;
    const auto next = json.find("\"GTParameter::", from + 1);
    const auto name = "\"" + std::string(key) + "\"";
    const auto at = json.find(name, from + 1);
    if (at == json.npos || at >= next) return false;
    auto begin = json.find(':', at + name.size());
    if (begin == json.npos) return false;
    begin = json.find_first_not_of(" \t\r\n", begin + 1);
    if (begin == json.npos || json[begin] == '{' || json[begin] == '[') return false;
    auto end = json[begin] == '"' ? json.find('"', begin + 1) : json.find_first_of(",}] \t\r\n", begin);
    if (end == json.npos) return false;
    if (json[begin] == '"') ++end;
    json.replace(begin, end - begin, value);
    return true;
}

class Control {
public:
    Control(std::string folder, Address base) : folder_(std::move(folder)), base_(base) {}
    void put(const char* name, std::string_view text) const {
        const auto path = folder_ + "/" + name, part = path + ".part";
        if (FILE* file = std::fopen(part.c_str(), "w")) {
            const bool complete = std::fwrite(text.data(), 1, text.size(), file) == text.size();
            if (std::fclose(file) == 0 && complete) std::rename(part.c_str(), path.c_str());
        }
    }
    std::string get(const char* name) const {
        std::string text;
        if (FILE* file = std::fopen((folder_ + "/" + name).c_str(), "r")) {
            char bytes[4096];
            for (size_t n; text.size() < (1u << 20) && (n = std::fread(bytes, 1, sizeof(bytes), file));) text.append(bytes, n);
            std::fclose(file);
        }
        return text;
    }
    void seen(const char* state) {
        if (std::string_view(state) == "practice" || !opened_) put("room", state);
        opened_ = true;
    }
    // GT7's script read a part of a race setup: the new room's before it opens, then the room's.
    void part(Address setup) {
        if (!setup || known_ || busy_) return;
        const auto now = std::chrono::steady_clock::now();
        if (setup == last_ && now - checked_ < std::chrono::milliseconds(50)) return;
        last_ = setup;
        checked_ = now;
        busy_ = true;
        if (opened_) known_ = save(setup);
        else if (const auto changes = get("race"); !changes.empty()) prepare(setup, changes);
        busy_ = false;
    }
    void watch() {
        std::thread([this] {
            std::string last;
            for (;; usleep(200'000)) {
                auto text = get("command");
                if (text.empty() || text.back() != '\n' || text == last || waiting_) continue;
                last = text;
                text.pop_back();
                command_ = std::move(text);
                waiting_.store(true, std::memory_order_release);
            }
        }).detach();
    }
    // Host functions wait until GT7's main thread has handled the request. Its script waits in a
    // coroutine. Anything else on that thread would wait for itself, so run on another one.
    bool opened() const { return opened_; }
    bool due() const { return waiting_.load(std::memory_order_acquire); }
    void run() {
        report();
        if (!due()) return;
        const auto space = command_.find(' ');
        const auto word = space == command_.npos ? std::string() : command_.substr(space + 1);
        const auto result = perform(word);
        std::fprintf(stderr, "[armgt-server] %s: %s\n", command_.c_str(), result.c_str());
        put("reply", command_.substr(0, space) + " " + result + "\n");
        waiting_.store(false, std::memory_order_release);
    }

private:
    // GT7 numbers the steps of an event. It takes each request only in some of them.
    void report() {
        const auto now = std::chrono::steady_clock::now();
        if (!opened_ || now < next_) return;
        next_ = now + std::chrono::milliseconds(200);
        uint64_t step = 0;
        if (!run_guest_callback(base_ + sequence, 0, 0, 0, step)) return;
        // A race starts once every member has finished watching its introduction. Nobody watches here.
        uint64_t scene = 0;
        if (uint16_t(step) >= beforeRace && uint16_t(step) < inRace && run_guest_callback(base_ + animation, 0, 0, 0, scene) &&
            uint32_t(scene) && uint32_t(scene) != watched_ && call(finishAnimation, uint32_t(scene))) {
            watched_ = uint32_t(scene);
            std::fprintf(stderr, "[armgt-server] introduction %u finished\n", watched_);
        }
        if (uint16_t(step) == step_) return;
        step_ = uint16_t(step);
        std::fprintf(stderr, "[armgt-server] step %u\n", step_);
        put("step", std::to_string(step_) + "\n");
    }
    bool call(Address function, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
        uint64_t ignored;
        return run_guest_callback(base_ + function, a, b, c, ignored);
    }
    bool save(Address setup) {
        alignas(16) Text text;
        if (!call(writeJson, Address(&text), setup) || text.view().size() < 3) return false;
        put("setup.json", text.view());
        return true;  // GT7's copy of the text is small and rare. Leave it.
    }
    void prepare(Address setup, const std::string& changes) {
        alignas(16) Text text;
        if (!call(writeJson, Address(&text), setup)) return;
        std::string json(text.view()), before = json;
        if (json.find("\"LanRoom\"") == json.npos) return;
        for (size_t at = 0; at < changes.size();) {
            const auto end = std::min(changes.find('\n', at), changes.size());
            const std::string_view line(changes.data() + at, end - at);
            at = end + 1;
            const auto a = line.find(' '), b = a == line.npos ? a : line.find(' ', a + 1);
            if (b == line.npos) continue;
            if (!replace(json, line.substr(0, a), line.substr(a + 1, b - a - 1), line.substr(b + 1)))
                std::fprintf(stderr, "[armgt-server] this race has no %.*s\n", int(b), line.data());
        }
        if (json == before) return;
        const bool done = call(readJson, setup, Address(json.c_str()));
        std::fprintf(stderr, "[armgt-server] race setup %s\n", done ? "changed" : "failed");
    }
    std::string perform(const std::string& word) {
        struct Request { const char* word; Address function; Step step, other; };
        static constexpr Request requests[] = {{"practice", permit, beforePractice, beforePractice},
            {"qualifier", qualifier, inPractice, inPractice}, {"race", start, inPractice, inPractice},
            {"cancel", cancel, inQualifier, inRace}};
        for (const auto& request : requests) {
            if (word != request.word) continue;
            if (step_ != request.step && step_ != request.other) return "not-now";
            alignas(16) uint64_t answer[8]{};  // A shared request, or an error in its place.
            // GT7 waits for the room to handle a request. A thread marked as one of its scheduler's
            // leaves that to a task. Any other waits in a tight loop that keeps the room from it.
            uint64_t thread = 0;
            if (!run_guest_callback(base_ + schedulerThread, 0, 0, 0, thread)) return "failed";
            auto* marked = reinterpret_cast<uint8_t*>(thread + 0x18);
            if (!accessible(marked, 1, VM_PROT_READ | VM_PROT_WRITE)) return "failed";
            const auto before = std::exchange(*marked, uint8_t{1});
            const bool sent = call(request.function, Address(answer));
            *marked = before;
            if (!sent) return "failed";
            if (word == "practice") put("room", "practice");
            return "ok";
        }
        return "unknown";
    }

    std::string folder_, command_;
    Address base_;
    uint16_t step_ = 0xffff;
    uint32_t watched_ = 0;
    std::chrono::steady_clock::time_point next_{};
    std::atomic<bool> waiting_{false}, opened_{false}, known_{false};
    // Only GT7's script thread uses these.
    bool busy_ = false;
    Address last_ = 0;
    std::chrono::steady_clock::time_point checked_{};
};
// Runs a waiting command. A guest thread that has no part in the room calls it.
inline void (*poll)() = nullptr;
}  // namespace armgt::aot::server
