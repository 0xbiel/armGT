#pragma once
#include "aot_memory_access.hpp"
#include "aot_state.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armgt::aot::local_style {
// GT7 1.71 uploads a look (a car's style, a suit or a helmet) when its owner leaves GT Auto. The
// server's answer holds the look's new number. Without a server GT7 discards the look. This keeps the
// files of every failed upload, gives the look a local number and reports success.
//
// GT7 then moves the files to its own lasting cache. In every session it asks the server again whether
// its looks still exist and may be shown, and leaves them off the car without an answer. This answers
// for local ones. The cache deletes its oldest files when it is full, expecting to download them again.
// A look that lost its files gets them back with the answer.
constexpr Address finished = 0x159a340;
constexpr Address inspected = 0x3bcbb70;
constexpr Address construct = 0x206a80;
constexpr Address destroy = 0x2064e0;
constexpr size_t responseSize = 0x2b0;
constexpr size_t responseNumber = 0x100;
constexpr size_t callbackSlot = 0x30;
inline bool compatible(Address base) {
    auto match = [base](Address offset, const auto& bytes) {
        auto* p = reinterpret_cast<const void*>(base + offset);
        return accessible(p, sizeof(bytes) - 1, VM_PROT_READ) && !std::memcmp(p, bytes, sizeof(bytes) - 1);
    };
    return match(finished, "\x55\x48\x89\xe5\x41\x57\x41\x56\x53\x48\x81\xec\xd8\x02\x00\x00") &&
           match(finished + 0x6d, "\x48\x8b\x7b\x30\x48\x85\xff\x74\x45\x48\x8b\x07") &&
           match(construct, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x18") &&
           match(destroy, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x54\x53\x48\x8d\x05") &&
           match(inspected, "\x41\x8b\x00\x0f\xb6\x36\x48\x89\xca\x48\x83\xc7\x08\x89\xc1\xe9") &&
           match(0x3bcbcda, "\x49\x8b\x45\x08") && match(0x3bcbd0b, "\x49\x83\xc5\x10") &&
           match(0x3bcbd3a, "\x4d\x8b\x67\x08\x4d\x8b\x6f\x10") &&
           match(0x3b9c460, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x68") &&
           match(0x3b9c7f0, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x68") &&
           match(0x3b9c930, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec\x68") &&
           match(0x2e1bf70, "\x48\x8b\x87\x00\x01\x00\x00\xc3") &&
           match(0x3a4ed43, "\x49\x8b\xbc\x24\x00\x01\x00\x00\x48\x8b\x73\x48\x48\x8b\x53\x50");
}

// A look's number has 40 bits. The bits above hold its kind. Local numbers use the upper half, far
// beyond the server's.
constexpr uint64_t firstNumber = 1ull << 39, lastNumber = (1ull << 40) - 1;

// A file by its name on the server, its type in GT7 and its name here.
struct Part {
    std::string_view server;
    uint32_t type;
    const char* name;
};

// A kind of look: the functions that receive an upload's answer and that move files to the cache; its
// place in the look's number, its folder in the cache and its files, the description first. The pictures for menus stay out, because GT7 can't draw them here yet. Menus
// then show the original look.
struct Kind {
    Address uploaded, remember;
    uint64_t number;
    const char* folder;
    std::initializer_list<Part> parts;
};
inline const Kind kinds[]{
    {0x3a4ec00, 0x3b9c460, 10, "style",
     {{"edit.json", 0, "style_0.json"}, {"layout.json", 10, "style_edit_9.json"}, {"4k.dat", 4, "4k_4.dat"},
      {"4k_race.dat", 5, "4k_r.dat"}, {"2k.dat", 6, "2k_5.dat"}, {"1k.dat", 7, "1k_6.dat"},
      {"256.dat", 8, "256_7.dat"}, {"128.dat", 9, "128_8.dat"}, {"forehead.dat", 11, "odeko.dat"}}},
    {0x3a4ddd0, 0x3b9c7f0, 11, "helmetLiverySet",
     {{"livery_set.json", 0, "set_0.json"}, {"edit.json", 5, "livery_edit_5.json"}, {"2k.dat", 3, "2k_3.dat"},
      {"1k.dat", 4, "1k_4.dat"}, {"forehead.dat", 6, "odeko.dat"}}},
    {0x3a4d9b0, 0x3b9c930, 12, "suitLiverySet",
     {{"livery_set.json", 0, "set_0.json"}, {"edit.json", 5, "livery_edit_5.json"}, {"2k.dat", 3, "2k_3.dat"},
      {"1k.dat", 4, "1k_4.dat"}}},
};

struct Look {
    const Kind* kind;
    uint64_t number;  // without its kind
    uint64_t full() const { return kind->number << 47 | number; }
};

// The strings in GT7's lists of files. It keeps short ones inside.
struct GuestText { Address reserved; char text[16]; uint64_t length, capacity; };
struct GuestPart { uint32_t type, unused; GuestText path; };
static_assert(sizeof(GuestPart) == 0x30);

struct Upload {
    std::string name, path;
};

class Store {
public:
    // The folder that holds the guest's download0 and temp0.
    explicit Store(std::filesystem::path data) : data_(std::move(data)) {
        for (const auto& kind : kinds) {
            std::error_code error;
            for (const auto& entry : std::filesystem::directory_iterator(folder(kind), error)) {
                const auto name = entry.path().filename().string();
                uint64_t number = 0;
                const auto end = name.data() + name.size();
                if (std::from_chars(name.data(), end, number).ptr == end && number >= firstNumber &&
                    number <= lastNumber && std::to_string(number) == name) add({&kind, number});
            }
        }
    }

    std::filesystem::path folder(const Kind& kind) const { return data_ / "download0/armgt-looks" / kind.folder; }

    size_t size() const { return looks_.size(); }
    std::optional<Look> find(uint64_t full) {
        std::lock_guard lock(mutex_);
        const auto look = std::ranges::find(looks_, full, &Look::full);
        return look == looks_.end() ? std::nullopt : std::optional(*look);
    }

    // Keep an upload's files and return its look, or nothing if one is missing.
    std::optional<Look> keep(const Kind& kind, std::span<const Upload> files) {
        std::lock_guard lock(mutex_);
        const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch()).count();
        const auto number = std::max(last_ + 1, firstNumber + uint64_t(now));
        if (number > lastNumber) return std::nullopt;
        std::error_code error;
        const auto incoming = folder(kind) / ("new-" + std::to_string(number));
        std::filesystem::create_directories(incoming, error);
        bool described = false;
        for (const auto& file : files) {
            const auto part = std::ranges::find(kind.parts, file.name, &Part::server);
            if (error || part == kind.parts.end()) continue;
            std::filesystem::copy_file(host(file.path), incoming / part->name, error);
            described |= part == kind.parts.begin();
        }
        if (!error && described) std::filesystem::rename(incoming, folder(kind) / std::to_string(number), error);
        if (error || !described) {
            std::filesystem::remove_all(incoming, error);
            return std::nullopt;
        }
        add({&kind, number});
        return looks_.back();
    }

    // Whether GT7's cache still has a look.
    bool cached(const Look& look) const {
        std::error_code error;
        return std::filesystem::exists(data_ / "download0/APP_DATA" / look.kind->folder / std::to_string(look.full()) /
                                       look.kind->parts.begin()->name, error);
    }

    // Give GT7 a copy of a look's files. Call is bool(Address function, uint64_t a, uint64_t b, uint64_t c).
    template <class Call>
    void remember(const Look& look, Address base, const Call& call) const {
        const auto name = "armgt-looks/" + std::to_string(look.full());
        const auto place = data_ / "temp0" / name;
        std::error_code error;
        std::filesystem::create_directories(place, error);
        std::vector<std::string> paths;
        std::vector<GuestPart> parts;
        paths.reserve(look.kind->parts.size());
        for (const auto& part : look.kind->parts) {
            if (!std::filesystem::copy_file(folder(*look.kind) / std::to_string(look.number) / part.name, place / part.name,
                                            std::filesystem::copy_options::overwrite_existing, error)) continue;
            const auto& path = paths.emplace_back("/APP_CACHE/" + name + "/" + part.name);
            GuestPart next{part.type, 0, {0, {}, path.size(), path.size()}};
            const auto text = Address(path.data());
            std::memcpy(next.path.text, &text, sizeof(text));
            parts.push_back(next);
        }
        if (!parts.empty())
            call(base + look.kind->remember, look.full(), Address(parts.data()), Address(parts.data() + parts.size()));
    }

    // The place of a guest file on this Mac.
    std::filesystem::path host(const std::string& guest) const {
        const auto path = std::filesystem::path(guest).lexically_normal().generic_string();
        for (const auto& [prefix, place] : {std::pair{"/APP_CACHE/", "temp0/"}, {"/APP_DATA/", "download0/APP_DATA/"}})
            if (path.starts_with(prefix)) return data_ / (place + path.substr(std::strlen(prefix)));
        return {};
    }

private:
    void add(const Look& look) {
        looks_.push_back(look);
        last_ = std::max(last_, look.number);
    }

    std::filesystem::path data_;
    std::mutex mutex_;
    std::vector<Look> looks_;
    uint64_t last_ = 0;
};

// The finished request still holds the files that it was to send.
struct GuestFile { GuestText path; uint64_t unused[5]; Address name; };
static_assert(sizeof(GuestFile) == 0x58);
constexpr size_t requestSlot = 0x40, bodySlot = 0xa0, filesSlot = 0x398;

inline std::vector<Upload> uploads(Address self) {
    const auto load = [](Address from, auto& to) {
        if (!accessible(reinterpret_cast<const void*>(from), sizeof(to), VM_PROT_READ)) return false;
        std::memcpy(&to, reinterpret_cast<const void*>(from), sizeof(to));
        return true;
    };
    Address request = 0, body = 0, range[2]{};
    if (!load(self + requestSlot, request) || !load(request + bodySlot, body) || !load(body + filesSlot, range)) return {};
    const auto size = range[1] - range[0];
    if (size % sizeof(GuestFile) || size > 64 * sizeof(GuestFile)) return {};
    std::vector<Upload> result;
    for (Address at = range[0]; at < range[1]; at += sizeof(GuestFile)) {
        GuestFile file;
        if (!load(at, file)) return {};
        if (!file.path.length) continue;
        auto text = Address(file.path.text);
        if (file.path.capacity >= 16) std::memcpy(&text, file.path.text, sizeof(text));
        if (file.path.length > 1024 || !accessible(reinterpret_cast<const void*>(text), file.path.length, VM_PROT_READ) ||
            !accessible(reinterpret_cast<const void*>(file.name), 32, VM_PROT_READ)) return {};
        const auto* name = reinterpret_cast<const char*>(file.name);
        result.push_back({std::string(name, strnlen(name, 32)),
                          std::string(reinterpret_cast<const char*>(text), file.path.length)});
    }
    return result;
}

// Call is bool(Address function, uint64_t a, uint64_t b, uint64_t c). The callback's last two
// arguments travel in the state's registers.
template <class Call>
bool succeed(ThreadState& s, Address base, Store& store, const Call& call) {
    const auto self = s.gpr[DI];
    const auto* ok = reinterpret_cast<const uint8_t*>(s.gpr[SI]);
    const auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    if (!accessible(ok, 1, VM_PROT_READ) || *ok || !accessible(ret, sizeof(*ret), VM_PROT_READ) ||
        !accessible(reinterpret_cast<const void*>(self + callbackSlot), sizeof(Address), VM_PROT_READ)) return false;
    const auto callback = *reinterpret_cast<const Address*>(self + callbackSlot);
    if (!accessible(reinterpret_cast<const void*>(callback), sizeof(Address), VM_PROT_READ)) return false;
    const auto run = *reinterpret_cast<const Address*>(callback) + 2 * sizeof(Address);
    if (!accessible(reinterpret_cast<const void*>(run), sizeof(Address), VM_PROT_READ)) return false;
    const auto receiver = *reinterpret_cast<const Address*>(run) - base;
    const auto kind = std::ranges::find(kinds, receiver, &Kind::uploaded);
    if (kind == std::end(kinds)) return false;
    const auto look = store.keep(*kind, uploads(self));
    if (!look) return false;
    store.remember(*look, base, call);
    const auto number = look->full();

    alignas(32) uint8_t response[responseSize]{};
    if (!call(base + construct, Address(response), 0, 0)) return false;
    std::memcpy(response + responseNumber, &number, sizeof(number));
    const uint8_t success = 1;
    const int64_t status = 0;
    const int32_t error = 0;
    s.gpr[CX] = Address(response);
    s.gpr[R8] = Address(&error);
    call(*reinterpret_cast<const Address*>(run), callback, Address(&success), Address(&status));
    call(base + destroy, Address(response), 0, 0);
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    return true;
}

// The server's answer about one look.
struct Verdict { uint8_t exists, hidden, unused[6]; uint64_t number; };
static_assert(sizeof(Verdict) == 16);
struct GuestList { Address reserved, begin, end, capacity; };

// GT7 asked about several looks at once and got no answer. Say that the local ones exist and aren't
// hidden, and leave the others without an answer. Call is as in succeed().
template <class Call>
bool approve(ThreadState& s, Address base, Store& store, const Call& call) {
    const auto self = s.gpr[DI], status = s.gpr[DX], handler = s.pc;
    const auto* ok = reinterpret_cast<const uint8_t*>(s.gpr[SI]);
    const auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    auto* asked = reinterpret_cast<GuestList*>(self + 8);
    if (!accessible(ok, 1, VM_PROT_READ) || *ok || !accessible(ret, sizeof(*ret), VM_PROT_READ) ||
        !accessible(asked, sizeof(*asked), VM_PROT_READ | VM_PROT_WRITE)) return false;
    const auto size = asked->end - asked->begin;
    if (!size || size % 8 || size > 65536 || !accessible(reinterpret_cast<const void*>(asked->begin), size, VM_PROT_READ))
        return false;
    std::vector<Verdict> verdicts;
    std::vector<uint64_t> others;
    for (const auto number : std::span(reinterpret_cast<const uint64_t*>(asked->begin), size / 8)) {
        if (const auto look = store.find(number)) {
            if (!store.cached(*look)) store.remember(*look, base, call);
            verdicts.push_back({1, 0, {}, number});
        } else others.push_back(number);
    }
    if (verdicts.empty()) return false;

    const auto failure = s.gpr[CX], reason = s.gpr[R8];
    const GuestList answer{0, Address(verdicts.data()), Address(verdicts.data() + verdicts.size()),
                           Address(verdicts.data() + verdicts.size())};
    const uint8_t yes = 1;
    const int32_t none = 0;
    s.gpr[CX] = Address(&answer);
    s.gpr[R8] = Address(&none);
    call(handler, self, Address(&yes), status);
    if (!others.empty()) {
        const auto all = *asked;
        asked->begin = Address(others.data());
        asked->end = Address(others.data() + others.size());
        s.gpr[CX] = failure;
        s.gpr[R8] = reason;
        call(handler, self, Address(ok), status);
        *asked = all;
    }
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    return true;
}
}
