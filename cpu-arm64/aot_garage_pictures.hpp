#pragma once
#include "aot_memory_access.hpp"
#include "aot_state.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "stb_image.h"
#pragma clang diagnostic pop
#include "aot_image_encode.hpp"

namespace armgt::aot::garage_pictures {
// GT7 1.71 shows factory pictures for the cars in the garage: its menus ask for a picture by model and
// color. When a car leaves GT Auto, GT7 photographs it for the upload of its style. This keeps the photo
// for the garage and gives it to the menus instead.
constexpr Address picture = 0xc3b050;     // text GetCarThumbnail73(model, color)
constexpr Address changed = 0x1f2e00;     // void PushGarageThumbnailRenderTask(system, car in the garage)
constexpr Address photograph = 0x1f2e50;  // StartRenderSequence: a photo is about to be taken
constexpr Address text = 0x2e150;         // makes a string from characters
inline bool compatible(Address base) {
    const auto match = [base](Address offset, const auto& bytes) {
        const auto* p = reinterpret_cast<const void*>(base + offset);
        return accessible(p, sizeof(bytes) - 1, VM_PROT_READ) && !std::memcmp(p, bytes, sizeof(bytes) - 1);
    };
    return match(picture, "\x48\x8b\x4e\x08\x48\x8b\x06\x8b\x30\x8b\x11\xe9\x70\xa0\x8b\x00") &&
           match(changed, "\x48\x8b\x46\x08\x48\x8b\x3e\x8b\x30\xe9\xd2\x81\x88\x03") &&
           match(photograph, "\x55\x48\x89\xe5\x53\x50\x48\x8b\x4e\x10\x48\x8b\x46\x08") &&
           match(text, "\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x83\xec");
}

constexpr uint16_t noCar = 0xffff;

// Reduce a photo to a third. Colors count by their opacity, or the car would get a dark edge.
inline std::vector<uint8_t> shrink(const uint8_t* from, int width, int height) {
    const int w = width / 3, h = height / 3;
    std::vector<uint8_t> to(size_t(w) * h * 4);
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        unsigned sum[4]{};
        for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) {
            const auto* p = from + (size_t(y * 3 + j) * width + x * 3 + i) * 4;
            for (int c = 0; c < 3; ++c) sum[c] += p[c] * p[3];
            sum[3] += p[3];
        }
        auto* out = &to[(size_t(y) * w + x) * 4];
        for (int c = 0; c < 3; ++c) out[c] = sum[3] ? uint8_t((sum[c] + sum[3] / 2) / sum[3]) : 0;
        out[3] = uint8_t((sum[3] + 4) / 9);
    }
    return to;
}

// One picture per car in the garage: CAR-VERSION.png, and CAR.model with the model that it belongs to.
// GT7 keeps loaded pictures by name, so every new one gets another version.
class Album {
public:
    explicit Album(std::filesystem::path data) : folder_(std::move(data) / "download0/APP_DATA/armgt-garage") {
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(folder_, error)) {
            const auto name = entry.path().stem().string();
            unsigned car = noCar;
            uint64_t version = 0;
            const auto* end = name.data() + name.size();
            const auto first = std::from_chars(name.data(), end, car);
            if (first.ec != std::errc{} || car >= noCar) continue;
            if (entry.path().extension() == ".model" && first.ptr == end) {
                uint32_t model = 0;
                if (std::ifstream(entry.path()) >> model) photos_[uint16_t(car)].model = model;
            } else if (entry.path().extension() == ".png" && first.ptr != end && *first.ptr == '-' &&
                       std::from_chars(first.ptr + 1, end, version).ptr == end && version) {
                auto& photo = photos_[uint16_t(car)];
                photo.version = std::max(photo.version, version);
            }
        }
        std::erase_if(photos_, [](const auto& photo) { return !photo.second.version; });
        count_ = photos_.size();
    }

    bool empty() const { return !count_.load(std::memory_order_relaxed); }

    // Keep a photo that GT7 saved.
    bool keep(uint16_t car, const std::filesystem::path& source) {
        if (car == noCar) return false;
        std::ifstream file(source, std::ios::binary);
        const std::vector<char> png(std::istreambuf_iterator<char>(file), {});
        int width = 0, height = 0, channels = 0;
        const std::unique_ptr<uint8_t, void (*)(void*)> pixels(
            png.empty() || png.size() > size_t(INT_MAX) ? nullptr :
            stbi_load_from_memory(reinterpret_cast<const uint8_t*>(png.data()), int(png.size()), &width, &height, &channels, 4),
            [](void* p) { stbi_image_free(p); });
        if (!pixels || width < 300 || height < 150) return false;
        const auto small = shrink(pixels.get(), width, height);
        // A photo without a car in it would only hide the factory picture.
        size_t visible = 0;
        for (size_t i = 0; i < small.size(); i += 4) visible += small[i + 3] > 128 && (small[i] | small[i + 1] | small[i + 2]) > 8;
        if (visible < small.size() / 4 / 50) return false;
        std::lock_guard lock(mutex_);
        auto old = photos_.find(car);
        const auto now = uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
                                      std::chrono::system_clock::now().time_since_epoch()).count());
        const auto version = std::max(now, old == photos_.end() ? 1 : old->second.version + 1);
        const auto path = folder_ / name(car, version);
        std::error_code error;
        std::filesystem::create_directories(folder_, error);
        {
            std::ofstream out(path, std::ios::binary);
            stbi_write_png_to_func([](void* to, void* data, int size) {
                static_cast<std::ofstream*>(to)->write(static_cast<const char*>(data), size);
            }, &out, width / 3, height / 3, 4, small.data(), width / 3 * 4);
            out.close();
            if (!out) {
                std::filesystem::remove(path, error);
                return false;
            }
        }
        std::filesystem::remove(folder_ / (std::to_string(car) + ".model"), error);
        if (old != photos_.end()) std::filesystem::remove(folder_ / name(car, old->second.version), error);
        photos_[car] = {version, 0};
        count_ = photos_.size();
        return true;
    }

    // The guest's path of a car's picture. The first model that asks for it owns it: when GT7 gives the
    // number of a sold car to another model, that one must not get the old picture.
    std::optional<std::string> find(uint16_t car, uint32_t model) {
        std::lock_guard lock(mutex_);
        const auto photo = photos_.find(car);
        if (photo == photos_.end()) return std::nullopt;
        if (!photo->second.model) {
            photo->second.model = model;
            std::ofstream(folder_ / (std::to_string(car) + ".model")) << model << '\n';
        }
        if (photo->second.model != model) return std::nullopt;
        return "/APP_DATA/armgt-garage/" + name(car, photo->second.version);
    }

private:
    struct Photo { uint64_t version = 0; uint32_t model = 0; };
    static std::string name(uint16_t car, uint64_t version) {
        return std::to_string(car) + "-" + std::to_string(version) + ".png";
    }

    std::filesystem::path folder_;
    std::mutex mutex_;
    std::map<uint16_t, Photo> photos_;
    std::atomic<size_t> count_{0};
};

// Copies of guest memory. Most values that the search follows are not pointers, and memory that macOS
// calls readable can still fault. The kernel copies it, and only from where GT7 keeps its script data.
class Peek {
public:
    static constexpr Address scripts = 0xe000000000, scriptsEnd = 0xf000000000;
    explicit Peek(Address first = scripts, Address last = scriptsEnd) : first_(first), last_(last) {}

    bool read(Address at, void* to, size_t size) {
        if (at & 7 || at < first_ || at >= last_ || size > last_ - at) return false;
        auto* out = static_cast<uint8_t*>(to);
        while (size) {
            const auto page = at / bytes;
            auto known = pages_.find(page);
            if (known == pages_.end()) {
                if (pages_.size() >= 2048) return false;
                auto copy = std::make_unique<uint8_t[]>(bytes);
                mach_vm_size_t copied = 0;
                if (mach_vm_read_overwrite(mach_task_self(), page * bytes, bytes, mach_vm_address_t(copy.get()), &copied) != KERN_SUCCESS ||
                    copied != bytes) copy.reset();
                known = pages_.emplace(page, std::move(copy)).first;
            }
            if (!known->second) return false;
            const size_t offset = at % bytes, part = std::min<size_t>(size, bytes - offset);
            std::memcpy(out, known->second.get() + offset, part);
            at += part;
            out += part;
            size -= part;
        }
        return true;
    }

private:
    static constexpr size_t bytes = 16384;
    Address first_, last_;
    std::unordered_map<Address, std::unique_ptr<uint8_t[]>> pages_;
};

// The menu only passes a model and a color, but its script holds the row's car: a record with the
// number in the garage at +8 and the model at +12. Look for the nearest one from the script's stack.
// Shops have none, so they keep the factory pictures.
inline uint16_t owner(Address argument, uint32_t model, Peek memory = Peek()) {
    constexpr size_t fields = 48, limit = 40000;
    const auto car = [&](Address record) {
        uint64_t value;
        return memory.read(record + 8, &value, sizeof(value)) && value >> 32 == model && uint32_t(value) < noCar ?
            uint16_t(value) : noCar;
    };
    std::vector<Address> level;
    std::unordered_set<Address> seen;
    for (int slot = -96; slot < 64; ++slot) {
        Address value;
        if (memory.read((argument & ~Address(7)) + slot * 8, &value, sizeof(value)) && seen.insert(value).second)
            level.push_back(value);
    }
    size_t visited = 0;
    for (int depth = 0; depth <= 3; ++depth) {
        for (const auto object : level) if (const auto found = car(object); found != noCar) return found;
        if (depth == 3) break;
        std::vector<Address> next;
        for (const auto object : level) {
            Address values[fields];
            if (!memory.read(object, values, sizeof(values))) continue;
            for (const auto value : values) {
                if (value & 7 || value < 0x10000 || !seen.insert(value).second) continue;
                next.push_back(value);
                if (++visited > limit) return noCar;
            }
        }
        level = std::move(next);
    }
    return noCar;
}

// Answer a menu with the picture of its car. Call is bool(Address function, uint64_t a, uint64_t b).
template <class Call>
bool answer(ThreadState& s, Address base, Album& album, const Call& call, Peek memory = Peek()) {
    if (album.empty()) return false;
    const auto result = s.gpr[DI];
    const auto* arguments = reinterpret_cast<const Address*>(s.gpr[SI]);
    const auto* ret = reinterpret_cast<const Address*>(s.gpr[SP]);
    if (!accessible(arguments, 16, VM_PROT_READ) || !accessible(ret, sizeof(*ret), VM_PROT_READ) ||
        !accessible(reinterpret_cast<const void*>(arguments[0]), 4, VM_PROT_READ)) return false;
    const auto model = *reinterpret_cast<const uint32_t*>(arguments[0]);
    const auto car = owner(arguments[0], model, std::move(memory));
    const auto path = car == noCar ? std::nullopt : album.find(car, model);
    if (!path || !call(base + text, result, Address(path->c_str()))) return false;
    s.gpr[AX] = result;
    s.pc = *ret;
    s.gpr[SP] += sizeof(Address);
    return true;
}

// The car that GT7 is about to photograph, and until when the renderer must not leave anything out.
inline std::atomic<uint16_t> changedCar{noCar};
inline std::atomic<int64_t> photoUntil{0};
inline int64_t now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void startPhoto() { photoUntil.store(now() + 6000, std::memory_order_relaxed); }
inline bool takingPhoto() { return now() < photoUntil.load(std::memory_order_relaxed); }
} // namespace armgt::aot::garage_pictures
