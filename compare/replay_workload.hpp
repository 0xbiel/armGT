#pragma once

#import <Foundation/Foundation.h>

#include "armgt/protocol.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

namespace armgt::compare {
namespace fs = std::filesystem;
using Bytes = std::vector<std::byte>;
using U64 = std::uint64_t;
using Word = std::uint32_t;
constexpr U64 MiB = 1u << 20;
constexpr U64 AddressLimit = U64{1} << 40;
constexpr Word MaxQueues = 7 * 8;

inline void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Read a private snapshot. A command stream cannot change under a running decoder.
inline Bytes ReadFile(const fs::path& path, U64 limit) {
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    struct stat status{};
    Require(file.fd >= 0 && !::fstat(file.fd, &status) && S_ISREG(status.st_mode) &&
                status.st_size >= 0 && U64(status.st_size) <= limit,
            "Missing, invalid or oversized workload file");
    Bytes bytes(status.st_size);
    for (std::size_t offset = 0; offset < bytes.size();) {
        const auto count = ::read(file.fd, bytes.data() + offset, bytes.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        Require(count > 0, "Short read of workload file");
        offset += count;
    }
    return bytes;
}

inline id ParseJSON(const void* data, std::size_t size) {
    NSData* input = [NSData dataWithBytes:data length:size];
    id root = [NSJSONSerialization JSONObjectWithData:input options:0 error:nil];
    Require(root != nil, "Invalid JSON");
    return root;
}

inline NSDictionary* Object(id candidate) {
    Require([candidate isKindOfClass:NSDictionary.class], "Expected JSON object");
    return candidate;
}

inline NSArray* Array(id candidate, U64 maxCount) {
    Require([candidate isKindOfClass:NSArray.class] && [candidate count] <= maxCount, "Invalid array");
    return candidate;
}

inline NSString* String(id candidate) {
    Require([candidate isKindOfClass:NSString.class], "Expected JSON string");
    return candidate;
}

inline std::string Name(id candidate) {
    NSString* name = String(candidate);
    Require(name.length >= 1 && name.length <= 64 && [name canBeConvertedToEncoding:NSASCIIStringEncoding],
            "Invalid name length or encoding");
    std::string value(name.UTF8String, name.length);
    Require(value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
                == std::string::npos, "Invalid name");
    return value;
}

inline U64 Number(id candidate) {
    Require([candidate isKindOfClass:NSNumber.class] &&
                CFGetTypeID((__bridge CFTypeRef)candidate) == CFNumberGetTypeID() &&
                !CFNumberIsFloatType((__bridge CFNumberRef)candidate) && [candidate longLongValue] >= 0,
            "Expected unsigned integer");
    return [candidate unsignedLongLongValue];
}

struct Range {
    U64 address, size;
    U64 end() const { return address + size; }
};

struct Step {
    enum class Kind { Write, Gfx, Asc, Done, Sync } kind;
    U64 address = 0, offset = 0, size = 0, ccbOffset = 0, ccbSize = 0;
    Word queue = 0;
    std::string category;
};

struct Output {
    std::string name;
    U64 address, size;
};

struct Workload {
    bool complete;
    std::string origin;
    NSArray* issues;
    Bytes data;
    std::vector<Range> regions;
    std::vector<Step> steps;
    std::vector<Output> outputs;
    std::array<Word, MaxQueues> ringWords{};
    U64 scratchAddress = 0, scratchBytes = 0;

    // Binary search over the merged coverage, while preserving distinct physical
    // ranges in regions for every MapRegion call.
    void Parse(NSDictionary* root) {
        Require(Number(root[@"version"]) == 1, "Unsupported workload version");
        Name(root[@"name"]);
        origin = Name(root[@"origin"]);
        Require(origin == "synthetic" || origin == "captured" || origin == "derived", "Unknown origin");
        id flag = root[@"complete"];
        Require(flag && CFGetTypeID((__bridge CFTypeRef)flag) == CFBooleanGetTypeID(), "Missing boolean complete");
        complete = [flag boolValue];
        issues = Array(root[@"issues"], 65536);
        for (id issue in issues) String(issue);

        U64 mapped = 0;
        for (id entry in Array(root[@"regions"], 4096)) {
            auto* region = Object(entry);
            const Range range{Number(region[@"address"]), Number(region[@"size"])};
            Require(range.address < AddressLimit && range.size && range.size <= AddressLimit - range.address &&
                        !((range.address | range.size) & kPs4PageMask), "Invalid region alignment or bounds");
            Require(range.size <= 512 * MiB - mapped, "Guest memory exceeds workload budget");
            mapped += range.size;
            regions.push_back(range);
        }
        std::ranges::sort(regions, {}, &Range::address);
        std::vector<Range> spans;
        for (auto region : regions) {
            Require(spans.empty() || region.address >= spans.back().end(), "Overlapping regions");
            if (!spans.empty() && spans.back().end() == region.address) spans.back().size += region.size;
            else spans.push_back(region);
        }
        auto checkGuest = [&](U64 address, U64 size) {
            const auto next = std::ranges::upper_bound(spans, address, {}, &Range::address);
            Require(next != spans.begin() && address < next[-1].end() && size && size <= next[-1].end() - address,
                    "Unmapped guest range");
        };
        auto checkBlob = [&](U64 offset, U64 size) {
            Require(offset < data.size() && size && size <= data.size() - offset, "Invalid data range");
        };
        for (id entry in Array(root[@"steps"], 65536)) {
            auto* object = Object(entry);
            const auto op = Name(object[@"op"]);
            Step step{};
            if (op == "sync") step.kind = Step::Kind::Sync;
            else if (op == "done") step.kind = Step::Kind::Done;
            else {
                step.offset = Number(object[@"offset"]);
                step.size = Number(object[@"size"]);
                checkBlob(step.offset, step.size);
                if (object[@"address"] || op == "write") {
                    step.address = Number(object[@"address"]);
                    checkGuest(step.address, step.size);
                }
                if (op == "write") step.kind = Step::Kind::Write;
                else {
                    Require(!((step.address | step.size) % sizeof(Word)), "Misaligned PM4 address or size");
                    if (object[@"category"]) step.category = Name(object[@"category"]);
                    if (op == "gfx") {
                        step.kind = Step::Kind::Gfx;
                        if (object[@"ccb_offset"] || object[@"ccb_size"]) {
                            step.ccbOffset = Number(object[@"ccb_offset"]);
                            step.ccbSize = Number(object[@"ccb_size"]);
                            checkBlob(step.ccbOffset, step.ccbSize);
                            Require(!(step.ccbSize % sizeof(Word)), "Misaligned CCB size");
                        }
                    } else {
                        Require(op == "asc", "Unknown step operation");
                        step.kind = Step::Kind::Asc;
                        const auto queue = Number(object[@"queue"]);
                        Require(queue > 0 && queue <= MaxQueues && step.size <= 4 * MiB,
                                "Invalid ASC queue or submission size");
                        step.queue = Word(queue);
                        auto& words = ringWords[queue - 1];
                        words = std::max(words, Word(step.size / sizeof(Word)));
                    }
                }
            }
            steps.push_back(std::move(step));
        }
        U64 total = 0;
        for (id entry in Array(root[@"outputs"], 64)) {
            auto* object = Object(entry);
            Output output{Name(object[@"name"]), Number(object[@"address"]), Number(object[@"size"])};
            checkGuest(output.address, output.size);
            Require(output.size <= 64 * MiB - total, "Output exceeds workload budget");
            total += output.size;
            Require(std::ranges::none_of(outputs, [&](const auto& other) {
                return !::strcasecmp(other.name.c_str(), output.name.c_str());
            }), "Duplicate output name");
            const auto kind = Name(object[@"kind"]);
            Require(kind == "color" || kind == "depth" || kind == "buffer" || kind == "compute" ||
                        kind == "texture", "Invalid output kind");
            const auto format = Name(object[@"format"]);
            if (format != "bytes") {
                const U64 pixel = format == "rgba32f" ? 16 : format == "rgba16f" ? 8 :
                    format == "rgba8" || format == "bgra8" || format == "r32f" || format == "r32u" ? 4 :
                    format == "r16f" || format == "r16u" ? 2 : 0;
                const auto width = Number(object[@"width"]), height = Number(object[@"height"]);
                const auto depth = object[@"depth"] ? Number(object[@"depth"]) : 1;
                Require(pixel && width && height && depth && width <= output.size / pixel,
                        "Invalid typed output format or dimensions");
                const auto stride = object[@"row_bytes"] ? Number(object[@"row_bytes"]) : width * pixel;
                Require(stride >= width * pixel && stride <= output.size / height / depth &&
                            stride * height * depth == output.size, "Invalid image size or stride");
            }
            outputs.push_back(std::move(output));
        }
        Require(!steps.empty() && !outputs.empty(), "Workload needs steps and outputs");

        // SubmitAsc consumes an explicit fragment. Queue registration still
        // needs a mapped ring and a read pointer, outside all observed ranges.
        if (const auto words = std::ranges::max(ringWords)) {
            scratchBytes = ((MaxQueues + words) * sizeof(Word) + kPs4PageMask) & ~kPs4PageMask;
            U64 end = AddressLimit;
            for (auto it = spans.rbegin(); it != spans.rend() && end - it->end() < scratchBytes; ++it)
                end = it->address;
            Require(end > scratchBytes, "No free guest space for ASC bookkeeping");
            scratchAddress = end - scratchBytes;
        }
    }

    explicit Workload(const fs::path& directory) {
        @autoreleasepool {
            const auto manifest = ReadFile(directory / "workload.json", 16 * MiB);
            auto* root = Object(ParseJSON(manifest.data(), manifest.size()));
            data = ReadFile(directory / "data.bin", 512 * MiB);
            Parse(root);
        }
    }
};
} // namespace armgt::compare
