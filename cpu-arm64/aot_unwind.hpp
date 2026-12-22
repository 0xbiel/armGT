#pragma once
#include "aot_memory_access.hpp"
#include "aot_runtime_api.hpp"
#include "aot_services.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

// GT7 throws C++ exceptions for some of its own errors and catches them. The guest's unwinder
// asks the kernel where the module at an address keeps its unwind tables. Without an answer it
// reads an uninitialized structure and crashes the game.
namespace armgt::aot::unwind {
struct ModuleInfo {
    uint64_t size;
    char name[256];
    Address headerAddress, frameAddress;
    uint64_t frameSize;
    Address codeAddress;
    uint64_t codeSize;
};
static_assert(sizeof(ModuleInfo) == 304 && offsetof(ModuleInfo, headerAddress) == 264);

struct Table { Address low = 0, high = 0, header = 0, frames = 0, framesEnd = 0, code = 0, codeSize = 0; std::string name; };
inline std::vector<Table>& tables() { static std::vector<Table> value; return value; }

template <class T> inline T read(Address a) { T v; std::memcpy(&v, reinterpret_cast<const void*>(a), sizeof(v)); return v; }

// Recognize .eh_frame_hdr: version 1, a pc-relative frame pointer, a 32-bit count and a sorted
// table of header-relative pairs. Check that the pairs really name code and frame entries.
inline bool parse(Address at, Address end, const Segment& code, std::span<const Segment> parts, Table& out) {
    if (end - at < 20 || read<uint32_t>(at) != 0x3b031b01u) return false;
    const Address frames = at + 4 + int64_t(read<int32_t>(at + 4));
    const uint32_t count = read<uint32_t>(at + 8);
    const auto home = std::ranges::find_if(parts, [&](const Segment& s) { return frames >= s.start && frames < s.start + s.size; });
    if (home == parts.end() || !count || count > (end - at - 12) / 8) return false;
    int32_t previous = INT32_MIN;
    for (uint32_t i = 0; i < count; i += count > 64 ? count / 64 : 1) {
        const auto function = read<int32_t>(at + 12 + size_t{i} * 8), entry = read<int32_t>(at + 16 + size_t{i} * 8);
        const Address pc = at + int64_t(function), fde = at + int64_t(entry);
        if (function < previous || pc < code.start || pc >= code.start + code.size ||
            fde < frames || fde >= home->start + home->size) return false;
        previous = function;
    }
    out.header = at;
    out.frames = frames;
    out.framesEnd = frames < at && home->start <= at && at < home->start + home->size ? at : home->start + home->size;
    out.code = code.start;
    out.codeSize = code.size;
    return true;
}

inline void locate(std::span<const Module> modules, std::span<const Segment> segments) {
    for (const auto& module : modules) {
        std::vector<Segment> parts;
        for (const auto& s : segments) if (s.start >= module.base && s.start < module.end) parts.push_back(s);
        if (parts.empty()) continue;
        // The first segment holds code and read-only data. Find the table once, at startup.
        const auto& code = *std::ranges::min_element(parts, {}, &Segment::start);
        Table found{module.base, module.end};
        found.name = module.name;
        for (const auto& s : parts) {
            const auto* begin = reinterpret_cast<const char*>(s.start);
            for (size_t at = 0; !found.header && at + 20 <= s.size;) {
                const auto* hit = static_cast<const char*>(::memmem(begin + at, s.size - at, "\x01\x1b\x03\x3b", 4));
                if (!hit) break;
                at = size_t(hit - begin);
                if (at % 4 == 0) parse(s.start + at, s.start + s.size, code, parts, found);
                ++at;
            }
        }
        if (found.header) tables().push_back(std::move(found));
    }
}

inline const Table* find(Address pc) {
    for (const auto& t : tables()) if (pc >= t.low && pc < t.high) return &t;
    return nullptr;
}

// sceKernelGetModuleInfoForUnwind(address, flags, info)
inline bool moduleInfo(ServiceCall& call) {
    const auto pc = call.arg(0);
    auto* info = call.pointer<ModuleInfo>(2);
    constexpr int32_t invalid = int32_t(0x80020016), fault = int32_t(0x8002000e), missing = int32_t(0x80020003);
    if (uint32_t(call.arg(1)) >= 3) { call.status(invalid); return true; }
    if (!accessible(info, sizeof(*info), VM_PROT_READ | VM_PROT_WRITE)) { call.status(fault); return true; }
    if (info->size < sizeof(*info)) { call.status(invalid); return true; }
    const auto* table = find(pc);
    // The unwinder asks once per frame, so the first few throws leave a guest backtrace here.
    static std::atomic<uint32_t> lines{0};
    if (lines.load(std::memory_order_relaxed) < 200 && lines.fetch_add(1, std::memory_order_relaxed) < 200)
        std::fprintf(stderr, "[armgt-unwind] %s+%#llx\n", table ? table->name.c_str() : "?",
                     static_cast<unsigned long long>(table ? pc - table->low : pc));
    if (!table) { call.status(missing); return true; }
    ModuleInfo reply{};
    reply.size = sizeof(reply);
    std::snprintf(reply.name, sizeof(reply.name), "%s", table->name.c_str());
    reply.headerAddress = table->header;
    reply.frameAddress = table->frames;
    reply.frameSize = table->framesEnd - table->frames;
    reply.codeAddress = table->code;
    reply.codeSize = table->codeSize;
    std::memcpy(info, &reply, sizeof(reply));
    call.result(0);
    return true;
}
}  // namespace armgt::aot::unwind
