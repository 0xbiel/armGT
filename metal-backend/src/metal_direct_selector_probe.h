#pragma once

#include "armgt/direct/buffer.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_graphics_pm4.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

namespace armgt::metal {

// Diagnostics only: this asynchronous observation cannot authorize a draw.
// Report aggregate selector classes, never addresses or individual vertex data.
inline std::array<unsigned, 4> SelectorClasses(std::span<const std::byte> bytes, unsigned stride,
                                                unsigned count, unsigned control) {
    std::array<unsigned, 4> bins{};
    const bool half = control == 0x20067fac;
    const unsigned width = half ? 8 : 16;
    if ((!half && control != 0x20077fac) || !count || stride < width ||
        std::uint64_t(count-1)*stride + width > bytes.size()) return bins;
    for (unsigned i=0; i<count; ++i) {
        const auto* row = bytes.data() + std::size_t(i)*stride;
        float value;
        if (half) {
            _Float16 y;
            std::memcpy(&y, row+2, 2);
            value = y;
        } else std::memcpy(&value, row+4, 4);
        ++bins[!(value > -1 && value < 3) ? 3 : value < 1 ? 0 : value < 2 ? 1 : 2];
    }
    return bins;
}

inline void ProbeDirectSelector(const GuestMemoryMap& map, const MetalGuestDraw& draw,
                                std::span<const std::uint32_t> fetch) {
    const auto& s = draw.state;
    const auto& vs = s.Program(MetalGuestGraphicsStage::Vs);
    if (s.primitive != 6 || draw.indices || draw.indirect_args_address || s.instances != 1 ||
        !draw.count || draw.count > 4096 || ((vs.Resources2() >> 1) & 31) < 4 ||
        fetch.size() != 15 || fetch[2] != 0xc0880308 || fetch[9] != 0xe00c2000 || fetch[10] != 0x80040c00) return;
    static std::atomic<unsigned> samples{};
    if (samples.fetch_add(1, std::memory_order_relaxed) >= 24) return;
    const auto table = (std::uint64_t(vs.UserData()[3]) << 32) | vs.UserData()[2];
    constexpr auto limit = 1ull << 40;
    if (!table || table > limit-48 || table%4) return;
    const auto mapping = map.MappingGeneration(), writes = map.RendererWriteSequence();
    std::array<std::uint32_t,4> desc{};
    bool gpu = false;
    if (!map.HasUniqueBacking({table+32,16}) || !map.ReadSubresource(table+32,desc.data(),16,&gpu) || gpu) return;
    const auto view = direct::DecodeBuffer(desc);
    if (!view || !view->stride || view->address >= limit || view->byte_length > limit-view->address) return;
    const auto offset = std::uint64_t(s.index_offset)*view->stride;
    const auto size = std::uint64_t(draw.count)*view->stride;
    std::array<unsigned,4> bins{};
    if (size <= (256u << 10) && offset+size <= view->byte_length && map.HasUniqueBacking({view->address+offset,size})) {
        std::vector<std::byte> snapshot(size);
        if (!map.ReadSubresource(view->address+offset,snapshot.data(),size,&gpu) || gpu) return;
        bins = SelectorClasses(snapshot,view->stride,draw.count,desc[3]);
    }
    if (mapping != map.MappingGeneration() || writes != map.RendererWriteSequence()) return;
    std::fprintf(stderr,"[armgt-direct-selector] format=%u/%u selectors=%x stride=%u rows=%u count=%u "
                 "small=%u one=%u two=%u outside=%u\n",(desc[3]>>15)&15,(desc[3]>>12)&7,desc[3]&4095,
                 view->stride,view->num_records,draw.count,bins[0],bins[1],bins[2],bins[3]);
}
} // namespace armgt::metal
