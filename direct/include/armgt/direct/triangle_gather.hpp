#pragma once
// armGT Direct binding contract. Bind the *same* VS buffer and
// offset as the verified fetch. Bind the complete submitted index buffer
// from byte zero. With a linear draw, supply a dummy read-only index binding.
#include <armgt/direct/triangle_link.hpp>
#include <algorithm>
#include <bit>
#include <limits>
#include <optional>
#include <span>
#include <cstring>

namespace armgt::direct::triangle {
using Size=std::uint64_t;
struct VerifiedVertex {
    U table_sgpr{},table_dword{},control{},stride{};
    Size offset{},length{},buffer_size{};
    bool matching_address{}, readonly_unswizzled{}, valid_descriptor{};
};
struct SubmittedDraw {
    U count{},index_size{},first_vertex{};
    I base_vertex{};
    Size index_offset{};
    std::span<const std::byte> index_snapshot{};
    // Direct triangle list excludes restart, patch, strip, rewritten geometry
    // and indirect arguments. first_instance is Metal baseInstance.
    bool direct_triangle_list{}, one_instance{}, original_indices{}, immutable_indices{};
    U first_instance{};
};
[[nodiscard]] inline std::optional<U> VertexIndex(const Params& p,
        std::span<const std::byte> bytes,U i) {
    if(i>=p.elements || p.first>UINT32_MAX-i)return {};
    const U element=p.first+i;
    if(!p.index_size)return element<p.vertex_count?std::optional(element):std::nullopt;
    if((p.index_size!=2 && p.index_size!=4) || element>=bytes.size()/p.index_size)return {};
    U word{};
    static_assert(std::endian::native==std::endian::little);
    std::memcpy(&word,bytes.data()+Size(element)*p.index_size,p.index_size);
    const auto adjusted=std::int64_t(word)+p.base_vertex;
    if(adjusted<0 || adjusted>=p.vertex_count)return {};
    return static_cast<U>(adjusted);
}

// For a production cache, a min/max proof tied to this exact immutable
// index snapshot and range can replace the scan. GPU-mutating buffers must
// fall back without trying to read them from the CPU.
[[nodiscard]] inline std::optional<Params> Prepare(const Link& link,const VerifiedVertex& v,
                                                   const SubmittedDraw& d) {
    if(!link.Valid() ||
       !v.matching_address || !v.readonly_unswizzled || !v.valid_descriptor ||
       v.table_sgpr!=link.table_sgpr || v.table_dword!=link.table_dword ||
       v.control!=link.Control() || v.stride<4 || v.stride%4 || v.stride>16383 ||
       v.offset%4 || v.offset>v.buffer_size || v.length>v.buffer_size-v.offset ||
       v.length<4 || v.length>UINT32_MAX)return {};
    if(!d.direct_triangle_list || !d.one_instance || !d.original_indices || d.first_instance ||
       !d.count || d.count%3)return {};
    const U records=static_cast<U>(1+(v.length-4)/v.stride);
    Params out{v.stride/4,records,d.first_vertex,d.count,d.index_size,d.base_vertex};
    if(!d.index_size) {
        if(d.base_vertex || d.index_offset || d.first_vertex>=records || d.count>records-d.first_vertex)
            return {};
    } else {
        if(!d.immutable_indices || d.first_vertex || (d.index_size!=2 && d.index_size!=4) ||
           d.index_offset%d.index_size || d.index_offset>d.index_snapshot.size() ||
           d.index_offset>UINT32_MAX ||
           d.count>(d.index_snapshot.size()-d.index_offset)/d.index_size ||
           d.count>(UINT32_MAX-d.index_offset)/d.index_size)return {};
        out.first=static_cast<U>(d.index_offset/d.index_size);
        // All indices have the same signed base. Validity is monotone at
        // both ends, so checking the two extrema proves every access. The
        // fixed copy width allows vector reduction without alignment assumptions.
        const auto* first=d.index_snapshot.data()+d.index_offset;
        const auto covers=[&]<class Element>(Element) {
            Element lo=std::numeric_limits<Element>::max(),hi{};
            for(U n=0;n<d.count;++n) {
                Element x;
                std::memcpy(&x,first+Size(n)*sizeof(x),sizeof(x));
                lo=std::min(lo,x);
                hi=std::max(hi,x);
            }
            return std::int64_t(lo)+d.base_vertex>=0 && std::int64_t(hi)+d.base_vertex<records;
        };
        const bool valid=d.index_size==2 ? covers(std::uint16_t{}) : covers(std::uint32_t{});
        if(!valid)return {};
    }
    return out;
}
} // namespace armgt::direct::triangle
