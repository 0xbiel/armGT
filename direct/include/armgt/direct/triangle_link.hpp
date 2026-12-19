#pragma once

#include <array>
#include <cstdint>

namespace armgt::direct::triangle {
using U = std::uint32_t;
using I = std::int32_t;
inline constexpr U IdentityUS8x4 = 0x20052facu;
inline constexpr U SingleUS8 = 0x2000a204u;
inline constexpr U Absent = 128;
// P0-only reads share PARAM components with normal interpolants. The paired
// native VS can export one extra flat copy in an otherwise unused location.
inline constexpr U FirstVertexSlot = 31;
inline constexpr U IndexSlot = 28, VertexSlot = 29, ParamsSlot = 30;

// This is a shader interface, never a draw or buffer snapshot. Construct
// with FindTriplet for the live VS, its s[0:1] fetch shader and the PS.
struct Link {
    U table_sgpr{}, table_dword{};
    std::array<U,3> components{}; // byte X/Y/Z -> PS PARAM * 4 + channel
    bool single{};
    [[nodiscard]] constexpr U Width() const noexcept { return single ? 1u : 3u; }
    [[nodiscard]] constexpr U Control() const noexcept { return single ? SingleUS8 : IdentityUS8x4; }
    [[nodiscard]] constexpr bool Valid() const noexcept {
        if(table_sgpr!=2 || table_dword%4 || table_dword>252 || components[0]>=Absent)return false;
        if(single)return components[1]==Absent && components[2]==Absent;
        return components[1]<Absent && components[2]<Absent && components[0]!=components[1] &&
               components[0]!=components[2] && components[1]!=components[2];
    }
    [[nodiscard]] constexpr U Lane(U param,U channel) const noexcept {
        if(param>=32 || channel>=4)return 3;
        for(U i=0;i<Width();++i)
            if(components[i]==param*4+channel)return i;
        return 3;
    }
    constexpr bool operator==(const Link&) const = default;
};

// Always use Prepare for the submitted draw and bind this block anew. Slots
// 28/29/30 are fragment buffers only when FragmentInfo::triplet is present.
struct Params {
    U stride_words{}, vertex_count{}, first{}, elements{}, index_size{};
    I base_vertex{};
};
static_assert(sizeof(Params)==24);

} // namespace armgt::direct::triangle
