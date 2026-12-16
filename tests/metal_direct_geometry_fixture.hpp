#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace armgt::test::geometry {
using U = std::uint32_t;
using Code = std::vector<U>;
constexpr U header = 0xbeeb03ff, waitcnt = 0xbf8c0000, end = 0xbf810000;
constexpr U float4 = 0x20077fac;

constexpr U Smrd(U op, U dest, U low, U offset) {
    return 0xc0000100 | (op << 22) | (dest << 15) | (low << 8) | offset;
}
constexpr U Shift(U dst, U src) {
    return (26u << 25) | (dst << 17) | (src << 9) | 130;
}
constexpr U Move(U dst, U source) { return 0x7e000200 | (dst << 17) | source; }
inline void Ring(Code& code, U op, U low, U data, U offset, U scalar, U address = 256) {
    code.push_back(0xe0004000 | (op << 18) | ((address < 256) << 12) | offset);
    code.push_back((scalar << 24) | (1u << 22) | ((low/4) << 16) | (data << 8) | (address & 255));
}

// Entirely synthetic. The two opposite corners define a rectangle. A
// uniform chooses between one and two applications of an X translation.
struct Programs {
    Code es{header, 0, 0xbe802100, Smrd(2,0,4,8), 0xbf8c007f};
    Code gs{header, 0, Shift(2,0), Smrd(3,8,4,12), Shift(0,1), 0xb0040100,
            Smrd(8,21,0,48), waitcnt};
    Code vs{header, 0, Shift(16,0), Smrd(2,0,0,32)};
    std::size_t jump{}, stores{}, copy{};

    explicit Programs(bool wide = false) {
        const U fields = wide ? 21 : 17;
        const U ring = wide ? 20 : 8;
        const U selector = wide ? 13 : 21;
        gs[3] = Smrd(3,ring,4,12);
        gs[6] = Smrd(8,selector,0,48);
        vs[2] = Shift(fields-1,0);
        for (U i = 0; i < 12; ++i)
            if (i != 2 && i != 3) Ring(es,28,0,4+i,i*4,6);
        Ring(es,28,0,3,48,6);
        es.push_back(end);

        for (U j = 0; j < 4; ++j) Ring(gs,12,ring,4+j,0,j%2 ? 4 : 128,j < 2 ? 2 : 0);
        gs.insert(gs.end(), {waitcnt, Move(0,128), Move(1,128),
            (0x3au<<26) | (7u<<23) | (14u<<19) | (3u<<16) | 0x3000, 0x80000800,
            0xbefc0307, waitcnt, Move(14,128), Move(15,242),
            0xd0000000u | (321u<<17) | 12, 260u | (242u<<9) | (264u<<18),
            0xd0000000u | (6u<<17) | 106, selector | (242u<<9)});
        jump = gs.size();
        gs.insert(gs.end(), {0xbf860001, (3u<<25) | (12u<<17) | (8u<<9) | 268});
        // The last two uniform loads reclaim the input ring and then
        // the descriptor itself. Neither may be read again after reuse.
        if (wide) gs.insert(gs.end(), {Smrd(12,8,0,52), Smrd(10,0,0,64), waitcnt});
        stores = gs.size();
        for (U j = 0; j < 4; ++j) {
            const std::array<U,5> special{14, j%2 ? 6u : 12u, j<2 ? 5u : 7u, 14, 15};
            for (U field = 0; field < fields; ++field) {
                const U src = field < 5 ? special[field] : field >= 17 ?
                    std::array<U,4>{10,9,8,11}[field-17] : 8+(field-5)%4;
                Ring(gs,28,ring+4,src,field*160+j*4,6);
            }
            gs.push_back(0xbf900022);
        }
        gs.insert(gs.end(), {0xbf900012, waitcnt, 0xbf900003, end});

        for (U field = 1; field <= (wide ? 18u : 16u); ++field)
            vs.insert(vs.end(), {0xbe8003ff | ((field+3)<<16), field*40*64});
        vs.push_back(waitcnt);
        copy = vs.size();
        for (U v = 0; v < fields; ++v) {
            const U field = v < 4 ? v+1 : v == 4 ? 0 : v;
            if (v >= 19) vs.insert(vs.end(), {0xbe8003ff | (106u<<16), field*40*64});
            Ring(vs,12,0,v,0,v >= 19 ? 106 : field ? field+3 : 128,fields-1);
        }
        vs.insert(vs.end(), {waitcnt, 0xf80000cf, 0x03020100, 0xf80008d4, 4u<<16});
        for (U j = 0; j < (wide ? 4u : 3u); ++j)
            vs.insert(vs.end(), {0xf800020f | (j<<4), 0x08070605 + 4*j*0x01010101});
        vs.push_back(end);
    }
};

} // namespace armgt::test::geometry
