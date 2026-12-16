#pragma once
// Authored split XY on PARAM3.ZW and Z on PARAM5.X. The perspective
// interpolation on PARAM3.Y must remain a native interpolated varying.
#include <armgt/direct/air.hpp>
#include <armgt/direct/triangle_fetch.hpp>
#include <vector>

namespace armgt::direct::tests {
using U=std::uint32_t;
using triangle::FindTriplet;
using Words=std::vector<U>;
using Decoded=std::vector<Instruction>;
inline Decoded Read(const Words& w) {
    Decoded code;
    for(U pc=0;pc<w.size();) {
        auto n=Decode(w,pc);
        if(!n)return {};
        code.push_back(*n);
        pc+=n->words;
    }
    return code;
}
inline U Cv(U op,U d,U s) {return (63u<<25)|(d<<17)|(op<<9)|(s+256);}
inline U Move(U d,U p,U ch,U selector){return (50u<<26)|(d<<18)|(2u<<16)|(p<<10)|(ch<<8)|selector;}
inline U Add(U d,U a,U b){return (3u<<25)|(d<<17)|(b<<9)|(a+256);}
inline void Id(Words& p,U attr,U ch) {
    p.insert(p.end(),{Move(12,attr,ch,2),Move(13,attr,ch,0),Move(14,attr,ch,1),
       Add(15,12,13),Add(16,12,14),Cv(8,17,12),Cv(8,18,15),Cv(8,19,16)});
}
inline Words FetchWords() {
    return {(24u<<27)|(2u<<22)|(8u<<15)|(3u<<8)|12u,0xbf8c007fu,
        (56u<<26)|(2u<<18)|(2u<<12),0x80020400u,0xbf8c0000u,0xbe802000u};
}
inline Words InterleavedFetchWords() {
    // Reuse s[4:7] to fetch v[4:7] and v[8:9] from distinct descriptors.
    constexpr U load=(24u<<27)|(2u<<22)|(4u<<15)|(3u<<8);
    constexpr U buffer=(56u<<26)|(2u<<12);
    return {load|12u,0xbf8c007fu,buffer|(3u<<18),0x80010400u,
            load|8u,0xbf8c007fu,buffer|(1u<<18),0x80010800u,
            0xbf8c0000u,0xbe802000u};
}
inline Words VertexWords() {
    return {0xbeeb03ffu,0u,0xbe802100u,
        Cv(7,7,4),Cv(7,8,5),Cv(7,9,6),Cv(6,10,7),Cv(6,11,8),Cv(6,12,9),
        (8u<<25)|(13u<<17)|(12u<<9)|255u,0x3b808081u,
        (62u<<26)|(35u<<4)|12,0x0b0a0000,(62u<<26)|(37u<<4)|1,13,0xbf810000u};
}

// R8 material ID on PARAM3.Z with ordinary perspective interpolation on Y.
// Keep the ID arithmetic in f32 so the test also covers consumers without
// a downstream conversion to a signed integer.
inline Words ByteFetchWords() {
    auto fetch=FetchWords();
    fetch[2]&=~(3u<<18);
    return fetch;
}
inline Words ByteVertexWords() {
    return {0xbeeb03ffu,0u,0xbe802100u,Cv(7,7,4),Cv(6,10,7),0x7e1602f2u,
            (62u<<26)|(35u<<4)|6,0x000a0b00,(62u<<26)|(37u<<4)|1,10,0xbf810000u};
}
inline Words BytePixelWords() {
    Words p{0xbeeb03ffu,0u,Move(12,0,2,2),Move(13,0,2,0),Move(14,0,2,1),
            Add(15,12,13),Add(16,12,14)};
    for(U i=0;i<3;++i) {
        const U value=i ? 14+i : 12;
        p.insert(p.end(),{(8u<<25)|((24+i)<<17)|(value<<9)|255u,0x3b808081u});
    }
    p.insert(p.end(),{(50u<<26)|(27u<<18)|(1u<<8),
                      (50u<<26)|(27u<<18)|(1u<<16)|(1u<<8)|1u,
                      0xf800180fu,0x1b1a1918u,0xbf810000u});
    return p;
}

struct TriangleFixture {
    Words pixel;
    FragmentState state;
    TriangleFixture() {
        auto& s=state.io;
        s.num_interp=2;s.input_cntl[0]=3;s.input_cntl[1]=5;
        s.varyings[3]={5,14};s.varyings[5]={8,1};
        s.barycentrics=true;s.input_ena=s.input_addr=2;
        s.spi_color_format=0x999;s.shader_mask=s.target_mask=0xfff;
        for(U i=0;i<3;++i)s.targets[i]=IoTarget::Float;
        for(U c=0;c<2;++c) {
            Id(pixel,0,c+2);
            for(U j=0;j<3;++j)pixel.push_back(Cv(5,24+c*3+j,17+j));
        }
        pixel.insert(pixel.end(),{Move(20,1,0,2),Move(21,1,0,0),Move(22,1,0,1),
            Add(31,20,21),Add(32,20,22),
            // Ordinary perspective lane on PARAM3.Y shares the exact IDs' PARAM.
            (50u<<26)|(33u<<18)|(1u<<8),
            (50u<<26)|(33u<<18)|(1u<<16)|(1u<<8)|1u});
        for(U n=0;n<3;++n) {
            pixel.push_back((62u<<26)|(n==2?0x1800u:0u)|(n<<4)|15u);
            pixel.push_back((24+n)|((27+n)<<8)|((n?30+n:20u)<<16)|(33u<<24));
        }
        pixel.push_back(0xbf810000u);
        s.triplet=FindTriplet(Read(FetchWords()),Read(VertexWords()),Read(pixel),s);
    }
};

} // namespace armgt::direct::tests
