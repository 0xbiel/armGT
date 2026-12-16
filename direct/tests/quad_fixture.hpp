#pragma once

#include <armgt/direct/compiler.hpp>

#include <cstdint>
#include <vector>

namespace armgt::direct::tests {

// Five synthetic perspective inputs, three quad lanes per input. The shader
// exports the sum of each lane's inputs and one unmodified broadcast.
// A zero flag skips the whole group and preserves the initialized output.
struct InterpolatedQuad {
    using U = std::uint32_t;
    FragmentState state{};
    std::vector<U> pixel;
    U drain{}, first{}, partial{}, final_wait{};

    InterpolatedQuad() {
        state.user_sgprs=2;
        state.sgprs=16;
        state.vgprs=28;
        auto& io=state.io;
        io.input_ena=io.input_addr=1;
        io.barycentrics=true;
        io.num_interp=2;
        io.input_cntl[1]=1;
        io.varyings[0]={0,15};
        io.varyings[1]={1,1};
        io.targets[0]=IoTarget::Float;
        io.target_mask=io.shader_mask=15;
        io.spi_color_format=9;

        pixel={0xc00200ffu,0u,0xbefe0a7eu}; // S_LOAD_DWORD s4, root[0], then WQM.
        for (U j=0; j<5; ++j) {
            const U vin=0xc8000000u|((4+j)<<18)|(j<<8);
            pixel.insert(pixel.end(),{vin,vin|(1u<<16)|1u});
        }
        for (U j=24; j<28; ++j) pixel.push_back(0x7e000280u|(j<<17));
        drain=U(pixel.size());
        pixel.insert(pixel.end(),{0xbf8c007fu,0xbf070480u,0xbf840000u});
        first=U(pixel.size());
        for (U j=0; j<5; ++j) {
            for (U lane : {1u,0u,2u}) {
                pixel.push_back(0xd8008000u|(53u<<18)|(lane*0x55u));
                pixel.push_back(((9+3*j+lane)<<24)|(4+j));
            }
        }
        // LGKMCNT(7) retires enough results for the first two triples.
        partial=U(pixel.size());
        pixel.push_back(0xbf8c077fu);
        for (U j=0; j<5; ++j) {
            if (j==2) {
                final_wait=U(pixel.size());
                pixel.push_back(0xbf8c007fu);
            }
            for (U lane=0; lane<3; ++lane) {
                const U sum=24+lane;
                pixel.push_back((3u<<25)|(sum<<17)|(sum<<9)|(256+9+3*j+lane));
            }
        }
        pixel.push_back(0x7e000200u|(27u<<17)|(256u+23u));
        pixel[first-1]|=U(pixel.size())-first;
        pixel.insert(pixel.end(),{0xf800180fu,0x1b1a1918u,0xbf810000u});
    }
};

// Every two columns select a different 4-bit EXEC mask. Broadcast
// |2u-v| from lanes 0,1,2. A nested CMPX writes the sum from lanes 0,1
// only if lane 2 is active. A positive lane-2 sentinel catches a CMPX
// that accidentally re-enables inactive pixels.
struct MaskedQuadFixture {
    using U = std::uint32_t;
    FragmentState state{};
    std::vector<U> pixel;
    U gate{}, first{}, partial{}, drain{}, compare{}, restore{};

    explicit MaskedQuadFixture(bool alpha_test=false) {
        auto& io=state.io;
        state.sgprs=8;
        state.vgprs=16;
        io.assembly=TriangleAssembly::Strip;
        io.input_ena=io.input_addr=2;
        io.barycentrics=true;
        io.num_interp=2;
        io.input_cntl[1]=1;
        io.varyings[0]={0,3};
        io.varyings[1]={1,1};
        io.targets[0]=IoTarget::Float;
        io.target_mask=io.shader_mask=15;
        io.spi_color_format=9;
        const auto interp=[&](U dst,U component) {
            const U vin=0xc8000000u|(dst<<18)|(component<<8);
            pixel.insert(pixel.end(),{vin,vin|(1u<<16)|1u});
        };
        const auto unary=[&](U op,U dst,U src){
            pixel.push_back(0x7e000000u|(dst<<17)|(op<<9)|src);
        };
        const auto binary=[&](U op,U dst,U a,U b){
            pixel.push_back((op<<25)|(dst<<17)|(b<<9)|a);
        };
        if (alpha_test) pixel.push_back(0xbe80047eu); // Save coverage.
        pixel.push_back(0xbefe0a7eu);
        interp(2,0);
        interp(3,1);
        unary(1,14,255);
        pixel.push_back(0x42000000u); // 32
        for (U reg : {2u,3u}) {
            binary(8,reg,270,reg);
            unary(7,reg,256+reg);
        }
        // lane = (x & 1) | ((y & 1) << 1), mask = x >> 1
        binary(27,4,129,2);
        binary(27,5,129,3);
        binary(26,5,129,5);
        binary(28,4,261,4);
        binary(22,5,129,2);
        binary(22,5,260,5);
        binary(27,5,129,5);
        unary(1,8,243);
        unary(1,9,245);
        unary(1,10,246);
        unary(1,11,241);
        U empty=0;
        if (alpha_test) {
            // Kill lane 1 for export, but still let it contribute to the
            // other pixels after expanding the surviving mask to WQM.
            state.io.depth_shader_control=0x50;
            pixel.push_back(0x7c000000u|(194u<<17)|(4u<<9)|129u);
            pixel.push_back(0x80000000u|(21u<<23)|(106u<<8));
            empty=U(pixel.size());
            pixel.insert(pixel.end(),{0xbf840000u,0xbefe0a00u});
        }
        pixel.push_back(0x7c000000u|(197u<<17)|(5u<<9)|128u);
        pixel.push_back(0xbe82246au);
        gate=U(pixel.size());
        pixel.push_back(0xbf880000u);
        interp(7,4);
        pixel.insert(pixel.end(),{0xd0000000u|(385u<<17)|(1u<<8)|10u,263u});
        first=U(pixel.size());
        for (U lane : {1u,0u,2u}) {
            pixel.push_back(0xd8008000u|(53u<<18)|(lane*0x55u));
            pixel.push_back(((8+lane)<<24)|10u);
        }
        partial=U(pixel.size());
        pixel.push_back(0xbf8c017fu);
        binary(3,12,264,9);
        drain=U(pixel.size());
        pixel.push_back(0xbf8c007fu);
        compare=U(pixel.size());
        pixel.insert(pixel.end(),{0x7c000000u|(17u<<17)|(10u<<9)|128u,0xbf880001u});
        unary(1,11,268);
        restore=U(pixel.size());
        pixel[gate]|=restore-gate-1;
        pixel.push_back(0xbefe0402u);
        if (alpha_test) pixel.push_back(0xbefe0400u);
        pixel.insert(pixel.end(),{0xf800180fu,0x0b0a0908u,0xbf810000u});
        if (alpha_test) {
            pixel[empty]|=U(pixel.size())-empty-1;
            pixel.insert(pixel.end(),{0xbefe0480u,0xf8001890u,0u,0xbf810000u});
        }
    }
};

} // namespace armgt::direct::tests
