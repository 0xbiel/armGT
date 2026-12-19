#pragma once
#include "metal_direct_compute.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace rows_test {
using namespace armgt;
using U=std::uint32_t;

struct Fixture {
    MetalGuestShader guest{};
    MetalGuestComputeDispatch dispatch{};
    std::array<U,12> root{};
    std::array<U,1> scale{};
    bool blocked{};
    Fixture() {
        dispatch.shader_address=0x10000;
        dispatch.pgm_rsrc1=0x2c0082;
        dispatch.pgm_rsrc2=0x99c;
        dispatch.workgroup_size={8,8,1};
        dispatch.group_count={2,2,1};
        dispatch.user_data={0x1000,0x1cc00000,0x7003c1df,0x94e00fac,511<<13,0,0,0,
                            0x8012,0xfff000,0x2500000,0,0x20000,0,0,0};
        root={0x3000,0x1cc00000,0x7003c00f,0x90800fac,15<<13,0,0,0,0x40000,0x100000,1,0x20077fac};
        scale[0]=std::bit_cast<U>(30.f);
        Program();
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) {
        if (address==0x20000 && bytes.size()==sizeof(root)) {
            std::memcpy(bytes.data(),root.data(),sizeof(root));
            return true;
        }
        if (!blocked && address==0x40000 && bytes.size()==sizeof(scale)) {
            std::memcpy(bytes.data(),scale.data(),sizeof(scale));
            return true;
        }
        return false;
    }
    void Program() {
        // Assemble a loop with forward and backward branch label fixups.
        auto& c=guest.code;
        auto put=[&](U x){c.push_back(x);};
        auto scalar=[&](U op,U dst,U a,U b){put(0x80000000u|op<<23|dst<<16|b<<8|a);};
        auto load=[&](U op,U dst,U s,U off){put(0xc0000100u|op<<22|dst<<15|s<<8|off);};
        auto unary=[&](U op,U dst,U src){put(0x7e000000u|dst<<17|op<<9|src);};
        auto binary=[&](U op,U dst,U a,U b){put(op<<25|dst<<17|b<<9|a);};
        auto ternary=[&](U op,U dst,U a,U b,U k=0){put(0xd0000000u|op<<17|dst);put(a|b<<9|k<<18);};
        auto jump=[&](U op){put(0xbf800000u|op<<16);return c.size()-1;};
        auto label=[&](std::size_t i){c[i]|=U(c.size()-i-1);};

        auto image=[&](U op,U mask,U coord) {
            put(0xf0000000u|op<<18|mask<<8);
            put((op==39?2u<<21:0)|coord);
        };
        auto wait=[&](){put(0xbf8c007fu);};
        put(0xbeeb03ffu);put(0x281u);
        load(2,16,12,8);
        scalar(30,106,14,131);scalar(30,14,15,131);
        ternary(349,4,106,128,256);ternary(349,5,14,128,257);wait();
        load(8,14,16,0);unary(5,1,260);unary(5,0,261);wait();
        ternary(3,106,14,242);
        binary(3,2,240,1);binary(3,3,240,0);
        const auto scale_more=jump(6);
        image(39,15,2);
        const auto store=jump(2);
        label(scale_more);
        unary(33,0,258);ternary(264,9,240,14);ternary(321,10,14,256,242);
        unary(8,11,265);put(0xbe8e0380);
        for (U i : {8u,7u,6u}) unary(1,i,128);
        const auto loop=c.size();
        put(0x7c000000u|129u<<17|11u<<9|14u);
        const auto done=jump(6);
        unary(5,0,14);ternary(321,0,244,256,266);unary(1,1,259);image(39,7,0);
        scalar(2,14,14,129);put(0xbf8c0f70u);
        binary(3,8,256,8);
        for (U i=1;i<3;++i) binary(3,8-i,264-i,i);
        const auto back=jump(2);
        c[back]|=U(loop-back-1)&0xffff;
        label(done);
        unary(33,0,265);unary(42,2,256);
        for (U i=0;i<3;++i) binary(8,i,258,8-i);
        unary(1,3,242);label(store);load(3,0,12,0);put(0xbf8c0070u);image(8,15,4);put(0xbf810000u);
    }
};
} // namespace rows_test
