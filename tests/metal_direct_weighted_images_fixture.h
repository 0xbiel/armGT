#pragma once

#include "metal_direct_compute.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace weighted_test {
using namespace armgt;
using U=std::uint32_t;
enum class Shape { Plane, Array, Volume };

// Synthetic inputs: an asymmetric ramp in X sampled at pixel centers,
// with a second color and a separately selectable one-texel white source.
struct Fixture {
    Shape shape;
    MetalGuestShader guest{};
    MetalGuestComputeDispatch dispatch{};
    std::uint64_t blocked{};
    std::array<U,28> words{};
    std::array<U,64> in{};
    std::array<U,8> out{};
    U w,h,d,iw,ih;
    Fixture(Shape k, bool resize):shape(k) {
        const bool plane=k==Shape::Plane, array=k==Shape::Array, mask=k==Shape::Volume;
        w=plane?(resize?256:64):array?32:80;
        h=plane?(resize?4:64):array?32:32;
        d=plane?1:array?64:40;
        iw=array && resize?16:w;
        ih=plane && resize?1:h;
        dispatch.shader_address=0x10000;
        dispatch.pgm_rsrc1=0x2c0143;
        dispatch.pgm_rsrc2=plane?0x998:0x1398;
        dispatch.workgroup_size={8,8,plane?1u:8u};
        dispatch.group_count={w/8,(h+7)/8,(d+7)/8};
        dispatch.user_data={0x92,0xfff000,0xa500000,0,0x20000,0x100000,7,0x20077fac,
                            0x30000,0,0x40000,0,0,0,0,0};
        const std::array<U,3> dim{w,h,d};
        for (U i=0;i<3;i++) {
            words[i+1]=std::bit_cast<U>(float(dim[i]));
            words[i+5]=std::bit_cast<U>(1.0f/dim[i]);
            words[i+9]=std::bit_cast<U>(0.5f/dim[i]);
        }
        words[12]=words[13]=resize;
        words[20]=std::bit_cast<U>(.25f);
        words[21]=std::bit_cast<U>(.75f);
        const auto dims=[](U x,U y){return 0x70000000u|(x-1)|((y-1)<<14);};
        const U type=plane?0x90d003acu:array?0xd0d003acu:0xa1300924u;
        const U layers=array?(d-1)<<13:0;
        out={0x13000,mask?0xc0100040u:0xdc600040u,dims(w,h),type,((w-1)<<13)|(d-1),layers,0,0};
        for (U i=0;i<2;i++) {
            const std::array<U,8> t{0x1000+0x4000*i,mask?0x100000u:0x1c600000u,dims(iw,ih),
                type|0x4000000u,((iw-1)<<13)|(d-1),layers,0,0};
            std::ranges::copy(t,in.begin()+8*i);
        }
        Program();
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address == blocked) return false;
        const auto read = [&](std::uint64_t base, const auto& src) {
            if (address < base || address - base > sizeof(src) || bytes.size() > sizeof(src) - (address - base))
                return false;
            std::memcpy(bytes.data(), std::as_bytes(std::span(src)).data() + (address - base), bytes.size());
            return true;
        };
        return read(0x20000, words) || read(0x30000, in) || read(0x40000, out);
    }

    void Program();
};

// Assemble with independent branch-label patching and deliberately reversed
// channel accumulation order. No captured binary, shader hash or game assets.
inline void Fixture::Program() {
    const bool plane=shape==Shape::Plane, array=shape==Shape::Array;
    auto& c=guest.code;
    auto put=[&](U x){c.push_back(x);};
    auto scalar=[&](U op,U dst,U a,U b){put(0x80000000u|op<<23|dst<<16|b<<8|a);};
    auto load=[&](U op,U dst,U s,U off){put(0xc0000100u|op<<22|dst<<15|s<<8|off);};
    auto unary=[&](U op,U dst,U src){put(0x7e000000u|dst<<17|op<<9|src);};
    auto binary=[&](U op,U dst,U a,U b){put(op<<25|dst<<17|b<<9|a);};
    auto ternary=[&](U op,U dst,U a,U b,U k=0){put(0xd0000000u|op<<17|dst);put(a|b<<9|k<<18);};
    auto jump=[&](U op){put(0xbf800000u|op<<16);return c.size()-1;};
    auto label=[&](std::size_t i){c[i]|=U(c.size()-i-1);};
    auto bounds=[&](U z,U x) {
        ternary(193,z,266,268);put(0x7d821709);ternary(193,x,264,269);
        scalar(15,106,106,z);scalar(15,106,x,106);
    };
    auto image=[&](U op,U sg,U data,U coord) {
        put(0xf0000f00u|op<<18|(array?0x4000u:0u));
        put(sg<<14|data<<8|coord);
    };
    auto wait=[&](){put(0xbf8c007fu);};
    put(0xbeeb03ffu);put(0x127u);
    if (plane) {
        load(9,14,4,1);scalar(30,106,13,131);scalar(30,12,12,131);
        binary(37,9,106,1);binary(37,8,12,0);wait();
        unary(7,0,15);unary(7,1,14);ternary(193,12,265,256);put(0x7d820308);
        scalar(15,36,106,12);put(0xbeea2424u);
    } else {
        load(10,16,4,0);scalar(30,12,12,131);scalar(30,106,13,131);scalar(30,13,14,131);
        binary(37,9,106,1);binary(37,10,13,2);wait();
        unary(7,11,18);unary(7,12,19);binary(37,8,12,0);unary(7,13,17);
        bounds(12,14);put(0xbeea246au);
    }
    const auto done=jump(8);
    unary(1,0,128);
    if (plane) {load(10,32,4,12);load(10,28,4,20);}
    else {load(10,28,4,20);load(10,32,4,12);}
    load(11,12,4,4);unary(1,1,128);wait();
    for (U i=0;i<8;++i) {
        if (i==4) {load(10,28,4,24);load(10,4,4,16);wait();}
        const U weight=28+i%4,a=i?4:0;
        auto accum=[&]() {
            put(0xbf8c0f70u);
            for (auto k:{2u,1u,3u,0u}) binary(i?31:8,k,weight,k+a);
            put(0xbefe046au);
        };
        auto coord=[&](U dst,U z) {unary(6,dst,264+z);};
        auto bias=[&](U dst,U z) {unary(1,dst,17+z);};
        auto fma=[&](U out,U axis,U offset) {ternary(321,out,13+axis,256+out,256+offset);};
        auto cmp=[&](){put(0xbf070081u|((i<4?32:4)+i%4)<<8);};
        ternary(13,106,128,weight);
        if (!i) {unary(1,2,128);unary(1,3,128);}
        const U temp=i<5?20:4;
        if (plane) {cmp();scalar(11,temp,126,128);}
        auto inactive=jump(6);
        if (plane) scalar(15,106,126,temp);
        else {bounds(i<6?20:4,i<6?22:20);cmp();}
        auto filter=jump(plane?6:4);
        put(plane?0xbeea2424u:0xbeea246au);auto empty=jump(8);
        load(3,i==7?0:20,8,8*i);wait();image(0,i==7?0:20,a,8);accum();
        label(empty);--c[empty]; // Skip the load but still restore EXEC.
        auto skip=jump(2);
        label(filter);
        put(plane?0xbeea2424u:0xbeea246au);auto no_pixels=jump(8);
        if (plane) {
            coord(a+2,0);coord(a+1,1);load(3,20,8,i*8);
            bias(a,0);binary(31,a,13,a+2);bias(a+2,1);fma(a+1,1,a+2);
        } else if (array) {
            coord(a,0);coord(a+1,1);load(3,20,8,i*8);
            bias(a+3,0);bias(a+2,1);fma(a,0,a+3);fma(a+1,1,a+2);coord(a+2,2);
        } else if (i<2) {
            coord(a+3,0);coord(a+1,1);coord(a+2,2);load(3,20,8,i*8);
            bias(a,0);binary(31,a,13,a+3);bias(a+3,1);fma(a+1,1,a+3);bias(a+3,2);fma(a+2,2,a+3);
        } else {
            const U t=i==7?12:15;
            for (U z=0;z!=3;z++) coord(4+z,z);
            load(3,20,8,i*8);bias(t,0);bias(t-1,1);bias(7,2);fma(4,0,t);fma(5,1,t-1);fma(6,2,7);
        }
        wait();image(39,20,a,a);accum();
        label(no_pixels);--c[no_pixels];label(skip);label(inactive);
    }
    load(3,0,10,0);wait();image(8,0,0,8);label(done);put(0xbf810000);
}
} // namespace weighted_test
