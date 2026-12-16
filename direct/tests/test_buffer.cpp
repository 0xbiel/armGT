#include <armgt/direct/buffer.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace armgt::direct;
using U = std::uint32_t;
using Descriptor = std::array<U, 4>;
void Require(bool condition, int line) {
    if (!condition) {
        std::fprintf(stderr, "buffer test failure on line %d\n", line);
        std::abort();
    }
}
#define REQUIRE(expr) Require(static_cast<bool>(expr), __LINE__)

void Descriptors() {
    REQUIRE(!DecodeBuffer({}));
    const auto unbound = DecodeBuffer(Descriptor{});
    REQUIRE(unbound && unbound->unbound && unbound->byte_length == 0);
    Descriptor words{0x1000, 0x1234, 201, 0};
    REQUIRE(!DecodeBuffer(std::span(words).first(3)));
    REQUIRE(!DecodeBuffer(std::array<U, 5>{}));
    auto b = DecodeBuffer(words);
    REQUIRE(b && !b->unbound && b->address == 0x123400001000ull);
    REQUIRE(b->stride == 0 && b->num_records == 201 && b->byte_length == 201);
    words[1] |= 24u << 16;
    b = DecodeBuffer(words);
    REQUIRE(b && b->stride == 24 && b->num_records == 201 && b->byte_length == 4824);
    words[1] = 0x3fffu << 16;
    REQUIRE(DecodeBuffer(words)->stride == 16383);
    words[2] = 0xffffffffu;
    REQUIRE(!DecodeBuffer(words));
    REQUIRE(!DecodeBuffer(Descriptor{0xfffffffc, 0xffff, 8, 0}));
    REQUIRE(DecodeBuffer(Descriptor{0xfffffffc, 0xffff, 4, 0}));
    REQUIRE(!DecodeBuffer(Descriptor{0, 0, 64, 0}));
    REQUIRE(!DecodeBuffer(Descriptor{0x1001, 0, 64, 0}));
    REQUIRE(DecodeBuffer(Descriptor{0x1000, 0, 0xffffffff, 0}));
    for (U bit : {30u, 31u}) {
        REQUIRE(!DecodeBuffer(Descriptor{0x4000, 1u << bit, 64, 0}));
    }
    for (U bit : {23u, 24u, 25u, 26u, 30u, 31u}) {
        REQUIRE(!DecodeBuffer(Descriptor{0x4000, 0, 64, 1u << bit}));
    }
}

struct Access {
    Instruction ins{};
    ResourceUse use{};
};

Access Load(U op, U mode) {
    const std::array<U, 2> words{
        0xe0000000u | (op << 18) | (mode << 12) | 12u,
        (128u << 24) | (1u << 16) | (9u << 8) | 3u};
    const auto d = Decode(words, 0);
    REQUIRE(d);
    constexpr U widths[]{4, 8, 16, 12};
    ResourceUse u{};
    u.resource = 2;
    u.reachable = true;
    u.width_bytes = widths[op - 12];
    u.offset_bytes = 12;
    u.vector_offset = (mode & 1) != 0;
    u.vector_index = (mode & 2) != 0;
    u.dynamic = mode != 0;
    return {*d, u};
}

void Loads() {
    for (U op = 12; op <= 15; ++op) {
        for (U mode = 0; mode != 4; ++mode) {
            const auto [i, u] = Load(op, mode);
            auto load = DecodeBufferLoad(i, u);
            REQUIRE(load && load->vdata == 9 && load->vaddr == 3);
            REQUIRE(load->lanes * 4 == u.width_bytes);
            REQUIRE(load->indexed == u.vector_index && load->offset == u.vector_offset);
            auto result = BufferExpression(i, u, "p", "n", "s", "v3", "v4");
            REQUIRE(result);
            if (mode) REQUIRE(!BufferExpression(i, u, "p", "n", "s"));
            if (mode == 3) REQUIRE(!BufferExpression(i, u, "p", "n", "s", "v3"));
        }
    }
    auto [i, u] = Load(14, 3);
    REQUIRE(BufferExpression(i, u, "p", "n", "s", "v3", "v4") ==
            "armgt_load_dw(p,n,s,v3,v4,0u,12u,4u,true)");
    REQUIRE(!BufferExpression(i, u, "", "n", "s", "v3", "v4"));
    REQUIRE(!BufferExpression(i, u, "p", "", "s", "v3", "v4"));
    REQUIRE(!BufferExpression(i, u, "p", "n", "", "v3", "v4"));

    // SOFFSET displaces the base. Keep it separate from the record offset.
    i.hi += 16u << 24;
    REQUIRE(!DecodeBufferLoad(i, u));
    u.offset_bytes += 16;
    REQUIRE(BufferExpression(i, u, "p", "n", "s", "v3", "v4") ==
            "armgt_load_dw(p,n,s,v3,v4,16u,12u,4u,true)");
    i.hi = (i.hi & 0x00ffffff) | (8u << 24);
    REQUIRE(BufferExpression(i, u, "p", "n", "s", "v3", "v4") ==
            "armgt_load_dw(p,n,s,v3,v4,16u,12u,4u,true)");
    u.offset_bytes = 12;
    u.offset_sgpr = 8;
    REQUIRE(!BufferExpression(i, u, "p", "n", "s", "v3", "v4"));
    REQUIRE(BufferExpression(i, u, "p", "n", "s", "v3", "v4", "s8") ==
            "armgt_load_dw(p,n,s,v3,v4,s8,12u,4u,true)");
    u.offset_sgpr = 9;
    REQUIRE(!DecodeBufferLoad(i, u));
}

void Rejects() {
    const auto [i, u] = Load(14, 3);
    auto bad_ins = [&](auto change) {
        auto bad = i;
        change(bad);
        REQUIRE(!DecodeBufferLoad(bad, u));
    };
    auto bad_use = [&](auto change) {
        auto bad = u;
        change(bad);
        REQUIRE(!DecodeBufferLoad(i, bad));
    };
    bad_ins([](auto& d) { d.format = Format::Mtbuf; });
    bad_ins([](auto& d) { d.words = 1; });
    bad_ins([](auto& d) { d.opcode = 12; });
    bad_ins([](auto& d) { d.lo ^= 1u << 26; });
    bad_ins([](auto& d) { d.hi |= 0xff; });
    bad_ins([](auto& d) { d.hi |= 0xff00; });
    bad_ins([](auto& d) { d.hi |= 31u << 16; });
    for (U bit : {14u, 15u, 16u, 17u, 25u})
        bad_ins([&](auto& d) { d.lo |= 1u << bit; });
    for (U bit : {21u, 22u, 23u})
        bad_ins([&](auto& d) { d.hi |= 1u << bit; });
    for (U op = 0; op != 128; ++op) {
        if (op >= 12 && op <= 15) continue;
        auto d = i;
        d.opcode = static_cast<std::uint16_t>(op);
        d.lo = (d.lo & ~(127u << 18)) | (op << 18);
        REQUIRE(!DecodeBufferLoad(d, u));
    }
    bad_use([](auto& x) { x.resource = kNoResource; });
    bad_use([](auto& x) { x.sampler = 0; });
    bad_use([](auto& x) { x.reachable = false; });
    bad_use([](auto& x) { x.dynamic = false; });
    bad_use([](auto& x) { x.formatted = true; });
    bad_use([](auto& x) { x.vector_index = false; });
    bad_use([](auto& x) { x.vector_offset = false; });
    bad_use([](auto& x) { x.width_bytes = 8; });
    bad_use([](auto& x) { x.offset_bytes = 11; });
    bad_use([](auto& x) { x.offset_sgpr = 1; });
}
} // namespace

int main() {
    Descriptors();
    Loads();
    Rejects();
    std::puts("PASS buffer descriptors, raw dword loads, addressing modes and unsupported flags");
}
