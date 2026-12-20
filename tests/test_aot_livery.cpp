#include "aot_livery.hpp"
#include "test_check.hpp"
#include <array>
#include <random>

namespace liv = armgt::aot::livery;
using Pixel = std::array<float, 4>;
struct Block {
    Address pixels;
    uint32_t count, padding;
    Pixel axis, mean;
};

static float dot(const Pixel& a, const Pixel& b) {
#pragma clang fp contract(off)
    return (a[0]*b[0] + a[2]*b[2]) + (a[1]*b[1] + a[3]*b[3]);
}

int main() {
#pragma clang fp contract(off)
    std::array<unsigned char, liv::end - liv::entry> unknown{};
    ARMGT_CHECK(!liv::matches(unknown) && !liv::matches({}));
    struct FitBlock { Block base; Pixel lo, hi; } fit{};
    std::array<Pixel, 2> colors{{{0, 0, 0, 0}, {1, 0, 1, 0}}};
    std::array<Pixel, 4> rows{};
    uint64_t stack[8]{}, guard = 0x1234;
    ThreadState state{};
    state.pc = liv::fit;
    state.gpr[SP] = reinterpret_cast<Address>(stack + 7);
    state.gpr[DI] = reinterpret_cast<Address>(&fit);
    state.gpr[SI] = reinterpret_cast<Address>(colors.data());
    state.gpr[CX] = reinterpret_cast<Address>(rows.data());
    state.gpr[DX] = 2;
    const auto canary = reinterpret_cast<Address>(&guard);
    const auto initial = state;
    ARMGT_CHECK(liv::covariance(state, canary));
    ARMGT_CHECK(state.pc == liv::fitLast && stack[3] == guard);
    ARMGT_CHECK(fit.lo == colors[0] && fit.hi == colors[1]);
    ARMGT_CHECK(fit.base.mean == (Pixel{.5f, 0, .5f, 0}));
    ARMGT_CHECK(state.xmm[3][0] == 0x3e800000 && state.xmm[3][2] == 0x3e800000);
    state = initial;
    colors[1] = {.001f, 0, 0, 0}; // Both colors quantize to zero.
    ARMGT_CHECK(!liv::covariance(state, canary));
    ARMGT_CHECK(!std::memcmp(&state, &initial, sizeof(state)));
    colors[1][0] = 1;
    state.gpr[CX] = state.gpr[SI];
    ARMGT_CHECK(!liv::covariance(state, canary));
    std::mt19937 rng(914);
    auto fill = [&](Pixel& p) {
        for (auto& f : p) f = (int(rng() % 65536) - 32768) / 32617.f;
    };
    std::array<Pixel, 16> pixels;
    Block b{reinterpret_cast<Address>(pixels.data()), 0, 0, {}, {}};
    for (unsigned trial = 0; trial < 1800; ++trial) {
        b.count = trial % 18;
        fill(b.axis);
        fill(b.mean);
        for (auto& p : pixels) fill(p);
        ThreadState s{};
        s.pc = 0x10000000000ull + liv::entry;
        s.gpr[3] = reinterpret_cast<Address>(&b);
        for (auto& v : s.ymm_high) v = vdupq_n_u32(42);
        auto expected = s;
        const bool valid = b.count >= 2 && b.count <= 16;
        if (valid) {
            float error = 0;
            for (unsigned i = 0; i + 1 < b.count; ++i) {
                auto delta = pixels[i];
                for (int j = 0; j < 4; ++j) delta[j] -= b.mean[j];
                const float t = dot(delta, b.axis);
                for (int j = 0; j < 4; ++j) delta[j] = t*b.axis[j] - delta[j];
                error += dot(delta, delta);
            }
            expected.pc += liv::last - liv::entry;
            expected.gpr[AX] = expected.gpr[DX] = b.count;
            expected.gpr[CX] = b.pixels;
            expected.gpr[SI] = 16 * (b.count - 1);
            std::memcpy(&expected.xmm[0], &error, sizeof(error));
            std::memcpy(&expected.xmm[1], &b.mean, sizeof(Pixel));
            std::memcpy(&expected.xmm[2], &b.axis, sizeof(Pixel));
            for (int j = 0; j < 3; ++j) expected.ymm_high[j] = vdupq_n_u32(0);
        }
        ARMGT_CHECK(liv::project(s) == valid);
        ARMGT_CHECK(!std::memcmp(&s, &expected, sizeof(s)));
    }
}
