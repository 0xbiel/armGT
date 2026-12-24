#include "aot_wheel.hpp"
#include <cstdio>
#include <vector>

#undef NDEBUG
#include <cassert>

using namespace armgt::aot::wheel;

int main() {
    // PS4 mode: a full controller report with the wheel's bytes from 43.
    std::vector<uint8_t> ps4(64);
    ps4[0] = 1;
    ps4[5] = 0x20 | 2;  // cross, hat right
    ps4[6] = 0x02;      // R1
    ps4[43] = 0x34; ps4[44] = 0x12;
    ps4[45] = 0xff; ps4[46] = 0xff;  // accelerator released
    ps4[47] = 0; ps4[48] = 0;        // brake pressed
    ps4[51] = 0x04;                  // third gear
    const auto a = parse(ps4);
    assert(a && a->buttons == (0x4000u | 0x20 | 0x800));
    const auto wa = decode(a->unique, 900);
    assert(wa.valid && wa.steering == 0x1234 && wa.accelerator == 0 && wa.brake == 0xffff && wa.gear == 4);
    assert(wa.angle < -380 && wa.angle > -390);
    ps4[0] = 2;
    assert(!parse(ps4) && !parse(std::vector<uint8_t>(20, 1)));

    // PC mode: hat, 25 buttons, steering, accelerator, brake, clutch.
    const auto pc = [](std::vector<int> buttons, int hat = 8) {
        uint32_t bits = uint32_t(hat);
        for (int b : buttons) bits |= 1u << (b + 3);
        return std::vector<uint8_t>{uint8_t(bits), uint8_t(bits >> 8), uint8_t(bits >> 16), uint8_t(bits >> 24),
                                    0x00, 0x80, 0xff, 0x00, 0x80, 0, 0, 0};
    };
    const auto rest = parse_pc(pc({}));
    assert(rest && rest->buttons == 0 && rest->sticks[0] == 128);
    const auto wr = decode(rest->unique, 900);
    assert(wr.steering == 0x8000 && wr.angle == 0 && wr.accelerator == 0 && wr.brake == 0xffff && wr.clutch == 0x7f7f && wr.gear == 0);
    assert(parse_pc(pc({1, 2, 3, 4}))->buttons == 0xf000);
    assert(parse_pc(pc({5, 6}))->buttons == 0xc00);
    assert(parse_pc(pc({7}))->r2 == 255 && parse_pc(pc({8}))->l2 == 255);
    assert(parse_pc(pc({10, 11, 12}))->buttons == 0xe);
    assert(parse_pc(pc({}, 0))->buttons == 0x10);
    assert(decode(parse_pc(pc({13}))->unique, 900).gear == 1);
    assert(decode(parse_pc(pc({18}))->unique, 900).gear == 0x20);
    assert(decode(parse_pc(pc({19}))->unique, 900).gear == 0x80);
    assert(!parse_pc(std::vector<uint8_t>(4)));
    static_assert(pc_command_size(kG923Pc, 16) == 16 && pc_command_size(kG923Pc, 0) == 16 && pc_command_size(kG923Pc, 20) == 16);
    static_assert(pc_command_size(kG29Pc, 7) == 7 && pc_command_size(kG29Pc, 0) == 7 && pc_command_size(kG29Pc, 16) == 16);
    std::puts("aot_wheel: ok");
}
