#include "armgt/host_keys.hpp"
#include "test_check.hpp"

#include <set>

int main() {
    using armgt::HostKeys;
    const auto keys = HostKeys::Parse(armgt::kDefaultKeys);
    ARMGT_CHECK(keys.has_value());
    const auto press = [](const HostKeys& map, std::set<int> held) {
        return map.Read([&](int code) { return held.contains(code); });
    };
    // The defaults have to stay what armGT always used.
    const std::pair<int, std::uint32_t> fixed[] = {
        {0x7E, 0x10},   {0x7D, 0x40},   {0x7B, 0x80},   {0x7C, 0x20},   {0x24, 0x4000}, {0x4C, 0x4000}, {0x31, 0x4000},
        {0x06, 0x4000}, {0x28, 0x4000}, {0x35, 0x2000}, {0x33, 0x2000}, {0x07, 0x2000}, {0x25, 0x2000}, {0x08, 0x8000},
        {0x26, 0x8000}, {0x09, 0x1000}, {0x22, 0x1000}, {0x0C, 0x400},  {0x20, 0x400},  {0x0E, 0x800},  {0x1F, 0x800},
        {0x30, 0x8},    {0x2E, 0x8},    {0x23, 0x8},    {0x11, 0x100000}, {0x2D, 0x100000}, {0x03, 0x2}, {0x05, 0x4},
        {0x12, 0x100},  {0x3A, 0x100},  {0x14, 0x200},  {0x0F, 0x200},  {0x38, 0x200},
    };
    for (int code = 0; code < 128; ++code) {
        std::uint32_t expected = 0;
        for (const auto& [key, button] : fixed) if (key == code) expected = button;
        const auto s = press(*keys, {code});
        ARMGT_CHECK(s.buttons == expected);
        ARMGT_CHECK(s.l2 == (expected == 0x100 ? 255 : 0) && s.r2 == (expected == 0x200 ? 255 : 0));
        ARMGT_CHECK(s.x == (code == 2) - (code == 0) && s.y == (code == 1) - (code == 13));
    }
    ARMGT_CHECK(press(*keys, {0, 2}).x == 0);

    const auto wasd = HostKeys::Parse("r2=13;l2=1;stickleft=0;stickright=2;later=9;cross=");
    ARMGT_CHECK(wasd.has_value());
    const auto s = press(*wasd, {13, 0});
    ARMGT_CHECK(s.r2 == 255 && s.l2 == 0 && s.buttons == 0x200 && s.x == -1 && s.y == 0);
    ARMGT_CHECK(press(*wasd, {36}).buttons == 0);

    for (const char* bad : {"r2", "r2=x", "r2=1,", "r2=1,,2", "r2=128", "r2=-1", "r2=1 "}) ARMGT_CHECK(!HostKeys::Parse(bad));
    return 0;
}
