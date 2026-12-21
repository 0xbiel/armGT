#include "aot_race_options.hpp"
#include "test_check.hpp"
#include <vector>

int main() {
    using namespace armgt::aot::race_options;
    std::vector<uint8_t> image(debugAvailable + 32);
    auto base = Address(image.data());
    ARMGT_CHECK(!forcedDebugSettings(base));
    std::memcpy(image.data() + debugEnabled,
                "\xc6\x07\x01\xc3\x90\x50\x48\x89\xfb\x48\x8b\x3e\xe8\x9f\x5d\x5b\x03\x88\x03", 19);
    ARMGT_CHECK(!forcedDebugSettings(base));
    std::memcpy(image.data() + debugAvailable,
                "\xc6\x07\x01\xc3\x90\x50\x48\x89\xfb\x48\x8b\x3e\xe8\xaf\x48\x55\x03\x88\x03", 19);
    ARMGT_CHECK(forcedDebugSettings(base));
    image[debugEnabled + 13] ^= 1;
    ARMGT_CHECK(!forcedDebugSettings(base));

    ThreadState s{};
    uint8_t bytes[]{9, 1, 7};
    s.gpr[DI] = Address(&bytes[1]);
    ARMGT_CHECK(!returnDebugOff(s) && bytes[1] == 1);
    Address ret = 0x9876;
    s.gpr[SP] = Address(&ret);
    s.gpr[DI] = 0;
    ARMGT_CHECK(!returnDebugOff(s) && !s.pc && s.gpr[SP] == Address(&ret));
    s.gpr[DI] = Address(&bytes[1]);
    ARMGT_CHECK(returnDebugOff(s));
    ARMGT_CHECK(bytes[0] == 9 && bytes[1] == 0 && bytes[2] == 7);
    ARMGT_CHECK(s.pc == ret && s.gpr[SP] == Address(&ret) + 8);

    image.resize(afterFleet + 16);
    base = Address(image.data());
    ARMGT_CHECK(!forcedStarterFleet(base));
    std::memcpy(image.data() + starterFleet,
                "\x48\x8d\x05\x20\x7a\x09\x04\x80\x38\x00\x74\x01\xc3\x41\x54\x41\x55\x48\x83\xec\x08", 21);
    std::memcpy(image.data() + 0x2d354b2,
                "\xbe\x3f\x02\x00\x00\xbf\x8d\x00\x00\x00\xe8\x0f\xfa\xff\xff\x48\x83\xc4\x08\x41\x5d\x41\x5c\xc3", 24);
    ARMGT_CHECK(!forcedStarterFleet(base));
    std::memcpy(image.data() + afterFleet - 8,
                "\xc6\x00\x01\xe8\x93\xf7\xff\xff\xe8\x75\xfa\xff\xff", 13);
    ARMGT_CHECK(forcedStarterFleet(base));
    for (Address offset : {starterFleet, Address(0x2d354b3), afterFleet - 1, afterFleet + 1}) {
        image[offset] ^= 1;
        ARMGT_CHECK(!forcedStarterFleet(base));
        image[offset] ^= 1;
    }

    s.pc = base + starterFleet;
    s.gpr[SP] = 0;
    ARMGT_CHECK(!skipStarterFleet(s, base));
    ret = base + afterFleet + 1;
    s.gpr[SP] = Address(&ret);
    ARMGT_CHECK(!skipStarterFleet(s, base));
    ARMGT_CHECK(s.pc == base + starterFleet && s.gpr[SP] == Address(&ret));
    ret = base + afterFleet;
    bytes[1] = 42;
    ARMGT_CHECK(skipStarterFleet(s, base));
    ARMGT_CHECK(s.pc == ret && s.gpr[SP] == Address(&ret) + sizeof(Address));
    ARMGT_CHECK(bytes[1] == 42 && s.gpr[DI] == Address(&bytes[1]));
}
