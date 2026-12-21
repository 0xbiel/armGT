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
}
