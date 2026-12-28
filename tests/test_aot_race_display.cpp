#undef NDEBUG
#include "aot_race_display.hpp"
#include <cassert>
#include <vector>

using namespace armgt::aot;
namespace display = armgt::aot::race_display;
using display::BP;

int main() {
    assert(display::unit("0") == 0 && display::unit("1") == 1);
    for (const char* other : {static_cast<const char*>(nullptr), "", "2", "10", "km"}) assert(display::unit(other) == -1);

    // Zooming in stops at 1 mile (scale 5) and zooming out at 50 miles (scale 4).
    const unsigned order[]{5, 0, 1, 2, 3, 4};
    for (int i = 0; i < 6; ++i) {
        assert(display::nextScale(order[i], 1) == order[i < 5 ? i + 1 : 5]);
        assert(display::nextScale(order[i], -1) == order[i ? i - 1 : 0]);
    }
    assert(display::nextScale(255, 1) == 0);

    constexpr Address base = 0x10000000000;
    std::vector<uint64_t> stack(32);
    ThreadState s{};
    s.gpr[BP] = reinterpret_cast<Address>(&stack[16]);
    auto* page = reinterpret_cast<uint8_t*>(s.gpr[BP] - 0x40);
    s.gpr[AX] = 0;
    s.gpr[12] = uint32_t(-1);
    s.pc = base + display::zoom;
    *page = 5;  // another page keeps GT7's own handling
    assert(!display::zoomRadar(s, base) && s.pc == base + display::zoom && s.gpr[AX] == 0);
    *page = display::radarPage;
    std::vector<Address> methods(0x6a8 / 8 + 1);
    methods.back() = 0x1234;
    Address object = reinterpret_cast<Address>(methods.data());
    s.gpr[14] = reinterpret_cast<Address>(&object);
    s.gpr[SP] = reinterpret_cast<Address>(&stack[4]);
    assert(display::zoomRadar(s, base) && s.pc == 0x1234 && s.gpr[SI] == 5 && s.gpr[DI] == s.gpr[14]);
    assert(s.gpr[SP] == reinterpret_cast<Address>(&stack[3]) && stack[3] == base + display::zoomStored);

    stack[4] = 0x44;
    s.gpr[SP] = reinterpret_cast<Address>(&stack[4]);
    assert(display::leave(s) && s.pc == 0x44 && s.gpr[SP] == reinterpret_cast<Address>(&stack[5]));
}
