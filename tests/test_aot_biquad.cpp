#include "aot_biquad.hpp"
#include "test_check.hpp"

#include <array>
#include <cmath>
#include <vector>

using namespace armgt::aot;

namespace {
struct Filter {
    std::uint64_t bypass = 0;
    std::uint32_t enabled = 1;
    float b0 = 0.3f, b1 = 0.5f, b2 = 0.2f, a1 = 0.4f, a2 = -0.3f;
};
static_assert(sizeof(Filter) == 32);

bool Run(Filter& filter, std::vector<std::vector<float>>& in, std::vector<std::vector<float>>& out,
         std::vector<std::array<float, 4>>& state, std::uint32_t count) {
    std::vector<const float*> inputs;
    std::vector<float*> outputs, states;
    for (std::size_t i = 0; i < in.size(); ++i) {
        inputs.push_back(in[i].data());
        outputs.push_back(out[i].data());
        states.push_back(state[i].data());
    }
    std::array<Address, 2> stack{0x1234, 0};
    ThreadState s{};
    s.pc = 1;
    s.gpr[SP] = Address(stack.data());
    s.gpr[DI] = Address(&filter);
    s.gpr[SI] = Address(states.data());
    s.gpr[DX] = Address(inputs.data());
    s.gpr[CX] = Address(outputs.data());
    s.gpr[R8] = count;
    s.gpr[R9] = in.size();
    if (!biquad::run(s)) {
        ARMGT_CHECK(s.pc == 1 && s.gpr[SP] == Address(stack.data()));
        return false;
    }
    ARMGT_CHECK(s.pc == 0x1234 && s.gpr[SP] == Address(stack.data() + 1));
    return true;
}
} // namespace

int main() {
    constexpr std::uint32_t count = 64;
    std::vector<std::vector<float>> in(3, std::vector<float>(count)), out(3, std::vector<float>(count));
    std::vector<std::array<float, 4>> state(3, {0.1f, -0.2f, 0.3f, 0.05f});
    for (std::size_t c = 0; c < in.size(); ++c)
        for (std::uint32_t i = 0; i < count; ++i) in[c][i] = std::sin(0.37f * float(i) + float(c));
    Filter filter;
    filter.bypass = 2;  // the middle channel passes through
    const auto start = state;
    ARMGT_CHECK(Run(filter, in, out, state, count));
    for (std::size_t c : {0u, 2u}) {
        double x1 = start[c][0], x2 = start[c][1], y1 = start[c][2], y2 = start[c][3];
        for (std::uint32_t i = 0; i < count; ++i) {
            const double x = in[c][i];
            const double y = double(filter.b0) * x + double(filter.b1) * x1 + double(filter.b2) * x2 +
                             double(filter.a1) * y1 + double(filter.a2) * y2;
            ARMGT_CHECK(std::abs(y - out[c][i]) < 1e-5);
            x2 = x1; x1 = x; y2 = y1; y1 = y;
        }
        ARMGT_CHECK(state[c][0] == in[c][count - 1] && state[c][1] == in[c][count - 2]);
        ARMGT_CHECK(state[c][2] == out[c][count - 1] && state[c][3] == out[c][count - 2]);
    }
    ARMGT_CHECK(out[1] == in[1]);
    ARMGT_CHECK(state[1][2] == in[1][count - 1] && state[1][3] == in[1][count - 2]);

    // A disabled filter copies every channel. In-place buffers are allowed.
    filter = {};
    filter.enabled = 0;
    ARMGT_CHECK(Run(filter, in, out, state, count) && out == in);
    filter.enabled = 1;
    auto separate = out;
    auto first = start, second = start;
    ARMGT_CHECK(Run(filter, in, separate, first, count));
    ARMGT_CHECK(Run(filter, out, out, second, count) && out == separate && first == second);

    // Leave degenerate sizes to the original code.
    ARMGT_CHECK(!Run(filter, in, out, state, 1));
    ARMGT_CHECK(!biquad::matches({}));
    return 0;
}
