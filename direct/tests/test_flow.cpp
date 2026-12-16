#include <armgt/direct/air.hpp>
#include <armgt/direct/flow.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace armgt::direct;
using U = std::uint32_t;

namespace {
constexpr U nop = 0xbf800000u;
constexpr U end = 0xbf810000u;
constexpr U skip = 0xbf880000u; // s_cbranch_execz
constexpr U jump = 0xbf820000u;
constexpr U mov = 0x7e0002ffu; // v_mov_b32 v0, literal

void Check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "flow assertion failed at line %d\n", line);
        std::abort();
    }
}
#define REQUIRE(expr) Check(static_cast<bool>(expr), __LINE__)

void SharedMerge() {
    for (U depth = 1; depth <= kMaxNesting + 1; ++depth) {
        std::vector<U> code;
        for (U i = 0; i < depth; ++i) code.push_back(skip | (3 * (depth - i) - 1));
        for (U i = 0; i < depth; ++i) {
            code.push_back(nop);
            code.push_back(jump | (2 * (depth - i) - 1));
        }
        code.insert(code.end(), {nop, end});
        const auto p = AnalyzeFlow(code);
        if (depth > kMaxNesting) {
            REQUIRE(p.error == FlowError::Nesting);
            continue;
        }
        REQUIRE(p && p.control.back().close == 1);
        for (U i = 0; i < depth; ++i) {
            const auto& arm = p.control[depth + 2 * i + 1];
            REQUIRE(arm.action == FlowAction::Else && arm.target == code.size() - 1);
            REQUIRE(arm.close == (i ? 1u : 0u));
        }
    }

    // A crossing edge cannot borrow an unrelated or missing enclosing jump.
    const std::array missing{skip | 5, skip | 2, nop, jump | 3, nop, nop, nop, end};
    REQUIRE(AnalyzeFlow(missing).error == FlowError::Unstructured);
    const std::array different{skip | 5, skip | 2, nop, jump | 3, nop, jump | 2, nop, nop, end};
    REQUIRE(AnalyzeFlow(different).error == FlowError::Unstructured);
    // A branch at the end of an else-arm cannot introduce a second else
    // at that depth, even if the nested then-arms share a merge.
    const std::array duplicate{skip | 4, skip | 1, jump | 3, nop, jump | 1, jump | 1, nop, end};
    REQUIRE(AnalyzeFlow(duplicate).error == FlowError::Unstructured);

    // The first decision skips the entire nested decision. Both then-arms
    // branch straight to the same export, using different register values.
    constexpr U equal = 0xbf060100u, zero = 0xbf068000u, branch = 0xbf840000u, set = 0x7e000280u;
    const std::array words{equal, branch | 6, zero, branch | 2, set, jump | 3,
                           set | 1, jump | 1, set | 2, 0xf800180fu, 0u, end};
    FragmentState state{};
    state.user_sgprs = 2;
    state.io.spi_color_format = 9;
    state.io.targets[0] = IoTarget::Float;
    state.io.target_mask = state.io.shader_mask = 15;
    REQUIRE(CompileFragment(words, state));
    REQUIRE(air::Build(words, state));
}
} // namespace

int main() {
    SharedMerge();
    REQUIRE(AnalyzeFlow(std::array{end}));
    const auto two = AnalyzeFlow(std::array{skip | 1, end, mov, end, end});
    REQUIRE(two && two.instructions.size() == 4);
    REQUIRE(two.control[0].action == FlowAction::SkipIf && two.control[0].target == 2);
    REQUIRE(two.control[1].action == FlowAction::End);
    REQUIRE(two.control[2].close == 1 && two.instructions[2].hi == end);
    REQUIRE(two.control[3].action == FlowAction::End);
    const auto arms = AnalyzeFlow(std::array{skip | 2, nop, jump | 1, nop, end});
    REQUIRE(arms && arms.control[2].action == FlowAction::Else && arms.control[4].close == 1);
    const auto loop = AnalyzeFlow(std::array{nop, skip | 4, skip | 2, mov, end, jump | 0xfffb, end});
    REQUIRE(loop && loop.loops == 1 && loop.control[1].loop);
    REQUIRE(loop.control[1].action == FlowAction::BreakIf);
    REQUIRE(loop.control[4].action == FlowAction::BackEdge && loop.control[4].close == 1);
    const auto do_while = AnalyzeFlow(std::array{nop, skip | 0xfffe, end});
    REQUIRE(do_while && do_while.control[0].loop && do_while.control[1].target == 0);
    REQUIRE(AnalyzeFlow({}).error == FlowError::Size);
    REQUIRE(AnalyzeFlow(std::vector<U>(kMaxProgramWords+1,end)).error == FlowError::Size);
    REQUIRE(AnalyzeFlow(std::array{mov}).error == FlowError::Encoding);
    REQUIRE(AnalyzeFlow(std::array{nop}).error == FlowError::Unterminated);
    REQUIRE(AnalyzeFlow(std::array{end, end}).error == FlowError::Unreachable);
    REQUIRE(AnalyzeFlow(std::array{0xbf920000u,end}).error == FlowError::UnsupportedControl);
    REQUIRE(AnalyzeFlow(std::array{skip | 3, end}).error == FlowError::BranchTarget);
    REQUIRE(AnalyzeFlow(std::array{skip | 0xfffe, end}).error == FlowError::BranchTarget);
    REQUIRE(AnalyzeFlow(std::array{skip | 1, mov, nop, end}).error == FlowError::BranchTarget);
    REQUIRE(AnalyzeFlow(std::array{skip | 0xffff, end}).error == FlowError::Unstructured);
    REQUIRE(AnalyzeFlow(std::array{skip | 2, skip | 2, nop, nop, end}).error == FlowError::Unstructured);
    REQUIRE(AnalyzeFlow(std::array{skip | 2, nop, jump | 0xfffe, end}).error == FlowError::NoExit);
    std::vector<U> nested{nop,end};
    for (U depth=1; depth <= kMaxNesting+1; ++depth) {
        nested.insert(nested.begin(), skip | depth);
        REQUIRE(AnalyzeFlow(nested).error == (depth <= kMaxNesting ? FlowError::None : FlowError::Nesting));
    }
}
