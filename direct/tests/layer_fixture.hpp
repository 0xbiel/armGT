#pragma once
#include <armgt/direct/air.hpp>
#include <array>
#include <cstdint>

namespace armgt::direct::tests {
// Convert the complete single-sample ancillary value from v0 to float
// and export it in every channel. 3 small layer indices remain exact.
struct LayerFixture {
    FragmentState state{};
    std::array<std::uint32_t,4> pixel{
        (63u<<25)|(1u<<17)|(6u<<9)|256u, // v_cvt_f32_u32 v1,v0
        (62u<<26)|0x180fu,0x01010101u,0xbf810000u};
    LayerFixture() {
        auto& s=state.io;
        s.input_addr=s.input_ena=1u<<13;
        s.ancillary=2;
        s.render_target_array_index=true;
        s.spi_color_format=9;
        s.target_mask=s.shader_mask=15;
        s.targets[0]=IoTarget::Float;
    }
};
} // namespace armgt::direct::tests
