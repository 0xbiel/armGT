#include <armgt/direct/air_local.hpp>

namespace armgt::direct::air {
using U = std::uint32_t;

std::optional<LocalRow> PlanLocalRow(std::span<const U> ls, U r1, U r2,
    const vertex::VertexFetchState& input, std::string& error) {
    auto reject = [&](const char* reason) -> std::optional<LocalRow> { error = reason; return {}; };
    if ((ls.size() != 16 && ls.size() != 13 && ls.size() != 11) || ls[0] != 0xbeeb03ff ||
        ls[2] != 0xbe802100 || ls.back() != 0xbf810000)
        return reject("Unrecognized LS fetch entry");
    // The 36-byte row stores dwords and overwrites v0 with the lane offset.
    // Both paired variants use v1 instead, saving the vertex ID in the last VGPR.
    const bool dword = ls.size() == 16;
    const unsigned vgprs = ls.size() == 11 ? 12 : 16;
    const unsigned stride = dword ? 36 : vgprs == 12 ? 24 : 40;
    const bool allocation = dword ? r2 == 0xf08u : r2 == 0x1008u || (stride == 24 && r2 == 0xf88u);
    if (!allocation || r1 != (vgprs == 16 ? 0x12c0003u : 0x12c0002u) ||
        ls[1] != (dword ? 12u : stride == 40 ? 11u : 10u)) return reject("Unverified LS resources");
    const U lane_offset = (dword ? 0x16000280u : 0x16020280u) + stride;
    const U save_id = 0x7e000300u | ((vgprs-1) << 17);
    if (ls[3] != lane_offset || (!dword && ls[4] != save_id) || ls[dword ? 4 : 5] != 0x927c9081)
        return reject("Unverified LS addressing");
    auto fetch = vertex::PlanFetch(input, 4, vgprs, 8, 1, error);
    if (!fetch) return {};
    if (fetch->adjust) return reject("Unexpected LS base adjustment");
    std::array<bool,16> defined{};
    for (const auto& a : fetch->attributes) {
        if (!a.control || a.destination < 4) return reject("Unbound LS input or system VGPR overwrite");
        for (U j = 0; j < a.count; ++j) defined[a.destination+j] = true;
    }
    if (!dword) defined[vgprs-1] = true;
    LocalRow row{stride, std::move(*fetch)};
    // DS_WRITE2 offsets count elements, but DS_WRITE offsets count bytes.
    const U width = dword ? 1 : 2;
    for (U pc = dword ? 5 : 6; pc+1 < ls.size(); pc += 2) {
        const U lo = ls[pc], hi = ls[pc+1];
        const bool pair = pc+3 != ls.size();
        const U op = dword ? (pair ? 0xd8380000u : 0xd8340000u) : (pair ? 0xd9380000u : 0xd9340000u);
        if ((lo & 0xffff0000u) != op || (hi & 0xff0000ffu) != unsigned(!dword) ||
            (!pair && ((hi & 0xff0000u) || (lo & 65535) % (4*width))))
            return reject("Invalid LS store");
        for (U i = 0; i < (pair ? 2u : 1u); ++i) {
            const U slot = pair ? ((lo >> (8*i)) & 255)*width : (lo & 65535)/4;
            const U reg = (hi >> (8+8*i)) & 255;
            for (U j = 0; j < width; ++j) {
                if (reg+j >= defined.size() || !defined[reg+j] || slot+j >= row.stride/4 || row.source[slot+j])
                    return reject("Undefined, overlapping or out-of-range LS word");
                row.source[slot+j] = reg+j;
            }
        }
    }
    for (U i = 0; i < row.stride/4; ++i) if (!row.source[i]) return reject("Incomplete LS row");
    return row;
}

std::vector<std::string> EmitLocalRow(Builder& out, const LocalRow& row,
    const std::string& vertex_id, std::string& error) {
    if ((row.stride != 24 && row.stride != 36 && row.stride != 40) || vertex_id.empty()) return {};
    std::array<std::string,512> regs{};
    regs[256] = vertex_id;
    if (!vertex::EmitFetch(out, row.fetch, regs, error)) return {};
    if (row.stride == 24) regs[267] = vertex_id;
    if (row.stride == 40) regs[271] = vertex_id;
    std::vector<std::string> values;
    for (U i = 0; i < row.stride/4; ++i) {
        const auto src = row.source[i];
        if (src < 4 || src >= 16 || regs[256+src].empty()) return {};
        values.push_back(regs[256+src]);
    }
    return values;
}
} // namespace armgt::direct::air
