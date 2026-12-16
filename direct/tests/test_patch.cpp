#include <armgt/direct/patch.hpp>
#include <array>
#include <cassert>

using namespace armgt::direct;
namespace {
constexpr PatchLayout layout{36,36,64,0,144};
constexpr auto plan(unsigned vertices, PatchLayout shape = layout, unsigned config = 0x4440,
                    unsigned stride = 36, unsigned bytes = 15360) {
    return QuadGroups::Plan(shape,config,vertices,stride,bytes);
}
constexpr bool check(unsigned vertices) {
    const auto groups = plan(vertices);
    if (!groups || groups->At(groups->Count()) || groups->At(~0u)) return false;
    unsigned next = 0;
    for (unsigned g=0; g<groups->Count(); ++g) {
        const auto group = groups->At(g);
        if (!group || group->LocalBytes()!=9216 || group->StorageBytes()!=15360 || group->Vertex(group->active_patches*4) ||
            group->Row(group->active_patches,0) || group->Row(0,4) ||
            group->Factor(group->active_patches,0) || group->Factor(0,6)) return false;
        std::array<unsigned,2304> lds{};
        // Independent producer: LS writes lane*36, never a global vertex offset.
        for (unsigned lane=0; lane<256; ++lane) {
            const auto v = group->Vertex(lane);
            if (!v) {
                if (next != vertices) return false;
                continue;
            }
            if (*v != next++) return false;
            for (unsigned j=0; j<9; ++j) lds[9*lane+j] = 9*(*v)+j+1;
        }
        for (unsigned p=0; p<group->active_patches; ++p) {
            for (unsigned f=0; f<6; ++f) {
                const auto a = group->Factor(p,f);
                if (!a || *a != 9216+96*p+16*f || *a+4>group->StorageBytes()) return false;
            }
            for (unsigned c=0; c<4; ++c) {
                const auto row = group->Row(p,c);
                if (!row || *row%4 || *row+36>group->LocalBytes()) return false;
                for (unsigned j=0; j<9; ++j)
                    if (lds[*row/4+j] != (g*64+p)*36+c*9+j+1) return false;
            }
        }
        for (unsigned j=group->active_patches*36; j<lds.size(); ++j) if (lds[j]) return false;
    }
    return next == vertices;
}
static_assert(check(192)); // R276, 48 active patches in a 64-patch allocation
static_assert(plan(192)->At(0)->Factor(47,5)==13808);
static_assert(plan(260)->At(1)->Factor(0,0)==9216); // never compact a tail group's factor base
static_assert(check(256));
static_assert(check(260));
static_assert(!plan(0) && !plan(195) && !plan(192,layout,0x4440,36,15359));
static_assert(!plan(192,layout,0x4430) && !plan(192,layout,0x8440) && !plan(192,layout,0x4440,24));
static_assert(!plan(192,{36,36,64,4,144}) && !plan(192,{36,36,64,0,140}));
static_assert(!plan(192,{36,32,64,0,144}) && !plan(192,{24,36,64,0,144}));
static_assert(plan(0xfffffffcu)->At(0xffffffu)->Vertex(251)==0xfffffffbu);
static_assert(!plan(0xfffffffcu)->At(0xffffffu)->Vertex(252));
}
int main() {
    for (unsigned patches=1; patches<=256; ++patches) assert(check(4*patches));
}
