// Write only the authored fixture, never a game shader.
#include "../triangle_fixture.hpp"
#include "../layer_fixture.hpp"
#include <array>
#include <cstdio>
#include <fstream>

using namespace armgt::direct;
int main() {
    const tests::TriangleFixture fixture;
    const auto& p=fixture.pixel;
    const auto& state=fixture.state;
    const auto m=CompileFragment(p,state);
    const auto a=air::Build(p,state);
    if(!m || !a || !m.triplet || a.entries.size()!=1 || !a.entries[0].triplet ||
       m.approximate || a.entries[0].approximate) {
        std::fprintf(stderr,"Triangle fixture compile failed, MSL %s, AIR %s\n",m.reason.c_str(),
            a.entries.empty()?"missing":a.entries[0].reason.c_str());
        return 1;
    }
    const std::array<air::Request,2> pair{{{p,state},{p,state}}};
    auto batch=air::Build(pair);
    if(!batch || batch.entries.size()!=2 || !batch.entries[0].triplet ||
       !batch.entries[1].triplet)return 2;
    if(!(std::ofstream("exact.metal")<<m.msl) || !(std::ofstream("exact.ll")<<a.ir) ||
       !(std::ofstream("twice.ll")<<batch.ir))return 3;
    const tests::LayerFixture layer;
    const auto lm=CompileFragment(layer.pixel,layer.state);
    const auto la=air::Build(layer.pixel,layer.state);
    if(!lm || !la || lm.approximate || la.entries.size()!=1 || la.entries[0].approximate) {
        std::fprintf(stderr,"Layer fixture compile failed, MSL %s, AIR %s\n",lm.reason.c_str(),
            la.entries.empty()?"missing":la.entries[0].reason.c_str());
        return 4;
    }
    if(!(std::ofstream("layer.metal")<<lm.msl) || !(std::ofstream("layer.ll")<<la.ir))return 5;
    return 0;
}
