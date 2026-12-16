#include "vertex_cases.hpp"
int main() {
    using namespace armgt::direct;
    std::vector<air::VertexModule> modules;
    return vertex_test::Preflight(vertex_test::Cases(), modules) ? 0 : 1;
}
