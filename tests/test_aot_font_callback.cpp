// Link against the staged arm64 runtime with shadGT font support enabled.
#include "aot_runtime_api.hpp"
#include "aot_services.hpp"
#include "core/libraries/font/font.h"

#include <cassert>
#include <cstdlib>

namespace {
using namespace Libraries::Font;
constexpr Address entry = 0x10000001000, parser = 0x10000002000;
OrbisFontTextSource source{};
unsigned calls = 0;

void Parse(ThreadState* cpu) {
    assert(cpu->gpr[DI] == reinterpret_cast<Address>(&source));
    assert(reinterpret_cast<Address>(source.textParser) == parser);
    assert(cpu->gpr[SP] % 16 == 8);
    auto& order = *reinterpret_cast<void**>(cpu->gpr[SI]);
    auto& result = *reinterpret_cast<OrbisFontTextParseResult*>(cpu->gpr[DX]);
    if (++calls == 1) {
        assert(!order);
        order = &source;
        result.FontCode.font = reinterpret_cast<OrbisFontHandle>(&source);
        result.FontCode.code = 'A';
        cpu->gpr[AX] = 1;
    } else if (calls == 2) {
        assert(order == &source);
        cpu->gpr[AX] = 0;
    } else {
        result.Error.errorCode = -42;
        cpu->gpr[AX] = 0xffffffffu;
    }
    cpu->pc = *reinterpret_cast<Address*>(cpu->gpr[SP]);
    cpu->gpr[SP] += 8;
}

void Entry(ThreadState* cpu) {
    OrbisFontMemInterface iface{};
    iface.alloc = [](void*, u32 bytes) { return std::malloc(bytes); };
    iface.dealloc = [](void*, void* p) { std::free(p); };
    OrbisFontMem memory{};
    memory.mem_kind = 0x0f00;
    memory.iface = &iface;
    source.systemUse0 = 0x0f04;
    source.textParser = reinterpret_cast<OrbisFontTextParser>(parser);
    OrbisFontString output = nullptr;
    const auto sp = cpu->gpr[SP];
    armgt::aot::ServiceCall call{*cpu, "('MO24vDhmS4E', ('libSceFont', 1), 'libSceFont')"};
    const auto create = armgt::aot::find_service(call.name);
    cpu->gpr[DI] = reinterpret_cast<Address>(&memory);
    cpu->gpr[SI] = reinterpret_cast<Address>(&source);
    cpu->gpr[DX] = 0;
    cpu->gpr[CX] = reinterpret_cast<Address>(&output);
    assert(create && create(call));
    assert(cpu->gpr[AX] == 0 && output && calls == 2);
    assert(cpu->pc == entry && cpu->gpr[SP] == sp);
    assert(reinterpret_cast<Address>(source.textParser) == parser);
    assert(sceFontDestroyString(&output) == 0);
    assert(create(call));
    assert(static_cast<s32>(cpu->gpr[AX]) == -42 && !output && calls == 3);
    assert(reinterpret_cast<Address>(source.textParser) == parser);
    cpu->gpr[AX] = 0;
    cpu->pc = UINT64_MAX;
}
} // namespace

int main(int argc, char** argv) {
    const TlsTemplate tls{0, 0, 16, 16};
    const Target targets[]{{entry, Entry}, {parser, Parse}};
    const Module module{"font-test", entry, parser + 16, entry, 0};
    const AotImageDesc desc{.targets = targets, .target_count = 2, .direct_memory_size = 1 << 24,
        .guard_address = 0x10100000000, .tls_templates = &tls, .tls_template_count = 1, .images = &module, .image_count = 1,
        .startup = &module, .startup_count = 1};
    // The startup harness returns 1 when no main executable follows the initializer.
    return armgt_aot_main(argc, argv, &desc) == 1 && calls == 3 ? 0 : 1;
}
