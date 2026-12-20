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

void TestWritingLine(ThreadState* cpu, OrbisFontMem& memory) {
    auto invoke = [&](const char* name, Address a, Address b=0, Address c=0, Address d=0, Address e=0) {
        armgt::aot::ServiceCall call{*cpu,name};
        const auto fn = armgt::aot::find_service(name);
        cpu->gpr[DI]=a; cpu->gpr[SI]=b; cpu->gpr[DX]=c; cpu->gpr[CX]=d; cpu->gpr[R8]=e;
        assert(fn && fn(call));
        return cpu->gpr[AX];
    };
    void* line=nullptr;
    assert(invoke("'7rogx92EEyc'", Address(&memory),0x10,0,Address(&line))==0 && line);
    OrbisFontWritingMetrics first{12,0,{-8,2,1,11}}, second{10,0,{-6,3,0,9}}, metrics{};
    assert(!invoke("'wyKFUOWdu3Q'", Address(line),0xfa,Address(&first),Address(&first)));
    assert(!invoke("'wyKFUOWdu3Q'", Address(line),0xfa,Address(&second),Address(&second)));
    float x=-1,y=-1,a=-1,b=-1;
    assert(!invoke("'JQKWIsS9joE'", Address(line),Address(&x),Address(&y),Address(&a),Address(&b)));
    assert(x==22 && y==0 && !a && !b);
    // GT7 reads the borrowed order at offset 24 and writes a float at 32.
    auto next = [&] { return invoke("'+FYcYefsVX0'",Address(line)); };
    Address step=next();
    assert(step && *reinterpret_cast<float*>(step)==0 && *reinterpret_cast<void**>(step+24)==&first);
    *reinterpret_cast<float*>(step+32)=3;
    step=next();
    assert(step && *reinterpret_cast<float*>(step)==12 && *reinterpret_cast<void**>(step+24)==&second);
    assert(!next() && !next());
    assert(!invoke("'nlU2VnfpqTM'", Address(line),Address(&metrics)));
    assert(metrics.advanceX==22 && metrics.Extent.left==1 && metrics.Extent.right==21);
    assert(metrics.Extent.top==-8 && metrics.Extent.bottom==3);
    assert(!invoke("'1+DgKL0haWQ'", Address(line)) && !next());
    assert(!invoke("'JQKWIsS9joE'", Address(line),Address(&x)) && x==0);
    assert(!invoke("'PEjv7CVDRYs'", Address(&line)) && !line);
    assert(invoke("'PEjv7CVDRYs'", Address(&line))!=0);
}

void Entry(ThreadState* cpu) {
    OrbisFontMemInterface iface{};
    iface.alloc = [](void*, u32 bytes) { return std::malloc(bytes); };
    iface.dealloc = [](void*, void* p) { std::free(p); };
    OrbisFontMem memory{};
    memory.mem_kind = 0x0f00;
    memory.iface = &iface;
    TestWritingLine(cpu, memory);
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
    // The guest allocates one pointer, with its live writing object next to it.
    // Even an empty step must not clear the following 56 bytes.
    struct Slot { const OrbisFontWritingLetterStep* step; uint64_t guard[7]; };
    Slot slot{};
    for (auto& word : slot.guard) word = 0x12345678;
    OrbisFontWriting writing{};
    armgt::aot::ServiceCall step{*cpu, "('f4Onl7efPEY', ('libSceFont', 1), 'libSceFont')"};
    const auto refers = armgt::aot::find_service(step.name);
    cpu->gpr[DI] = reinterpret_cast<Address>(&writing);
    cpu->gpr[SI] = reinterpret_cast<Address>(&slot.step);
    assert(refers && refers(step) && !slot.step);
    for (auto word : slot.guard) assert(word == 0x12345678);
    cpu->gpr[DI] = reinterpret_cast<Address>(&memory);
    cpu->gpr[SI] = reinterpret_cast<Address>(&source);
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
