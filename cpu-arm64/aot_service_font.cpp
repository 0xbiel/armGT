// Native arm64 macOS libSceFont + libSceFontFt integration.
// Reuses shadGT's FreeType-backed libSceFont and libSceFontFt implementations,
// replacing guest x86-64 allocator callbacks in sceFontMemoryInit with native
// arm64 malloc/free/realloc/calloc so font handles, glyphs, and render surfaces
// execute safely on Apple Silicon.

#include "aot_services.hpp"
#include "aot_sysv_bridge.hpp"

#include "core/libraries/error_codes.h"
#include "core/libraries/font/font.h"
#include "core/libraries/font/fontft.h"
#include "core/libraries/kernel/time.h"
#include "core/loader/symbols_resolver.h"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace Libraries::Kernel {

s32 PS4_SYSV_ABI sceKernelUsleep(u32 microseconds) {
    ::usleep(microseconds);
    return 0;
}

}  // namespace Libraries::Kernel

namespace armgt::aot {
namespace {

void* NativeFontAlloc(void* /*object*/, u32 size) {
    return std::malloc(size ? size : 1u);
}

void NativeFontFree(void* /*object*/, void* ptr) {
    std::free(ptr);
}

void* NativeFontRealloc(void* /*object*/, void* ptr, u32 new_size) {
    return std::realloc(ptr, new_size ? new_size : 1u);
}

void* NativeFontCalloc(void* /*object*/, u32 n_block, u32 size) {
    return std::calloc(n_block ? n_block : 1u, size ? size : 1u);
}

const Libraries::Font::OrbisFontMemInterface kNativeFontMemIface = {
    .alloc = &NativeFontAlloc,
    .dealloc = &NativeFontFree,
    .realloc_fn = &NativeFontRealloc,
    .calloc_fn = &NativeFontCalloc,
    .mspace_create = nullptr,
    .mspace_destroy = nullptr,
};

// Guest passes x86-64 function pointers in `iface` and `destroy_cb`; substitute
// native arm64 allocators so libSceFont / FreeType allocations run natively.
s32 NativeSceFontMemoryInit(Libraries::Font::OrbisFontMem* mem_desc, void* region_addr,
                            u32 region_size, const Libraries::Font::OrbisFontMemInterface* /*iface*/,
                            void* mspace_obj, Libraries::Font::OrbisFontMemDestroyCb /*destroy_cb*/,
                            void* destroy_ctx) {
    return Libraries::Font::sceFontMemoryInit(mem_desc, region_addr, region_size,
                                              &kNativeFontMemIface, mspace_obj,
                                              nullptr, destroy_ctx);
}

// shadGT calls the parser synchronously once per character. Its address belongs
// to the guest, not the host. Keep the original source identity and expose its
// guest parser during callbacks (including nested string creation and rewind).
using namespace Libraries::Font;
struct ParserScope {
    static thread_local ParserScope* current;
    ParserScope* previous = current;
    OrbisFontTextSource& source;
    OrbisFontTextParser parser;

    explicit ParserScope(OrbisFontTextSource& src) : source(src), parser(src.textParser) {
        current = this;
        source.textParser = Parse;
    }
    ~ParserScope() {
        source.textParser = parser;
        current = previous;
    }
    static s32 Parse(OrbisFontTextSource* src, void** order, OrbisFontTextParseResult* out) {
        auto* scope = current;
        if (!scope || &scope->source != src || !scope->parser) return -1;
        src->textParser = scope->parser;
        uint64_t status = 0;
        const bool ok = run_guest_callback(reinterpret_cast<Address>(scope->parser),
            reinterpret_cast<Address>(src), reinterpret_cast<Address>(order),
            reinterpret_cast<Address>(out), status);
        scope->parser = src->textParser;
        src->textParser = Parse;
        return ok ? static_cast<s32>(status) : -1;
    }
};
thread_local ParserScope* ParserScope::current = nullptr;

s32 NativeSceFontCreateString(const OrbisFontMem* memory, OrbisFontTextSource* source,
                              const OrbisFontCreateStringDetail* detail, OrbisFontString* output) {
    if (!memory || !source || !source->textParser || !output)
        return sceFontCreateString(memory, source, detail, output);
    ParserScope scope(*source);
    return sceFontCreateString(memory, source, detail, output);
}

const bool g_font_registered = [] {
    Core::Loader::SymbolsResolver resolver;
    Libraries::Font::RegisterLib(&resolver);
    Libraries::FontFt::RegisterLib(&resolver);
    // Override sceFontMemoryInit to replace guest x86-64 allocator callbacks.
    register_sysv_nid<&NativeSceFontCreateString>("MO24vDhmS4E");
    register_sysv_nid<&NativeSceFontMemoryInit>("whrS4oksXc4");
    return true;
}();

}  // namespace
}  // namespace armgt::aot
