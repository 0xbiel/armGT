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

#include <algorithm>
#include <array>
#include <vector>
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

// The guest receives a borrowed pointer to the current letter step. The
// underlying font implementation fills a 64-byte value instead. Passing the
// guest's 8-byte output slot directly would overwrite its writing context.
OrbisFontTextCharacter* NativeRenderStepCharacter(OrbisFontWriting* writing,
                                                  const OrbisFontWritingLetterStep** out) {
    thread_local OrbisFontWritingLetterStep step;
    auto* character = sceFontWritingRefersRenderStepCharacter(writing, out ? &step : nullptr);
    if (out) *out = character ? &step : nullptr;
    return character;
}

// shadGT puts the pen position where a step has the size of its glyph. On one line that makes every
// height 0, and GT7 leaves such letters out: text typed into a field took up space but stayed invisible.
OrbisFontWritingRenderStep NativeRenderStep(OrbisFontWriting* writing) {
    thread_local OrbisFontWritingStep fixed;
    const auto* step = sceFontWritingRefersRenderStep(writing);
    if (!step || !step->font || !step->glyphCode) return step;
    OrbisFontGlyphMetrics glyph{};
    if (sceFontGetRenderCharGlyphMetrics(step->font, step->glyphCode, &glyph) != 0 &&
        sceFontGetCharGlyphMetrics(step->font, step->glyphCode, &glyph) != 0) return step;
    fixed = *step;
    fixed.GlyphMetrics.width = glyph.width;
    fixed.GlyphMetrics.height = glyph.height;
    return &fixed;
}

// Horizontal writing lines are composed of already shaped runs. GT7 supplies
// their metrics and an opaque pointer to each run, then iterates the line on
// the same thread. Keep those pointers borrowed only until Clear or Destroy.
struct LineStep {
    float x, y, advanceX, advanceY, fraction, reserved;
    void* order;
    float adjustment;
};
static_assert(offsetof(LineStep,order)==24 && offsetof(LineStep,adjustment)==32);
struct WritingLine {
    bool active{}, rtl{};
    size_t cursor{};
    OrbisFontWritingMetrics metrics{};
    std::vector<LineStep> steps;
};
thread_local std::array<WritingLine,8> lines;

WritingLine* lineFor(void* handle) {
    for (auto& line : lines) if (&line == handle && line.active) return &line;
    return nullptr;
}

s32 NewLine(const OrbisFontMem* memory, u32 form, const void* detail, void** output) {
    if (!memory || !output || detail || form<0x10 || form>0x12) return -1;
    *output=nullptr;
    for (auto& line : lines) {
        if (line.active) continue;
        line.active=true;
        line.rtl=form==0x11;
        *output=&line;
        return 0;
    }
    return -1;
}
s32 ClearLine(void* handle) {
    auto* line=lineFor(handle);
    if (!line) return -1;
    line->steps.clear();
    line->metrics={};
    line->cursor=0;
    return 0;
}
s32 DestroyLine(void** handle) {
    auto* line=handle ? lineFor(*handle) : nullptr;
    if (!line) return -1;
    ClearLine(line);
    line->active=false;
    *handle=nullptr;
    return 0;
}
s32 WriteOrder(void* handle, u32, const OrbisFontWritingMetrics* run, void* order) {
    auto* line=lineFor(handle);
    if (!line || !run || !order || line->cursor || line->steps.size()>=4096) return -1;
    auto& m=line->metrics;
    float x=m.advanceX, y=m.advanceY;
    auto bounds=run->Extent;
    bounds.left+=x;
    bounds.right+=x;
    bounds.top+=y;
    bounds.bottom+=y;
    if (line->steps.empty()) m.Extent=bounds;
    else {
        m.Extent.left=std::min(m.Extent.left,bounds.left);
        m.Extent.right=std::max(m.Extent.right,bounds.right);
        m.Extent.top=std::min(m.Extent.top,bounds.top);
        m.Extent.bottom=std::max(m.Extent.bottom,bounds.bottom);
    }
    line->steps.push_back({x,y,run->advanceX,run->advanceY,0,0,order,0});
    m.advanceX+=run->advanceX;
    m.advanceY+=run->advanceY;
    return 0;
}
s32 OrderingSpace(void* handle, float* x, float* y, float* extraX, float* extraY) {
    auto* line=lineFor(handle);
    if (!line) return -1;
    if (x) *x=line->metrics.advanceX;
    if (y) *y=line->metrics.advanceY;
    if (extraX) *extraX=0;
    if (extraY) *extraY=0;
    return 0;
}
LineStep* NextOrder(void* handle) {
    auto* line=lineFor(handle);
    if (!line || line->cursor>=line->steps.size()) return nullptr;
    auto& step=line->steps[line->cursor];
    if (line->steps.size()>1) step.fraction=float(line->cursor)/float(line->steps.size()-1);
    if (line->rtl) step.x-=line->metrics.advanceX;
    ++line->cursor;
    return &step;
}
s32 LineMetrics(void* handle, OrbisFontWritingMetrics* out) {
    auto* line=lineFor(handle);
    if (!line || !out) return -1;
    *out=line->metrics;
    if (line->rtl) {
        out->Extent.left-=out->advanceX;
        out->Extent.right-=out->advanceX;
    }
    return 0;
}

const bool g_font_registered = [] {
    Core::Loader::SymbolsResolver resolver;
    Libraries::Font::RegisterLib(&resolver);
    Libraries::FontFt::RegisterLib(&resolver);
    register_sysv_nid<&NewLine>("7rogx92EEyc");
    register_sysv_nid<&DestroyLine>("PEjv7CVDRYs");
    register_sysv_nid<&ClearLine>("1+DgKL0haWQ");
    register_sysv_nid<&OrderingSpace>("JQKWIsS9joE");
    register_sysv_nid<&LineMetrics>("nlU2VnfpqTM");
    register_sysv_nid<&NextOrder>("+FYcYefsVX0");
    register_sysv_nid<&WriteOrder>("wyKFUOWdu3Q");
    register_sysv_nid<&NativeRenderStep>("W-2WOXEHGck");
    register_sysv_nid<&NativeRenderStepCharacter>("f4Onl7efPEY");
    register_sysv_nid<&NativeSceFontCreateString>("MO24vDhmS4E");
    register_sysv_nid<&NativeSceFontMemoryInit>("whrS4oksXc4");
    return true;
}();

}  // namespace
}  // namespace armgt::aot
