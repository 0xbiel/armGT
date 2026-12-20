#pragma once
#include "aot_race_options.hpp"
#include <array>
#include <mutex>
#include <string_view>

namespace armgt::aot::room_name {
// Closed vocabulary for private races. Never accept arbitrary user text on
// behalf of a remote service. Only a matching local Room Name submission
// can use this in-process dictionary, and only once.
inline bool allowed(std::string_view text) {
    if (text.empty() || text.size()>15) return false;
    char lower[16]{};
    for (size_t i=0;i<text.size();++i) {
        char c=text[i];
        lower[i] = c>='A' && c<='Z' ? c+32 : c;
    }
    std::string_view label(lower,text.size());
    const auto last=label.find_last_not_of("0123456789");
    if (last == label.npos || label.size()-last-1 > 3) return false;
    label=label.substr(0,last+1);
    if (last+1<text.size() && label.ends_with(' ')) label.remove_suffix(1);
    return label=="armgt" || label=="race" || label=="practice" || label=="friends" ||
           label=="room" || label=="test" || label=="grand prix";
}
inline std::mutex mutex;
inline std::array<char,16> pending{};
inline void submit(const char16_t* text, size_t size) {
    std::lock_guard lock(mutex);
    pending.fill(0);
    if (size>=pending.size()) return;
    for (size_t i=0;i<size;++i) {
        if (text[i]<32 || text[i]>126) return;
    }
    for (size_t i=0;i<size;++i) pending[i]=char(text[i]);
}
constexpr Address filter=0x30d1a70, complete=0x2643c30;
inline bool compatible(Address base) {
    using race_options::matches;
    return matches(base+filter,"\x55\x48\x89\xe5\x41\x57\x41\x56\x41\x55\x41\x54\x53\x48\x81\xec\x88\x02\x00\x00") &&
           matches(base+0x30d1ca2,"\x48\x8d\xbb\x90\x01\x00\x00\x4c\x39\xf7\x74\x11\x4c\x89") &&
           matches(base+0x30d1e31,"\x88\x83\x88\x01\x00\x00\x48\x89\xdf\xe8\xf1\x1d\x57\xff") &&
           matches(base+0x4221160,"/v2/profanity/filter/%s/%d\0");
}
struct ShortText { Address reserved; char bytes[16]; uint64_t size, capacity; };
struct Result { uint8_t changed, padding[7]; ShortText original, display; };
static_assert(sizeof(ShortText)==40 && offsetof(Result,display)==48);

inline bool local(ThreadState& s) {
    auto* text=reinterpret_cast<const ShortText*>(s.gpr[DI]+16);
    auto* obj=reinterpret_cast<const Address*>(s.gpr[SI]);
    if (!accessible(obj,sizeof(*obj),VM_PROT_READ) || !*obj ||
        !accessible(text,sizeof(*text),VM_PROT_READ) || text->capacity!=15 ||
        text->size>15 || text->bytes[text->size]!=0) return false;
    auto* out=reinterpret_cast<Result*>(*obj+0x188);
    if (!accessible(out,sizeof(*out),VM_PROT_READ|VM_PROT_WRITE) ||
        out->original.capacity!=15 || out->display.capacity!=15 ||
        out->original.size || out->display.size) return false;
    std::lock_guard lock(mutex);
    const std::string_view value(text->bytes,text->size);
    if (!allowed(value) || value!=pending.data()) return false;
    for (auto* field : {&out->original,&out->display}) {
        std::memcpy(field->bytes,text->bytes,text->size+1);
        field->size=text->size;
    }
    pending.fill(0);
    out->changed=0;
    s.gpr[DI]=*obj;
    return true;
}
}
