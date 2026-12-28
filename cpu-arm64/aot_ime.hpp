#pragma once
#include "aot_memory_access.hpp"
#include "aot_services.hpp"
#include "aot_room_name.hpp"
#include "aot_lan.hpp"
#include "armgt/text_input.hpp"
#include <algorithm>
#include <mutex>

namespace armgt::aot::ime {
// libSceIme single-line text service. Deliver callbacks on the guest's own
// update thread, never holding the mutex across a reentrant callback.
struct Param {
    uint32_t user, type;
    uint64_t languages;
    uint32_t label, method;
    Address filter;
    uint32_t options, limit;
    char16_t* buffer;
    float x,y;
    uint32_t horizontal, vertical;
    Address work, context, handler;
    uint64_t reserved;
};
struct Event {
    uint32_t id, padding;
    char16_t* text;
    uint32_t caret, count;
    struct { uint32_t mode, index; int32_t length; } areas[4];
};
static_assert(sizeof(Param)==96 && offsetof(Param,buffer)==40 && sizeof(Event)==72);
constexpr uint32_t number = 4; // Param::type of a field for digits only.
struct Session {
    std::mutex mutex;
    Param param{};
    uint32_t serial{}, initialSize{};
    bool opened{}, shown{}, submitted{};
    std::atomic<bool> capture{}, drain{};
};
inline Session state;

inline bool consume(uint32_t buttons) {
    if (state.capture.load()) {
        text_input()->buttons.store(buttons);
        return true;
    }
    if (!state.drain.load()) return false;
    if (!buttons) state.drain.store(false);
    return true;
}

// Called with the session lock held. Publish a new serial only after the
// complete prompt is visible. Stop at NUL even when the guest buffer is larger.
inline void prompt(TextInput& channel, const char16_t* text, uint32_t size) {
    channel.request=0;
    state.initialSize=0;
    while (state.initialSize<size && text[state.initialSize]) {
        channel.initial[state.initialSize]=text[state.initialSize];
        ++state.initialSize;
    }
    for (auto i=state.initialSize; i<=TextInput::capacity; ++i) channel.initial[i]=0;
    if (++state.serial==0) ++state.serial;
    channel.request=state.serial;
}

inline bool setText(ServiceCall& c) {
    std::lock_guard lock(state.mutex);
    auto* text=c.pointer<const char16_t>(0);
    uint32_t size=uint32_t(c.arg(1));
    if (!state.capture || state.submitted || !text || size>state.param.limit ||
        (size && !accessible(text,size*sizeof(char16_t),VM_PROT_READ))) {
        c.status(int32_t(0x80bc0001u));
        return true;
    }
    prompt(*text_input(),text,size);
    c.result(0);
    return true;
}

inline bool open(ServiceCall& c) {
    auto* p=c.pointer<const Param>(0);
    auto* channel=text_input();
    std::lock_guard lock(state.mutex);
    if (!channel || !channel->available || state.capture || !accessible(p,sizeof(*p),VM_PROT_READ) ||
        !p->handler || !p->limit || p->limit>TextInput::capacity || p->type>number || (p->options & 4) ||
        !accessible(p->buffer,(p->limit+1)*sizeof(char16_t),VM_PROT_READ|VM_PROT_WRITE)) {
        c.status(int32_t(0x80bc0001u));
        return true;
    }
    state.param=*p;
    state.opened=state.shown=state.submitted=false;
    channel->limit=p->limit;
    // Wait for the first pad sample after open, then for release of Cross.
    channel->buttons=UINT32_MAX;
    state.capture=true;
    prompt(*channel,p->buffer,p->limit);
    c.result(0);
    return true;
}
inline bool close(ServiceCall& c) {
    std::lock_guard lock(state.mutex);
    if (state.capture) {
        auto* channel=text_input();
        channel->request=0;
        for (auto& ch : channel->initial) ch=0;
        state.drain=true;
        state.capture=false;
        state.param={};
    }
    c.result(0);
    return true;
}
inline bool update(ServiceCall& c) {
    c.result(0);
    if (!state.capture.load()) return true;
    std::unique_lock lock(state.mutex);
    const auto p=state.param;
    if (!state.capture || p.handler!=c.arg(0)) return true;
    auto* channel=text_input();
    Event event{};
    if (!state.opened) {
        state.opened=true;
    } else if (!state.shown) {
        // The PS4 first reports the text already in the field. GT7 only syncs its widget with that
        // event and ignores the caret, so a lone final update would leave the new text hidden.
        state.shown=true;
        uint32_t size=0;
        while (size<p.limit && p.buffer[size]) ++size;
        event.id=1;
        event.text=p.buffer;
        event.caret=size;
        event.count=1;
        event.areas[0]={1,0,0};
    } else if (channel->reply!=state.serial) {
        return true;
    } else if (!state.submitted) {
        state.submitted=true;
        if (!channel->accepted || !accessible(p.buffer,(p.limit+1)*2,VM_PROT_WRITE)) {
            event.id=4; // PressClose. Leave the starting text intact.
            channel->reply=0;
        } else {
            auto* start=channel->result;
            auto size=uint32_t(std::find(start,start+p.limit,u'\0')-start);
            if (p.type==number) {
                size=uint32_t(std::remove_if(start,start+size,[](char16_t c) {
                    return (c<u'0' || c>u'9') && c!=u'.' && c!=u',' && c!=u'-';
                })-start);
            }
            std::copy_n(start,size,p.buffer);
            p.buffer[size]=0;
            if (p.limit==62 && lan::network().enabled) room_name::submit(p.buffer,size);
            event.id=1; // UpdateText before PressEnter, one event per update.
            event.text=p.buffer;
            event.caret=size;
            event.count=1;
            uint32_t prefix=0;
            while (prefix<std::min(size,state.initialSize) && channel->initial[prefix]==start[prefix]) ++prefix;
            if (prefix && prefix<size && start[prefix]>=0xdc00 && start[prefix]<=0xdfff) --prefix;
            event.areas[0]={1,prefix,int32_t(size)-int32_t(state.initialSize)};
        }
    } else {
        channel->reply=0;
        event.id=5;
    }
    lock.unlock();
    uint64_t ignored{};
    return run_guest_callback(p.handler,p.context,Address(&event),0,ignored);
}
inline void install() {
    if (!text_input()) return;
    register_nid_service("WmYDzdC4EHI", [](ServiceCall& c){
        auto* p=c.pointer<Param>(0);
        if (!accessible(p,sizeof(*p),VM_PROT_WRITE)) c.status(-1);
        else { *p={}; c.result(0); }
        return true;
    });
    register_nid_service("ziPDcIjO0Vk", [](ServiceCall& c){
        for (int i=1;i<=2;++i) {
            auto* v=c.pointer<uint32_t>(i);
            if (!accessible(v,4,VM_PROT_WRITE)) { c.status(-1); return true; }
            *v=i==1 ? 768 : 380;
        }
        c.result(0);
        return true;
    });
    register_nid_service("ieCNrVrzKd4", setText);
    register_nid_service("RPydv-Jr1bc", open);
    register_nid_service("TmVP8LzcFcY", close);
    register_nid_service("-4GCfYdNF1s", update);
}
} // namespace armgt::aot::ime
