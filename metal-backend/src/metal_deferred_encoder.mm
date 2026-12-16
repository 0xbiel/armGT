#include "metal_deferred_encoder.h"

#import <Foundation/Foundation.h>
#include <objc/runtime.h>
#include <pthread/qos.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

// Deferred raster encoding: the render thread records render-encoder calls into a lock-free
// single-producer/single-consumer byte ring; one encode thread replays them on the real
// MTLRenderCommandEncoder (which it also creates). Metal objects in a record are retained
// when recorded and released after replay, so pinned/unretained resources of the caller may
// go away right after the call. endEncoding (and every call the proxy does not record) waits
// until the ring is empty: afterwards the command buffer and encoder are idle on the encode
// thread, so the caller sees the same ordering as with direct encoding.

// Diagnostic live toggle (poked from outside for same-session A/B); initialised from the env.
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_deferred_encode_live = 0;
// Encode-thread idle spin iterations before it sleeps (live-tunable like the toggle).
extern "C" __attribute__((used, visibility("default"))) volatile std::uint32_t armgt_deferred_spin_live = 20000;

namespace armgt {
namespace {

bool EnvEnabled() {
    const char* env = std::getenv("ARMGT_METAL_DEFERRED_ENCODE");
    return env && std::strcmp(env, "0") != 0;
}

std::uint64_t NowNs() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline void CpuRelax() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

// One proxy encoder's replay state, touched by the encode thread while records are pending and
// by the render thread only after a drain.
struct EncoderSlot {
    id<MTLRenderCommandEncoder> real = nil;
    bool failed = false;
};

enum class Op : std::uint32_t {
    Pad, Create, End,
    Pipeline, DepthStencil, StencilRef2, StencilRef, DepthClip, DepthBias, BlendColor, Viewport, Scissor,
    Cull, Winding, FillMode,
    VBuffer, VBufferOffset, VBytes, VTexture, VSampler,
    FBuffer, FBufferOffset, FBytes, FTexture, FSampler,
    Draw, DrawIndexed, DrawIndexedIndirect,
};

struct alignas(16) Header {
    Op op;
    std::uint32_t size;     // whole record in bytes, multiple of 16
    EncoderSlot* slot;
};
static_assert(sizeof(Header) == 16);

struct ObjArgs { void* obj; std::uint64_t a; std::uint64_t b; };
struct U64x4 { std::uint64_t a, b, c, d; };
struct F32x4 { float a, b, c, d; };
struct BytesArgs { std::uint64_t index; std::uint64_t length; };
struct CreateArgs { void* commands; void* pass; };
struct DrawIndexedArgs {
    std::uint64_t prim, count, type;
    void* buffer;
    std::uint64_t offset, instances;
    std::int64_t base_vertex;
    std::uint64_t base_instance;
};
struct DrawIndirectArgs {
    std::uint64_t prim, type;
    void* buffer;
    std::uint64_t offset;
    void* indirect;
    std::uint64_t indirect_offset;
};

void* Retain(id obj) { return obj ? (__bridge_retained void*)obj : nullptr; }
void Release(void* obj) { if (obj) CFRelease(obj); }
template <class T> T Borrow(void* obj) { return (__bridge T)obj; }

class Replayer {
public:
    static Replayer& Get() {
        static Replayer* r = new Replayer();  // never destroyed: the thread outlives statics
        return *r;
    }

    template <class T>
    void Push(Op op, EncoderSlot* slot, const T& args, const void* extra = nullptr, std::size_t extra_len = 0) {
        const std::size_t body = sizeof(Header) + sizeof(T) + extra_len;
        const std::size_t size = (body + 15) & ~std::size_t{15};
        std::uint64_t h = write_cursor_;
        std::size_t off = static_cast<std::size_t>(h & (kCap - 1));
        std::size_t pad = (off + size > kCap) ? kCap - off : 0;
        if (h + size + pad - tail_cache_ > kCap) WaitForSpace(h, size + pad);
        if (pad) {
            auto* p = reinterpret_cast<Header*>(ring_ + off);
            p->op = Op::Pad;
            p->size = static_cast<std::uint32_t>(pad);
            p->slot = nullptr;
            h += pad;
            off = 0;
        }
        auto* hdr = reinterpret_cast<Header*>(ring_ + off);
        hdr->op = op;
        hdr->size = static_cast<std::uint32_t>(size);
        hdr->slot = slot;
        std::memcpy(ring_ + off + sizeof(Header), &args, sizeof(T));
        if (extra_len) std::memcpy(ring_ + off + sizeof(Header) + sizeof(T), extra, extra_len);
        write_cursor_ = h + size;
        ++records_;
        // Publish the state changes together with their draw. This avoids a
        // cross-core handoff for each texture, sampler and buffer offset.
        if (op == Op::Create || op == Op::Draw || op == Op::DrawIndexed || op == Op::DrawIndexedIndirect) {
            Publish();
        }
    }

    // Wait until the encode thread has replayed everything recorded so far.
    void Drain() {
        Publish();
        const std::uint64_t h = write_cursor_;
        if (tail_.load(std::memory_order_acquire) == h) return;
        const auto t0 = NowNs();
        for (int spin = 0; spin < 4000; ++spin) {
            if (tail_.load(std::memory_order_acquire) == h) {
                drain_ns_.fetch_add(NowNs() - t0, std::memory_order_relaxed);
                return;
            }
            CpuRelax();
        }
        for (;;) {
            drain_waiting_.store(true, std::memory_order_seq_cst);
            const std::uint64_t t = tail_.load(std::memory_order_seq_cst);
            if (t == h) break;
            tail_.wait(t, std::memory_order_seq_cst);
        }
        drain_waiting_.store(false, std::memory_order_relaxed);
        drain_ns_.fetch_add(NowNs() - t0, std::memory_order_relaxed);
    }

    DeferredEncodeStats Take() {
        DeferredEncodeStats s;
        s.records = records_;
        records_ = 0;
        s.encoders = encoders_.exchange(0, std::memory_order_relaxed);
        s.syncs = syncs_.exchange(0, std::memory_order_relaxed);
        s.drain_ns = drain_ns_.exchange(0, std::memory_order_relaxed);
        s.full_ns = full_ns_.exchange(0, std::memory_order_relaxed);
        s.replay_ns = replay_ns_.exchange(0, std::memory_order_relaxed);
        return s;
    }

    void CountEncoder() { encoders_.fetch_add(1, std::memory_order_relaxed); }
    void CountSync() { syncs_.fetch_add(1, std::memory_order_relaxed); }

private:
    static constexpr std::size_t kCap = std::size_t{1} << 22;  // 4 MiB

    Replayer() {
        ring_ = static_cast<std::uint8_t*>(std::aligned_alloc(64, kCap));
        std::thread([this] { Run(); }).detach();
    }

    void Publish() {
        head_.store(write_cursor_, std::memory_order_seq_cst);
        if (consumer_sleeping_.load(std::memory_order_seq_cst)) head_.notify_one();
    }

    // Producer-side: tail_cache_ is a stale lower bound of tail_, refreshed only when it says the
    // ring is full, so the producer does not pull the consumer's cache line on every record.
    void WaitForSpace(std::uint64_t h, std::size_t need) {
        tail_cache_ = tail_.load(std::memory_order_acquire);
        if (h + need - tail_cache_ <= kCap) return;
        Publish();
        const auto t0 = NowNs();
        while (h + need - tail_.load(std::memory_order_acquire) > kCap) {
            drain_waiting_.store(true, std::memory_order_seq_cst);
            const std::uint64_t t = tail_.load(std::memory_order_seq_cst);
            if (h + need - t <= kCap) break;
            tail_.wait(t, std::memory_order_seq_cst);
        }
        drain_waiting_.store(false, std::memory_order_relaxed);
        tail_cache_ = tail_.load(std::memory_order_acquire);
        full_ns_.fetch_add(NowNs() - t0, std::memory_order_relaxed);
    }

    void Run() {
        pthread_setname_np("armgt-encode");
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::uint64_t t = 0;
        for (;;) {
            std::uint64_t h = head_.load(std::memory_order_acquire);
            if (h == t) {
                bool got = false;
                for (std::uint32_t spin = 0, n = armgt_deferred_spin_live; spin < n; ++spin) {
                    CpuRelax();
                    h = head_.load(std::memory_order_acquire);
                    if (h != t) { got = true; break; }
                }
                if (!got) {
                    consumer_sleeping_.store(true, std::memory_order_seq_cst);
                    h = head_.load(std::memory_order_seq_cst);
                    if (h == t) head_.wait(t, std::memory_order_seq_cst);
                    consumer_sleeping_.store(false, std::memory_order_relaxed);
                    continue;
                }
            }
            @autoreleasepool {
                const auto t0 = NowNs();
                while (t != h) {
                    const std::size_t off = static_cast<std::size_t>(t & (kCap - 1));
                    const auto* hdr = reinterpret_cast<const Header*>(ring_ + off);
                    Execute(*hdr, ring_ + off + sizeof(Header));
                    t += hdr->size;
                    if (t == h) {
                        tail_.store(t, std::memory_order_seq_cst);
                        if (drain_waiting_.load(std::memory_order_seq_cst)) tail_.notify_all();
                        h = head_.load(std::memory_order_acquire);
                    }
                }
                replay_ns_.fetch_add(NowNs() - t0, std::memory_order_relaxed);
            }
        }
    }

    static void Execute(const Header& hdr, const std::uint8_t* body) {
        EncoderSlot* slot = hdr.slot;
        const auto obj = [&] { return *reinterpret_cast<const ObjArgs*>(body); };
        const auto u4 = [&] { return *reinterpret_cast<const U64x4*>(body); };
        __unsafe_unretained id<MTLRenderCommandEncoder> e = slot ? slot->real : nil;
        switch (hdr.op) {
        case Op::Pad: return;
        case Op::Create: {
            const auto a = *reinterpret_cast<const CreateArgs*>(body);
            id<MTLCommandBuffer> cb = Borrow<id<MTLCommandBuffer>>(a.commands);
            MTLRenderPassDescriptor* pass = Borrow<MTLRenderPassDescriptor*>(a.pass);
            slot->real = [cb renderCommandEncoderWithDescriptor:pass];
            if (!slot->real) {
                slot->failed = true;
                static std::atomic<int> logged{0};
                if (logged.fetch_add(1) < 8) {
                    std::fprintf(stderr, "[armgt-deferred-encode] could not create a render command encoder\n");
                }
            }
            Release(a.commands);
            Release(a.pass);
            return;
        }
        case Op::End:
            [e endEncoding];
            slot->real = nil;
            return;
        case Op::Pipeline: { auto a = obj(); [e setRenderPipelineState:Borrow<id<MTLRenderPipelineState>>(a.obj)]; Release(a.obj); return; }
        case Op::DepthStencil: { auto a = obj(); [e setDepthStencilState:Borrow<id<MTLDepthStencilState>>(a.obj)]; Release(a.obj); return; }
        case Op::StencilRef2: { auto a = u4(); [e setStencilFrontReferenceValue:uint32_t(a.a) backReferenceValue:uint32_t(a.b)]; return; }
        case Op::StencilRef: { auto a = u4(); [e setStencilReferenceValue:uint32_t(a.a)]; return; }
        case Op::DepthClip: { auto a = u4(); [e setDepthClipMode:MTLDepthClipMode(a.a)]; return; }
        case Op::DepthBias: { auto a = *reinterpret_cast<const F32x4*>(body); [e setDepthBias:a.a slopeScale:a.b clamp:a.c]; return; }
        case Op::BlendColor: { auto a = *reinterpret_cast<const F32x4*>(body); [e setBlendColorRed:a.a green:a.b blue:a.c alpha:a.d]; return; }
        case Op::Viewport: { [e setViewport:*reinterpret_cast<const MTLViewport*>(body)]; return; }
        case Op::Scissor: { [e setScissorRect:*reinterpret_cast<const MTLScissorRect*>(body)]; return; }
        case Op::Cull: { [e setCullMode:MTLCullMode(u4().a)]; return; }
        case Op::Winding: { [e setFrontFacingWinding:MTLWinding(u4().a)]; return; }
        case Op::FillMode: { [e setTriangleFillMode:MTLTriangleFillMode(u4().a)]; return; }
        case Op::VBuffer: { auto a = obj(); [e setVertexBuffer:Borrow<id<MTLBuffer>>(a.obj) offset:a.a atIndex:a.b]; Release(a.obj); return; }
        case Op::VBufferOffset: { auto a = u4(); [e setVertexBufferOffset:a.a atIndex:a.b]; return; }
        case Op::VBytes: {
            auto a = *reinterpret_cast<const BytesArgs*>(body);
            [e setVertexBytes:body + sizeof(BytesArgs) length:a.length atIndex:a.index];
            return;
        }
        case Op::VTexture: { auto a = obj(); [e setVertexTexture:Borrow<id<MTLTexture>>(a.obj) atIndex:a.a]; Release(a.obj); return; }
        case Op::VSampler: { auto a = obj(); [e setVertexSamplerState:Borrow<id<MTLSamplerState>>(a.obj) atIndex:a.a]; Release(a.obj); return; }
        case Op::FBuffer: { auto a = obj(); [e setFragmentBuffer:Borrow<id<MTLBuffer>>(a.obj) offset:a.a atIndex:a.b]; Release(a.obj); return; }
        case Op::FBufferOffset: { auto a = u4(); [e setFragmentBufferOffset:a.a atIndex:a.b]; return; }
        case Op::FBytes: {
            auto a = *reinterpret_cast<const BytesArgs*>(body);
            [e setFragmentBytes:body + sizeof(BytesArgs) length:a.length atIndex:a.index];
            return;
        }
        case Op::FTexture: { auto a = obj(); [e setFragmentTexture:Borrow<id<MTLTexture>>(a.obj) atIndex:a.a]; Release(a.obj); return; }
        case Op::FSampler: { auto a = obj(); [e setFragmentSamplerState:Borrow<id<MTLSamplerState>>(a.obj) atIndex:a.a]; Release(a.obj); return; }
        case Op::Draw: {
            auto a = u4();
            [e drawPrimitives:MTLPrimitiveType(a.a) vertexStart:a.b vertexCount:a.c instanceCount:a.d];
            return;
        }
        case Op::DrawIndexed: {
            auto a = *reinterpret_cast<const DrawIndexedArgs*>(body);
            [e drawIndexedPrimitives:MTLPrimitiveType(a.prim) indexCount:a.count indexType:MTLIndexType(a.type)
                         indexBuffer:Borrow<id<MTLBuffer>>(a.buffer) indexBufferOffset:a.offset
                       instanceCount:a.instances baseVertex:a.base_vertex baseInstance:a.base_instance];
            Release(a.buffer);
            return;
        }
        case Op::DrawIndexedIndirect: {
            auto a = *reinterpret_cast<const DrawIndirectArgs*>(body);
            [e drawIndexedPrimitives:MTLPrimitiveType(a.prim) indexType:MTLIndexType(a.type)
                         indexBuffer:Borrow<id<MTLBuffer>>(a.buffer) indexBufferOffset:a.offset
                      indirectBuffer:Borrow<id<MTLBuffer>>(a.indirect) indirectBufferOffset:a.indirect_offset];
            Release(a.buffer);
            Release(a.indirect);
            return;
        }
        }
    }

    std::uint8_t* ring_ = nullptr;
    alignas(64) std::atomic<std::uint64_t> head_{0};
    alignas(64) std::atomic<std::uint64_t> tail_{0};
    alignas(64) std::atomic<bool> consumer_sleeping_{false};
    std::atomic<bool> drain_waiting_{false};
    alignas(64) std::uint64_t tail_cache_ = 0;  // producer only
    std::uint64_t write_cursor_ = 0;
    std::uint64_t records_ = 0;                 // producer only
    alignas(64) std::atomic<std::uint64_t> encoders_{0}, syncs_{0}, drain_ns_{0}, full_ns_{0}, replay_ns_{0};
};

}  // namespace
}  // namespace armgt

using armgt::Op;

@interface ArmgtDeferredRenderEncoder : NSProxy {
@public
    armgt::EncoderSlot* _slot;
    BOOL _ended;
}
@end

@implementation ArmgtDeferredRenderEncoder

static inline armgt::Replayer& R() { return armgt::Replayer::Get(); }

- (void)armgt_obj:(Op)op obj:(id)obj a:(std::uint64_t)a b:(std::uint64_t)b {
    R().Push(op, _slot, armgt::ObjArgs{armgt::Retain(obj), a, b});
}
- (void)armgt_u4:(Op)op a:(std::uint64_t)a b:(std::uint64_t)b c:(std::uint64_t)c d:(std::uint64_t)d {
    R().Push(op, _slot, armgt::U64x4{a, b, c, d});
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)s { [self armgt_obj:Op::Pipeline obj:s a:0 b:0]; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)s { [self armgt_obj:Op::DepthStencil obj:s a:0 b:0]; }
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
    [self armgt_u4:Op::StencilRef2 a:f b:b c:0 d:0];
}
- (void)setStencilReferenceValue:(uint32_t)v { [self armgt_u4:Op::StencilRef a:v b:0 c:0 d:0]; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { [self armgt_u4:Op::DepthClip a:m b:0 c:0 d:0]; }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp {
    R().Push(Op::DepthBias, _slot, armgt::F32x4{bias, slope, clamp, 0});
}
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
    R().Push(Op::BlendColor, _slot, armgt::F32x4{r, g, b, a});
}
- (void)setViewport:(MTLViewport)v { R().Push(Op::Viewport, _slot, v); }
- (void)setScissorRect:(MTLScissorRect)r { R().Push(Op::Scissor, _slot, r); }
- (void)setCullMode:(MTLCullMode)m { [self armgt_u4:Op::Cull a:m b:0 c:0 d:0]; }
- (void)setFrontFacingWinding:(MTLWinding)w { [self armgt_u4:Op::Winding a:w b:0 c:0 d:0]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { [self armgt_u4:Op::FillMode a:m b:0 c:0 d:0]; }

- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self armgt_obj:Op::VBuffer obj:b a:o b:i]; }
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self armgt_u4:Op::VBufferOffset a:o b:i c:0 d:0]; }
- (void)setVertexBytes:(const void*)bytes length:(NSUInteger)len atIndex:(NSUInteger)i {
    R().Push(Op::VBytes, _slot, armgt::BytesArgs{i, len}, bytes, len);
}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { [self armgt_obj:Op::VTexture obj:t a:i b:0]; }
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self armgt_obj:Op::VSampler obj:s a:i b:0]; }
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self armgt_obj:Op::FBuffer obj:b a:o b:i]; }
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self armgt_u4:Op::FBufferOffset a:o b:i c:0 d:0]; }
- (void)setFragmentBytes:(const void*)bytes length:(NSUInteger)len atIndex:(NSUInteger)i {
    R().Push(Op::FBytes, _slot, armgt::BytesArgs{i, len}, bytes, len);
}
- (void)setFragmentTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { [self armgt_obj:Op::FTexture obj:t a:i b:0]; }
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self armgt_obj:Op::FSampler obj:s a:i b:0]; }

- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)c instanceCount:(NSUInteger)n {
    [self armgt_u4:Op::Draw a:p b:s c:c d:n];
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)c {
    [self armgt_u4:Op::Draw a:p b:s c:c d:1];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)c indexType:(MTLIndexType)t
                  indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)n
                   baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi {
    R().Push(Op::DrawIndexed, _slot, armgt::DrawIndexedArgs{p, c, t, armgt::Retain(b), o, n, bv, bi});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)c indexType:(MTLIndexType)t
                  indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)n {
    R().Push(Op::DrawIndexed, _slot, armgt::DrawIndexedArgs{p, c, t, armgt::Retain(b), o, n, 0, 0});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexCount:(NSUInteger)c indexType:(MTLIndexType)t
                  indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o {
    R().Push(Op::DrawIndexed, _slot, armgt::DrawIndexedArgs{p, c, t, armgt::Retain(b), o, 1, 0, 0});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)p indexType:(MTLIndexType)t indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
    R().Push(Op::DrawIndexedIndirect, _slot,
             armgt::DrawIndirectArgs{p, t, armgt::Retain(b), o, armgt::Retain(ib), io});
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    R().Push(Op::End, _slot, armgt::U64x4{});
    R().Drain();
}

// Everything else: let the encode thread catch up, then call the real encoder here.
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
    for (Protocol* proto : {@protocol(MTLRenderCommandEncoder), @protocol(MTLCommandEncoder)}) {
        for (BOOL required : {YES, NO}) {
            const auto desc = protocol_getMethodDescription(proto, sel, required, YES);
            if (desc.types) return [NSMethodSignature signatureWithObjCTypes:desc.types];
        }
    }
    R().Drain();
    return _slot->real ? [(NSObject*)_slot->real methodSignatureForSelector:sel] : nil;
}
- (void)forwardInvocation:(NSInvocation*)inv {
    R().CountSync();
    R().Drain();
    if (_slot->real) [inv invokeWithTarget:_slot->real];
}
- (BOOL)respondsToSelector:(SEL)sel {
    if (class_respondsToSelector(object_getClass(self), sel)) return YES;
    R().Drain();
    return _slot->real ? [(NSObject*)_slot->real respondsToSelector:sel] : NO;
}
- (BOOL)conformsToProtocol:(Protocol*)proto {
    return proto == @protocol(MTLRenderCommandEncoder) || proto == @protocol(MTLCommandEncoder);
}

- (void)dealloc {
    if (!_ended) [self endEncoding];
    delete _slot;
    _slot = nullptr;
}

@end

namespace armgt {

bool DeferredRenderEncodingEnabled() {
    static const bool init = [] {
        armgt_deferred_encode_live = EnvEnabled() ? 1u : 0u;
        if (const char* env = std::getenv("ARMGT_TRACE_LIVE_PERF"); env && std::strcmp(env, "0") != 0)
            std::fprintf(stderr, "[armgt-deferred-encode] live toggle at %p (u32, 0/1), spin at %p\n",
                         static_cast<void*>(const_cast<std::uint32_t*>(&armgt_deferred_encode_live)),
                         static_cast<void*>(const_cast<std::uint32_t*>(&armgt_deferred_spin_live)));
        return true;
    }();
    (void)init;
    return armgt_deferred_encode_live != 0;
}

id<MTLRenderCommandEncoder> MakeDeferredRenderEncoder(id<MTLCommandBuffer> commands,
                                                      MTLRenderPassDescriptor* pass) {
    if (!commands || !pass) return nil;
    ArmgtDeferredRenderEncoder* proxy = [ArmgtDeferredRenderEncoder alloc];
    proxy->_slot = new EncoderSlot();
    proxy->_ended = NO;
    auto& r = Replayer::Get();
    static std::once_flag announced;
    std::call_once(announced, [] { std::fprintf(stderr, "[armgt-deferred-encode] raster passes encode on the replay thread\n"); });
    r.CountEncoder();
    r.Push(Op::Create, proxy->_slot, CreateArgs{Retain(commands), Retain(pass)});
    return (id<MTLRenderCommandEncoder>)proxy;
}

DeferredEncodeStats TakeDeferredEncodeStats() {
    return Replayer::Get().Take();
}

}  // namespace armgt
