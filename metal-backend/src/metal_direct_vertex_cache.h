#pragma once

#include "armgt/direct/build_cache.hpp"
#include "metal_direct.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <optional>

namespace armgt::metal {

inline bool CombineDirectStages() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_COMBINE_STAGES");
        return flag && std::strcmp(flag,"1")==0;
    }();
    return enabled;
}

inline MetalDirectFunctions LoadDirectVertexStages(id<MTLDevice> device, const MetalDirectAir& vs,
    const MetalDirectAir* ps, std::size_t budget, std::string& error) {
    if (ps) {
        const auto pair = TryMetalDirectCombined(device,vs,*ps,budget);
        if (pair.vertex && pair.fragment) return pair;
    }
    return {LoadMetalDirectFunction(device,vs,error),nil};
}

// The worker borrows the same native inputs and digests used for the PSO.
// A joint library can supply both functions under its existing reservation.
class DirectVertexLoad {
    friend class DirectPipelineCache;
    using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    struct Key {
        std::uintptr_t device{};
        Digest digest{};
        auto operator<=>(const Key&) const = default;
    };
    struct Fragment {
        Digest key;
        id<MTLFunction> function;
    };
    struct Entry {
        id<MTLFunction> function = nil;
        std::optional<Fragment> fragment;
    };
    using Pool = direct::BuildCache<Key, Entry>;

    Pool& pool_;
    const Key key_;
    const MetalDirectAir* const source_;
    const Digest* const fragment_key_;
    // Keep both backing libraries charged through the entire PSO build.
    mutable Pool::Result pinned_, peer_;

    DirectVertexLoad(Pool& pool, std::uintptr_t device, const Digest& digest,
                     const MetalDirectAir* vs, const Digest* fragment_key)
        : pool_(pool), key_{device,digest}, source_(vs), fragment_key_(fragment_key) {}

public:
    DirectVertexLoad(const DirectVertexLoad&) = delete;

    // A combined library may be retained by the cached vertex even if
    // the PSO later fails. Reserve the larger of its admission limit and
    // the canonical vertex input size. 192 floors fit in the 32 MiB pool.
    static constexpr std::size_t kJointFloor = 160u << 10;

    MetalDirectFunctions GetStages(id<MTLDevice> device, const MetalDirectAir& vs,
                                   const MetalDirectAir* ps, std::string& error) const {
        if (&vs != source_ || !device ||
            key_.device != reinterpret_cast<std::uintptr_t>((__bridge void*)device)) {
            error = "Direct vertex request changed";
            return {};
        }
        const auto bytes = vs.ir.size() + vs.entry_point.size();
        const auto charge = ps ? std::max(bytes,kJointFloor) : bytes;
        Pool::Lookup where{};
        id<MTLFunction> local = nil;
        pinned_ = pool_.Get(key_,charge,[&]() -> Pool::Result {
            const auto pair = LoadDirectVertexStages(device,vs,ps,charge,error);
            const auto fn = pair.vertex;
            if (!fn || fn.functionType != MTLFunctionTypeVertex || fn.device != device) return {};
            local = pair.fragment;
            auto entry = std::make_shared<Entry>();
            entry->function = fn;
            if (local && fragment_key_) entry->fragment = Fragment{*fragment_key_, local};
            return entry;
        }, &where);
        if (pinned_) return {pinned_->function,local};
        // When the reservation does not fit, retain the ordinary VS-only
        // admission path. No partial stage can escape a failed build.
        if (where == Pool::Lookup::Capacity && charge > bytes)
            return GetStages(device,vs,nullptr,error);
        if (error.empty()) error = where == Pool::Lookup::Capacity
            ? "Direct vertex cache at capacity" : "Direct vertex function build failed";
        return {};
    }

    // A vertex hit alone says nothing about the requested fragment. Match
    // its complete AIR digest on this device, including across vertex keys.
    // The PSO still validates its own layout, bindings and reflection.
    id<MTLFunction> FindFragment(id<MTLDevice> device) const {
        if (!fragment_key_ || !pinned_ || !device ||
            key_.device != reinterpret_cast<std::uintptr_t>((__bridge void*)device)) return nil;
        const auto matches = [&](const Entry& entry) {
            return entry.fragment && entry.fragment->key == *fragment_key_;
        };
        peer_ = matches(*pinned_) ? pinned_ : pool_.PinReadyIf([&](const Key& key, const Entry& entry) {
            return key.device == key_.device && matches(entry);
        });
        if (!peer_) return nil;
        const auto fn = peer_->fragment->function;
        if (fn.device != device || fn.functionType != MTLFunctionTypeFragment) return nil;
        if (TraceDirect())
            std::fprintf(stderr, "[armgt-direct-fragment-cache] hit=1 same_vertex=%u\n",
                         unsigned(peer_ == pinned_));
        return fn;
    }

    id<MTLFunction> Get(id<MTLDevice> device, const MetalDirectAir& vs, std::string& error) const {
        return GetStages(device,vs,nullptr,error).vertex;
    }
};

} // namespace armgt::metal
