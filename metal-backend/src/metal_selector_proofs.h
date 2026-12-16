#pragma once

#include "armgt/metal_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <unordered_map>

namespace armgt {

// Pin code that is still needed for exact comparisons. A profile can be
// compacted or released after the pipeline has been created.
template <typename Result>
class MetalSelectorProofs {
public:
    template <typename Prove>
    std::optional<Result> Lookup(const MetalShaderWords& code, std::uint64_t hash,
                                 std::uint32_t first, std::uint32_t second, Prove prove) {
        const Key key{code, hash, first, second};
        {
            std::shared_lock lock(mutex_);
            if (const auto it = results_.find(key); it != results_.end()) return it->second;
        }
        auto result = prove(code, first, second);
        std::unique_lock lock(mutex_);
        if (results_.size() < 16384) results_.try_emplace(key, result);
        return result;
    }

    void Clear() {
        std::unique_lock lock(mutex_);
        results_.clear();
    }

private:
    struct Key {
        MetalShaderWords code;
        std::uint64_t hash;
        std::uint32_t first, second;
        bool operator==(const Key& other) const {
            return hash == other.hash && first == other.first && second == other.second &&
                   code == other.code;
        }
    };
    struct Hash {
        std::size_t operator()(const Key& k) const {
            return k.hash ^ (std::uint64_t{k.code.size()} << 32) ^ (std::uint64_t{k.first} << 16) ^ k.second;
        }
    };
    std::shared_mutex mutex_;
    std::unordered_map<Key, std::optional<Result>, Hash> results_;
};

} // namespace armgt
