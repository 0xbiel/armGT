#pragma once

#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

// Scanning one small record header per stage can fault in gigabytes of shader
// payloads. Keep a disposable, contiguous copy of just those headers. Only a
// scan of the data file may trigger compaction or torn-tail recovery.
template <std::size_t Width>
class MetalStageIndex {
    using Header = std::array<std::byte, Width>;
    using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    static constexpr std::size_t kMaxHeaders = 524288;
    static_assert(sizeof(Header) == Width && kMaxHeaders * Width <= UINT32_MAX);

    struct Identity {
        std::uint64_t device, inode, bytes, modified, changed;
        bool operator==(const Identity&) const = default;
    };

    static std::optional<Identity> Identify(int fd) {
        struct stat st{};
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 4) return {};
        const auto ns = [](timespec t) { return t.tv_sec * 1000000000ull + t.tv_nsec; };
        return Identity{static_cast<std::uint64_t>(st.st_dev), st.st_ino,
                        static_cast<std::uint64_t>(st.st_size), ns(st.st_mtimespec), ns(st.st_ctimespec)};
    }

    Digest Checksum() const {
        Digest digest{};
        CC_SHA256(headers_.data(), static_cast<CC_LONG>(headers_.size() * Width), digest.data());
        return digest;
    }

    const std::string path_;
    const int fd_;
    std::optional<Identity> source_;
    std::vector<Header> headers_;
    std::size_t cursor_ = 0;
    bool loaded_ = false;

public:
    MetalStageIndex(const std::filesystem::path& data, int fd)
        : path_(data.string() + ".idx"), fd_(fd), source_(Identify(fd)) {}

    // Validate all sizes before handing out a single cached record. A stale
    // index, a missing index and an incomplete write all take the normal scan.
    template <class RecordBytes>
    bool Load(RecordBytes bytes) {
        if (!source_) return false;
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path_.c_str(), "rb"), &std::fclose);
        if (!file) return false;
        const auto size = Identify(::fileno(file.get()));
        constexpr std::size_t overhead = sizeof(Identity) + sizeof(Digest);
        if (!size || size->bytes <= overhead || (size->bytes - overhead) % Width ||
            (size->bytes - overhead) / Width > kMaxHeaders) return false;
        Identity stored{};
        if (std::fread(&stored, sizeof(stored), 1, file.get()) != 1 || stored != *source_) return false;
        headers_.resize((size->bytes - overhead) / Width);
        Digest digest{};
        const auto valid = [&] {
            if (std::fread(headers_.data(), Width, headers_.size(), file.get()) != headers_.size() ||
                std::fread(&digest, sizeof(digest), 1, file.get()) != 1 || digest != Checksum()) return false;
            auto remaining = source_->bytes - sizeof(std::uint32_t);
            for (const auto& header : headers_) {
                const auto n = bytes(header.data());
                if (!n || n > remaining) return false;
                remaining -= n;
            }
            return remaining == 0 && Identify(fd_) == source_;
        };
        loaded_ = valid();
        if (!loaded_) headers_.clear();
        return loaded_;
    }

    bool Next(void* out) {
        if (!loaded_ || cursor_ == headers_.size()) return false;
        std::memcpy(out, headers_[cursor_++].data(), Width);
        return true;
    }

    void Add(const void* data) {
        if (loaded_ || !source_) return;
        if (headers_.size() == kMaxHeaders) {
            source_.reset();
            return;
        }
        std::memcpy(headers_.emplace_back().data(), data, Width);
    }

    void Save() const {
        if (loaded_ || !source_ || headers_.empty() || Identify(fd_) != source_) return;
        auto tmp = path_ + ".XXXXXX";
        const int fd = ::mkstemp(tmp.data());
        if (fd < 0) return;
        if (auto* out = ::fdopen(fd, "wb")) {
            const auto digest = Checksum();
            const bool ok = std::fwrite(&*source_, sizeof(Identity), 1, out) == 1 &&
                            std::fwrite(headers_.data(), Width, headers_.size(), out) == headers_.size() &&
                            std::fwrite(&digest, sizeof(digest), 1, out) == 1;
            if (std::fclose(out) == 0 && ok && ::rename(tmp.c_str(), path_.c_str()) == 0) return;
        } else {
            ::close(fd);
        }
        ::unlink(tmp.c_str());
    }
};

} // namespace armgt
