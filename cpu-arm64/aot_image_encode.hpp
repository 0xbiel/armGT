// libScePngEnc and libSceJpegEnc. GT7 uses them for livery, showroom and photo thumbnails.
#pragma once
#include "aot_services.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <zlib.h>

namespace armgt::aot::image_encode {
inline unsigned char* deflate(unsigned char* data, int size, int* out_size, int level) {
    uLongf capacity = compressBound(static_cast<uLong>(size));
    auto* out = static_cast<unsigned char*>(std::malloc(capacity));
    if (!out || capacity > INT_MAX || compress2(out, &capacity, data, static_cast<uLong>(size), std::clamp(level, 1, 9)) != Z_OK) {
        std::free(out);
        return nullptr;
    }
    *out_size = static_cast<int>(capacity);
    return out;
}
} // namespace armgt::aot::image_encode

#define STBIW_ZLIB_COMPRESS armgt::aot::image_encode::deflate
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "stb_image_write.h"
#pragma clang diagnostic pop

namespace armgt::aot::image_encode {
constexpr int32_t kPngInvalidAddress = int32_t(0x80690101u), kPngInvalidSize = int32_t(0x80690102u),
                  kPngInvalidParam = int32_t(0x80690103u), kPngInvalidHandle = int32_t(0x80690104u),
                  kPngOverflow = int32_t(0x80690110u), kPngFatal = int32_t(0x80690120u);
constexpr int32_t kJpegInvalidAddress = int32_t(0x80650101u), kJpegInvalidSize = int32_t(0x80650102u),
                  kJpegInvalidParam = int32_t(0x80650103u), kJpegInvalidHandle = int32_t(0x80650104u),
                  kJpegOverflow = int32_t(0x80650110u), kJpegFatal = int32_t(0x80650120u);
constexpr uint32_t kMemorySize = 256, kPngTag = 0x676e7041, kJpegTag = 0x67704a41, kMaxSide = 16384;

struct Output { uint32_t size, height; };
struct PngCreate { uint32_t size, attribute, max_width, max_filters; };
struct PngParam {
    const uint8_t* image; uint8_t* png;
    uint32_t image_size, png_size, width, height, pitch;
    uint16_t pixel_format, color_space, bit_depth, clut_count, filter, level;
};
static_assert(sizeof(PngParam) == 48);
struct JpegCreate { uint32_t size, attribute; };
struct JpegParam {
    const uint8_t* image; uint8_t* jpeg;
    uint32_t image_size, jpeg_size, width, height, pitch;
    uint16_t pixel_format, mode, color_space;
    uint8_t sampling, compression;
    int32_t restart;
};
static_assert(sizeof(JpegParam) == 48);

// Copy to tightly packed RGB(A). `from` and `to` are bytes per pixel.
inline bool pack(const uint8_t* image, uint64_t size, uint32_t width, uint32_t height, uint32_t pitch,
                 int from, int to, bool bgr, std::vector<uint8_t>& out) {
    const uint64_t row = uint64_t(width) * from;
    if (!width || !height || width > kMaxSide || height > kMaxSide || pitch < row ||
        uint64_t(pitch) * (height - 1) + row > size) return false;
    out.resize(size_t(width) * height * to);
    uint8_t* d = out.data();
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* s = image + size_t(y) * pitch;
        for (uint32_t x = 0; x < width; ++x, s += from, d += to) {
            d[0] = s[bgr ? 2 : 0];
            d[1] = s[1];
            d[2] = s[bgr ? 0 : 2];
            if (to == 4) d[3] = s[3];
        }
    }
    return true;
}

template <uint32_t tag>
inline bool valid(const void* handle) {
    return handle && !(reinterpret_cast<uintptr_t>(handle) & 3) && *static_cast<const uint32_t*>(handle) == tag;
}

ARMGT_SERVICE(pngQuery) {
    const auto* p = call.pointer<const PngCreate>(0);
    if (!p) call.status(kPngInvalidAddress);
    else if (p->attribute || !p->max_width || p->max_width > 1000000) call.status(kPngInvalidParam);
    else call.result(kMemorySize);
    return true;
}
ARMGT_SERVICE(pngCreate) {
    const auto* p = call.pointer<const PngCreate>(0);
    auto* memory = call.pointer<uint32_t>(1);
    auto** out = call.pointer<void*>(3);
    if (!p || !memory || !out) call.status(kPngInvalidAddress);
    else if (uint32_t(call.arg(2)) < kMemorySize) call.status(kPngInvalidSize);
    else { *memory = kPngTag; *out = memory; call.result(0); }
    return true;
}
ARMGT_SERVICE(pngDelete) {
    auto* handle = call.pointer<uint32_t>(0);
    if (!valid<kPngTag>(handle)) call.status(kPngInvalidHandle);
    else { *handle = 0; call.result(0); }
    return true;
}
ARMGT_SERVICE(pngEncode) {
    const auto* p = call.pointer<const PngParam>(1);
    auto* output = call.pointer<Output>(2);
    if (!valid<kPngTag>(call.pointer<uint32_t>(0))) { call.status(kPngInvalidHandle); return true; }
    if (!p || !p->image || !p->png) { call.status(kPngInvalidAddress); return true; }
    const bool alpha = p->color_space == 19;
    // GT7 only asks for 8-bit RGB and RGBA, from 32-bit pixels.
    if (p->pixel_format > 1 || (!alpha && p->color_space != 3) || p->bit_depth != 8 || p->clut_count) {
        std::fprintf(stderr, "[armgt-png] Unsupported format=%u color=%u depth=%u clut=%u\n",
                     p->pixel_format, p->color_space, p->bit_depth, p->clut_count);
        call.status(kPngInvalidParam);
        return true;
    }
    std::vector<uint8_t> pixels;
    const int channels = alpha ? 4 : 3;
    if (!pack(p->image, p->image_size, p->width, p->height, p->pitch, 4, channels, p->pixel_format == 1, pixels)) {
        call.status(kPngInvalidSize);
        return true;
    }
    int size = 0;
    std::unique_ptr<uint8_t, decltype(&std::free)> png(
        stbi_write_png_to_mem(pixels.data(), int(p->width) * channels, int(p->width), int(p->height), channels, &size), std::free);
    if (!png || size <= 0) { call.status(kPngFatal); return true; }
    if (uint32_t(size) > p->png_size) { call.status(kPngOverflow); return true; }
    std::memcpy(p->png, png.get(), size_t(size));
    if (output) *output = {uint32_t(size), p->height};
    call.result(uint32_t(size));
    return true;
}

ARMGT_SERVICE(jpegQuery) {
    const auto* p = call.pointer<const JpegCreate>(0);
    if (!p) call.status(kJpegInvalidAddress);
    else if (p->attribute) call.status(kJpegInvalidParam);
    else call.result(kMemorySize);
    return true;
}
ARMGT_SERVICE(jpegCreate) {
    const auto* p = call.pointer<const JpegCreate>(0);
    auto* memory = call.pointer<uint32_t>(1);
    auto** out = call.pointer<void*>(3);
    if (!p || !memory || !out) call.status(kJpegInvalidAddress);
    else if (uint32_t(call.arg(2)) < kMemorySize) call.status(kJpegInvalidSize);
    else { *memory = kJpegTag; *out = memory; call.result(0); }
    return true;
}
ARMGT_SERVICE(jpegDelete) {
    auto* handle = call.pointer<uint32_t>(0);
    if (!valid<kJpegTag>(handle)) call.status(kJpegInvalidHandle);
    else { *handle = 0; call.result(0); }
    return true;
}
ARMGT_SERVICE(jpegEncode) {
    const auto* p = call.pointer<const JpegParam>(1);
    auto* output = call.pointer<Output>(2);
    if (!valid<kJpegTag>(call.pointer<uint32_t>(0))) { call.status(kJpegInvalidHandle); return true; }
    if (!p || !p->image || !p->jpeg) { call.status(kJpegInvalidAddress); return true; }
    if (p->pixel_format > 1) {
        std::fprintf(stderr, "[armgt-jpeg] Encode: unsupported format=%u color=%u %ux%u pitch=%u size=%u\n",
                     p->pixel_format, p->color_space, p->width, p->height, p->pitch, p->image_size);
        call.status(kJpegInvalidParam);
        return true;
    }
    std::vector<uint8_t> pixels, jpeg;
    if (!pack(p->image, p->image_size, p->width, p->height, p->pitch, 4, 3, p->pixel_format == 1, pixels)) {
        call.status(kJpegInvalidSize);
        return true;
    }
    // Sony counts compression up from 1 to 255; stb wants quality down from 100.
    const int quality = std::clamp(100 - (int(p->compression) - 1) * 100 / 255, 1, 100);
    const int ok = stbi_write_jpg_to_func([](void* out, void* data, int size) {
        auto* bytes = static_cast<uint8_t*>(data);
        auto* v = static_cast<std::vector<uint8_t>*>(out);
        v->insert(v->end(), bytes, bytes + size);
    }, &jpeg, int(p->width), int(p->height), 3, pixels.data(), quality);
    if (!ok || jpeg.empty()) { call.status(kJpegFatal); return true; }
    if (jpeg.size() > p->jpeg_size) { call.status(kJpegOverflow); return true; }
    std::memcpy(p->jpeg, jpeg.data(), jpeg.size());
    if (output) *output = {uint32_t(jpeg.size()), p->height};
    call.result(0);
    return true;
}

inline void registerServices() {
    register_nid_service("9030RnBDoh4", pngQuery);
    register_nid_service("7aGTPfrqT9s", pngCreate);
    register_nid_service("xgDjJKpcyHo", pngEncode);
    register_nid_service("RUrWdwTWZy8", pngDelete);
    register_nid_service("o6ZgXfFdWXQ", jpegQuery);
    register_nid_service("K+rocojkr-I", jpegCreate);
    register_nid_service("QbrU0cUghEM", jpegEncode);
    register_nid_service("j1LyMdaM+C0", jpegDelete);
}
} // namespace armgt::aot::image_encode
