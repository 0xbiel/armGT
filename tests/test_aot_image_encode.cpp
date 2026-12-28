// Standalone service test. No renderer or game files needed.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "aot_image_encode.hpp"
#include "test_check.hpp"
#include <map>
#include <string>
using namespace armgt::aot;

static std::map<std::string, Service> services;
namespace armgt::aot {
bool register_nid_service(const char* nid, Service f) { return services.emplace(nid, f).second; }
}
template <class... T>
static int32_t run(const char* nid, T... values) {
    ThreadState cpu{};
    const uint64_t args[] = {(uint64_t)values...};
    static constexpr int registers[] = {DI, SI, DX, CX};
    for (size_t i = 0; i < std::size(args); ++i) cpu.gpr[registers[i]] = args[i];
    ServiceCall call{cpu, nid};
    ARMGT_CHECK(services.at(nid)(call));
    return int32_t(cpu.gpr[AX]);
}

int main() {
    using namespace image_encode;
    registerServices();
    ARMGT_CHECK(services.size() == 8);
    constexpr uint32_t W = 61, H = 40, pitch = W * 4 + 12;
    std::vector<uint8_t> image(pitch * H, 0xee), out(200000, 0xcd);
    for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x) {
        uint8_t* p = &image[y * pitch + x * 4];
        p[0] = x * 4; p[1] = y * 6; p[2] = 90; p[3] = x + y;
    }
    alignas(16) uint8_t memory[kMemorySize]; void* handle = nullptr; Output result{};
    PngCreate create{16, 0, W, 4};
    ARMGT_CHECK(run("9030RnBDoh4", &create) == int(kMemorySize));
    ARMGT_CHECK(run("7aGTPfrqT9s", &create, memory, kMemorySize - 1, &handle) == kPngInvalidSize);
    ARMGT_CHECK(run("7aGTPfrqT9s", &create, memory, kMemorySize, &handle) == 0 && handle);
    for (int bgr = 0; bgr < 2; ++bgr) for (int color : {3, 19}) {
        std::fill(out.begin(), out.end(), 0xcd);
        PngParam p{image.data(), out.data(), uint32_t(image.size()), uint32_t(out.size() - 1), W, H, pitch,
                   uint16_t(bgr), uint16_t(color), 8, 0, 15, 5};
        const int size = run("xgDjJKpcyHo", handle, &p, &result);
        ARMGT_CHECK(size > 100 && result.size == uint32_t(size) && result.height == H && out[size] == 0xcd);
        int w, h, n; uint8_t* d = stbi_load_from_memory(out.data(), size, &w, &h, &n, 4);
        ARMGT_CHECK(d && w == int(W) && h == int(H) && n == (color == 3 ? 3 : 4));
        for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x) {
            const uint8_t *s = &image[y * pitch + x * 4], *q = d + (y * W + x) * 4;
            ARMGT_CHECK(q[bgr ? 2 : 0] == s[0] && q[1] == s[1] && q[bgr ? 0 : 2] == s[2] && q[3] == (color == 3 ? 255 : s[3]));
        }
        stbi_image_free(d);
        // The buffer is never overrun, and a short source is refused.
        p.png_size = size - 1; ARMGT_CHECK(run("xgDjJKpcyHo", handle, &p, &result) == kPngOverflow);
        p.png_size = size; ARMGT_CHECK(run("xgDjJKpcyHo", handle, &p, &result) == size);
        p.image_size = pitch * (H - 1) + W * 4 - 1; ARMGT_CHECK(run("xgDjJKpcyHo", handle, &p, &result) == kPngInvalidSize);
        p.image_size = image.size(); p.bit_depth = 16; ARMGT_CHECK(run("xgDjJKpcyHo", handle, &p, &result) == kPngInvalidParam);
    }
    ARMGT_CHECK(run("RUrWdwTWZy8", handle) == 0 && run("RUrWdwTWZy8", handle) == kPngInvalidHandle);
    ARMGT_CHECK(run("xgDjJKpcyHo", handle, nullptr, nullptr) == kPngInvalidHandle);

    JpegCreate jc{8, 0};
    ARMGT_CHECK(run("o6ZgXfFdWXQ", &jc) == int(kMemorySize));
    ARMGT_CHECK(run("K+rocojkr-I", &jc, memory, kMemorySize, &handle) == 0);
    int best = 0;
    for (int bgr = 0; bgr < 2; ++bgr) for (int compression : {1, 200}) {
        JpegParam p{image.data(), out.data(), uint32_t(image.size()), uint32_t(out.size()), W, H, pitch,
                    uint16_t(bgr), 0, 1, 1, uint8_t(compression), 0};
        ARMGT_CHECK(run("QbrU0cUghEM", handle, &p, &result) == 0 && result.height == H);
        if (compression == 1) best = result.size; else ARMGT_CHECK(int(result.size) < best);
        int w, h, n; uint8_t* d = stbi_load_from_memory(out.data(), result.size, &w, &h, &n, 3);
        ARMGT_CHECK(d && w == int(W) && h == int(H));
        if (compression == 1) for (uint32_t y = 0; y < H; ++y) for (uint32_t x = 0; x < W; ++x) {
            const uint8_t *s = &image[y * pitch + x * 4], *q = d + (y * W + x) * 3;
            ARMGT_CHECK(abs(q[bgr ? 2 : 0] - s[0]) < 9 && abs(q[1] - s[1]) < 9 && abs(q[bgr ? 0 : 2] - s[2]) < 9);
        }
        stbi_image_free(d);
        p.jpeg_size = result.size - 1; ARMGT_CHECK(run("QbrU0cUghEM", handle, &p, &result) == kJpegOverflow);
    }
    ARMGT_CHECK(run("j1LyMdaM+C0", handle) == 0 && run("j1LyMdaM+C0", handle) == kJpegInvalidHandle);
    std::puts("image encode ok");
}
