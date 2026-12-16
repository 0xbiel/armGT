#include "metal_direct_image_view.h"
#include "metal_direct_cube.h"
#include "metal_guest_texture_upload.h"

namespace armgt {
namespace {
using Kind = direct::ImageKind;

std::optional<MTLTextureType> NativeType(Kind kind) {
    switch (kind) {
    case Kind::D2: return MTLTextureType2D;
    case Kind::D2Array: return MTLTextureType2DArray;
    case Kind::D3: return MTLTextureType3D;
    case Kind::D2MS: return MTLTextureType2DMultisample;
    case Kind::Cube: return MTLTextureTypeCube;
    case Kind::CubeArray: return MTLTextureTypeCubeArray;
    default: return std::nullopt;
    }
}

bool Channels(MTLTextureSwizzleChannels actual, const MetalDirectImageShape& expected) {
    constexpr std::array map{MTLTextureSwizzleZero, MTLTextureSwizzleOne, MTLTextureSwizzleRed,
                             MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha};
    const std::array channels{actual.red, actual.green, actual.blue, actual.alpha};
    for (std::size_t j = 0; j < channels.size(); ++j) {
        const auto k = static_cast<unsigned>(expected.swizzle[j]);
        if (k >= map.size() || channels[j] != map[k]) return false;
    }
    return true;
}

bool Shape(id<MTLTexture> t, const MetalDirectImageShape& s, MTLTextureType type,
           std::uint32_t layers, bool sparse_depth = false, bool bgra = false) {
    const auto format = !bgra ? MetalGuestTexturePixelFormat(s.format) :
        s.format == MetalGuestTextureFormat::Rgb10a2Unorm ? MTLPixelFormatBGR10A2Unorm :
        s.format == MetalGuestTextureFormat::Rgba8Srgb ? MTLPixelFormatBGRA8Unorm_sRGB : MTLPixelFormatBGRA8Unorm;
    if (!t || format == MTLPixelFormatInvalid || t.pixelFormat != format || t.textureType != type ||
        !(t.usage & MTLTextureUsageShaderRead) || t.isFramebufferOnly ||
        bool(t.isSparse) != sparse_depth ||
        t.width != s.width || t.height != s.height || t.depth != s.depth ||
        t.sampleCount != s.samples || t.mipmapLevelCount != s.levels || t.arrayLength != layers ||
        !Channels(t.swizzle, s)) return false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
        if (t.minLOD != 0.0f) return false;
    }
#endif
    return true;
}

} // namespace

bool MatchesMetalDirectImageView(id<MTLTexture> view, const MetalDirectImageRequirement& req) {
    if (req.first_cube_only && !req.UploadLayers()) return false;
    const auto type = NativeType(req.native.kind);
    // Only a live, independently residency-checked D16 PRT may have a
    // sparse allocation. PRT color views use fully populated dense uploads.
    const bool sparse_depth = req.prt && req.comparison &&
        req.native.format == MetalGuestTextureFormat::Depth16 &&
        req.native.kind == Kind::D2 && ((req.words[3] >> 20) & 31) == 6;
    return type && Shape(view, req.native, *type, req.native.layers, sparse_depth);
}

bool MatchesMetalDirectBgraColorView(id<MTLTexture> view, id<MTLTexture> producer,
                                      const MetalDirectImageRequirement& req) {
    using F = MetalGuestTextureFormat;
    using S = MetalGuestSwizzle;
    auto s = req.native;
    if (!view || !producer || view.device != producer.device || producer.isSparse ||
        producer.textureType != MTLTextureType2D || producer.arrayLength != 1 || producer.sampleCount != 1 ||
        producer.width < s.width || producer.height < s.height ||
        req.prt || req.status || req.comparison || req.first_cube_only || req.first_layer ||
        req.backing != MetalGuestTextureType::Texture2D || req.backing_layers != 1 ||
        s.kind != Kind::D2 || s.scalar != direct::ImageScalar::Float ||
        s.levels != 1 || s.layers != 1 || s.samples != 1 || s.depth != 1) return false;
    if (s.format == F::Rgb10a2Unorm) {
        if (producer.pixelFormat != MTLPixelFormatBGR10A2Unorm) return false;
    } else if ((s.format != F::Rgba8Unorm && s.format != F::Rgba8Srgb) ||
               (producer.pixelFormat != MTLPixelFormatBGRA8Unorm &&
                producer.pixelFormat != MTLPixelFormatBGRA8Unorm_sRGB)) return false;
    // MakeGuestColorSampleView swaps only R/B selectors when Metal storage
    // is BGRA. Numeric constants, alpha and the sRGB transfer stay intact.
    for (auto& c : s.swizzle) {
        if (c == S::Red) c = S::Blue;
        else if (c == S::Blue) c = S::Red;
    }
    return Shape(view,s,MTLTextureType2D,1,false,true);
}

id<MTLTexture> MakeMetalDirectImageView(id<MTLTexture> backing, const MetalDirectImageRequirement& req) {
    if (MatchesMetalDirectImageView(backing, req)) return backing;
    const auto& s = req.native;
    const auto layers = req.UploadLayers();
    if ((s.kind != Kind::Cube && s.kind != Kind::CubeArray) ||
        req.backing != MetalGuestTextureType::Texture2DArray ||
        s.width != s.height || s.depth != 1 || s.samples != 1 || !s.layers ||
        (s.kind == Kind::Cube && s.layers != 1) ||
        req.first_layer % 6 || layers != 6ull * s.layers ||
        !Shape(backing, s, MTLTextureType2DArray, layers) ||
        backing.parentRelativeSlice % 6 || !(backing.usage & MTLTextureUsagePixelFormatView))
        return nil;
    const auto target = s.kind == Kind::Cube ? MTLTextureTypeCube : MTLTextureTypeCubeArray;
    auto view = [backing newTextureViewWithPixelFormat:backing.pixelFormat
                                          textureType:target
                                               levels:NSMakeRange(0, s.levels)
                                               slices:NSMakeRange(0, layers)
                                              swizzle:backing.swizzle];
    return MatchesMetalDirectImageView(view, req) ? view : nil;
}

id<MTLTexture> MakeMetalDirectComputeCubeView(id<MTLTexture> backing, const MetalGuestTexture& image) {
    if (!MetalDirectCubeBacking(image) || image.layers != 6 || image.guest_first_layer ||
        image.repack_11_11_10 || image.mips.size() != 9 || image.mips.front().width != 256) return nil;
    MetalDirectImageRequirement req{};
    req.backing = image.type;
    req.backing_layers = image.layers;
    req.native = {direct::ImageKind::Cube, direct::ImageScalar::Float, image.format,
                  image.swizzle, 256, 256, 1, 9, 1, 1};
    return MakeMetalDirectImageView(backing, req);
}

} // namespace armgt
