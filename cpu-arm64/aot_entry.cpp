// Thin executable entry linked with the AOT guest objects; delegates to libarmgt_runtime.dylib.
#include "aot_runtime_api.hpp"

#include <array>
#include <iterator>

using armgt::aot::SyncOp;
#include "aot_image.inc"

int main(int argc, char** argv) {
    static const AotImageDesc desc{
        targets,
        std::size(targets),
        direct_memory_size,
        guard_address,
        executable_base,
        tls_templates.data(),
        tls_templates.size(),
        segments.data(),
        segments.size(),
        images.data(),
        images.size(),
        startup.data(),
        startup.size(),
        imports.data(),
        imports.size(),
    };
    return armgt_aot_main(argc, argv, &desc);
}
