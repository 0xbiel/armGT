#pragma once

#include <atomic>

namespace armgt {

// Standalone setup path. It never imports game descriptors or opens a display.
int PrepareMetalShaders(int argc, char** argv, const std::atomic<bool>& stop);

} // namespace armgt
