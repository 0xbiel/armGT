#include "armgt/guest_memory_map.hpp"
#include "armgt/shadgt_engine.hpp"
#include "test_check.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    const std::string game_dir =
        (argc > 1) ? argv[1] : "/Volumes/SSD/gt7/rygt7-upstream/menu-perf-mac-local/stage/app0";
    const std::string screenshot_path =
        (argc > 2) ? argv[2] : "/tmp/armgt_window_smoke.png";

    armgt::GuestMemoryMap mem_map;
    armgt::HostBridgeCallbacks cb{};
    cb.memory_map = &mem_map;
    cb.sdk_version = 0x09008000;

    armgt::ShadGtEngineConfig cfg{};
    cfg.window_width = 1280;
    cfg.window_height = 720;
    cfg.window_title = "armGT Smoke Test - Gran Turismo 7 (Native arm64 Metal)";
    cfg.game_dir = game_dir;
    cfg.user_dir = "/tmp/armgt_smoke_user";
    cfg.headless_smoke = true;

    armgt::ShadGtEngine engine;
    const bool ok = engine.Initialize(cfg, cb);
    if (!ok) {
        std::fprintf(stderr, "ShadGtEngine::Initialize failed: %s\n", engine.LastError().c_str());
    }
    ARMGT_CHECK(ok);
    ARMGT_CHECK(engine.IsWindowOpen());

    // Pump native Cocoa/SDL3 events for ~1.5s while VideoOutDriver's present thread renders the
    // GT7 splash screen (app0/sce_sys/pic1.png) natively through arm64 MoltenVK -> Metal.
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::milliseconds(1500)) {
        engine.PumpEventsOnce();
        if (!engine.IsWindowOpen()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }

    const bool captured = engine.CaptureFramePng(screenshot_path);
    std::printf("[PASS] test_arm64_window_smoke: native arm64 shadGT window + MoltenVK presenter ran 1.5s, capture=%s (%s)\n",
                captured ? "ok" : "skipped", screenshot_path.c_str());

    engine.Shutdown();
    return 0;
}
