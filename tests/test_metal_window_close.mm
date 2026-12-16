#import "metal_window_delegate.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];
        if (![NSScreen mainScreen]) return 77;
        auto* window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 64, 64)
            styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
            backing:NSBackingStoreBuffered defer:NO];
        window.releasedWhenClosed = NO;
        auto* controller = [ArmGtWindowDelegate new];
        std::array<bool, 256> keys{};
        keys.fill(true);
        bool open = true;
        NSEventModifierFlags flags = NSEventModifierFlagShift;
        controller.isOpenFlag = &open;
        controller.heldKeys = &keys;
        controller.modifierFlagsPtr = &flags;
        [controller attachToWindow:window];
        if (NSApp.delegate != controller || window.delegate != controller) return 1;
        // Check the actual AppKit quit path. A premature exit(0) would
        // otherwise pass, so CTest also checks the final output marker.
        if (!std::strcmp(argv[1], "quit")) [NSApp terminate:nil];
        else if (!std::strcmp(argv[1], "close")) [window performClose:nil];
        else return 1;
        if (open || flags || std::ranges::any_of(keys, [](bool held) { return held; })) return 1;
        if ([controller windowShouldClose:window] ||
            [controller applicationShouldTerminate:NSApp] != NSTerminateCancel) return 1;
        [controller detachFromWindow:window];
        if (window.delegate || NSApp.delegate || controller.heldKeys || controller.isOpenFlag ||
            controller.modifierFlagsPtr) return 1;

        // An embedding host can own its own application delegate.
        auto* host = [ArmGtWindowDelegate new];
        NSApp.delegate = host;
        [controller attachToWindow:window];
        if (NSApp.delegate != host) return 1;
        [controller detachFromWindow:window];
        if (NSApp.delegate != host) return 1;
        NSApp.delegate = nil;
        [window close];
        std::puts("armGT main loop resumed and closed the window");
    }
    return 0;
}
