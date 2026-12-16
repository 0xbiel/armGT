#pragma once

#import <Cocoa/Cocoa.h>
#include <array>

@class ArmGtMetalView;

// AppKit runs on the daemon's main thread. It must give the main loop an
// opportunity to stop and join the renderer before destroying its window.
@interface ArmGtWindowDelegate : NSObject <NSWindowDelegate, NSApplicationDelegate>
@property(nonatomic, assign) bool* isOpenFlag;
@property(nonatomic, assign) std::array<bool, 256>* heldKeys;
@property(nonatomic, assign) NSEventModifierFlags* modifierFlagsPtr;
@property(nonatomic, weak) ArmGtMetalView* metalView;
- (void)attachToWindow:(NSWindow*)window;
- (void)detachFromWindow:(NSWindow*)window;
@end
