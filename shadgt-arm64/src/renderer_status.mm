#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>

#include <SDL3/SDL_video.h>

namespace armgt {

void SetRendererStatus(SDL_Window* window, const char* text, bool display_now) {
    @autoreleasepool {
        NSWindow* native_window = (__bridge NSWindow*)SDL_GetPointerProperty(
            SDL_GetWindowProperties(window), SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
        NSView* content = native_window.contentView;
        if (!content) return;

        static char badge_key;
        NSTextField* label = objc_getAssociatedObject(content, &badge_key);
        if (!label && !*text) return;
        if (!label) {
            NSVisualEffectView* badge = [[NSVisualEffectView alloc] init];
            badge.material = NSVisualEffectMaterialHUDWindow;
            badge.blendingMode = NSVisualEffectBlendingModeWithinWindow;
            badge.state = NSVisualEffectStateActive;
            badge.wantsLayer = YES;
            badge.layer.cornerRadius = 8;
            badge.layer.masksToBounds = YES;
            badge.translatesAutoresizingMaskIntoConstraints = NO;
            label = [NSTextField labelWithString:@""];
            label.font = [NSFont systemFontOfSize:13 weight:NSFontWeightSemibold];
            label.translatesAutoresizingMaskIntoConstraints = NO;

            [badge addSubview:label];
            [content addSubview:badge positioned:NSWindowAbove relativeTo:nil];
            [NSLayoutConstraint activateConstraints:@[
                [badge.leadingAnchor constraintEqualToAnchor:content.leadingAnchor constant:16],
                [badge.bottomAnchor constraintEqualToAnchor:content.bottomAnchor constant:-16],
                [label.leadingAnchor constraintEqualToAnchor:badge.leadingAnchor constant:12],
                [label.trailingAnchor constraintEqualToAnchor:badge.trailingAnchor constant:-12],
                [label.topAnchor constraintEqualToAnchor:badge.topAnchor constant:9],
                [label.bottomAnchor constraintEqualToAnchor:badge.bottomAnchor constant:-9]
            ]];
            objc_setAssociatedObject(content, &badge_key, label, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        label.stringValue = [NSString stringWithUTF8String:text];
        label.superview.hidden = !*text;
        if (display_now) {
            [content layoutSubtreeIfNeeded];
            [native_window displayIfNeeded];
            [CATransaction flush];
        }
    }
}

} // namespace armgt
