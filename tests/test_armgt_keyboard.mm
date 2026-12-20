#import <AppKit/AppKit.h>
#include <algorithm>
#include <string>
#include "metal_keyboard.h"
#include "test_check.hpp"

int main() {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited];
        auto* window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,800,600)
            styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        auto* keyboard = [[ArmGTKeyboard alloc] init];
        armgt::TextInput channel{};
        channel.limit=5;
        channel.request=1;
        auto sample = [&](uint32_t buttons) {
            channel.buttons=buttons;
            [keyboard pollIn:window.contentView channel:&channel];
        };
        auto press = [&](uint32_t buttons) { sample(buttons); sample(0); };
        press(0x4000); // held opener, ignored
        press(0x40); // down to A
        press(0x4000);
        press(0x20);
        press(0x4000); // S
        auto* editor = (NSTextView*)window.firstResponder;
        ARMGT_CHECK([editor isKindOfClass:NSTextView.class]);
        press(0x1000); // Triangle inserts space
        ARMGT_CHECK([editor.string isEqualToString:@"as "]);
        press(0x8000); // Square deletes it
        ARMGT_CHECK([editor.string isEqualToString:@"as"]);
        [editor insertText:@"GT" replacementRange:editor.selectedRange];
        press(8);
        ARMGT_CHECK(channel.reply==1 && channel.accepted && std::u16string(channel.result)==u"asGT");
        channel.request=0;
        sample(0);
        ARMGT_CHECK(!keyboard.superview);
        ARMGT_CHECK(channel.result[0]==0 && channel.result[3]==0);
        channel.initial[0]=u'G';
        channel.initial[1]=u'T';
        channel.request=2;
        sample(0);
        editor=(NSTextView*)window.firstResponder;
        ARMGT_CHECK([editor.string isEqualToString:@"GT"]);
        press(0x2000);
        ARMGT_CHECK(channel.reply==2 && !channel.accepted);
        channel.request=3;
        channel.initial[0]=0;
        channel.limit=2;
        sample(0);
        press(0x400); // shift
        press(0x4000);
        press(0x20);
        press(0x4000);
        editor=(NSTextView*)window.firstResponder;
        ARMGT_CHECK([editor.string isEqualToString:@"QW"]);
        [editor insertText:@"E" replacementRange:editor.selectedRange];
        ARMGT_CHECK([editor.string isEqualToString:@"QW"]);
        [editor doCommandBySelector:@selector(insertNewline:)];
        ARMGT_CHECK(channel.reply==3 && channel.accepted && std::u16string(channel.result)==u"QW");
        channel.request=4;
        sample(0);
        editor=(NSTextView*)window.firstResponder;
        [editor insertText:@"🏁" replacementRange:editor.selectedRange];
        ARMGT_CHECK(editor.string.length==2);
        press(0x8000);
        ARMGT_CHECK(!editor.string.length);
        [editor doCommandBySelector:@selector(cancelOperation:)];
        ARMGT_CHECK(channel.reply==4 && !channel.accepted && !channel.result[0]);
    }
}
