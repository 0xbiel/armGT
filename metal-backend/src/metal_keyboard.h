#pragma once
#import <AppKit/AppKit.h>
#include "armgt/text_input.hpp"
#include <algorithm>

// NSTextField validates edits through a formatter, including paste and
// changes made by the controller through the shared field editor.
@interface ArmGTTextLimit : NSFormatter
@property(nonatomic) NSUInteger limit;
@end
@implementation ArmGTTextLimit
- (NSString*)stringForObjectValue:(id)value { return value; }
- (BOOL)getObjectValue:(out id*)value forString:(NSString*)string errorDescription:(out NSString**)error {
    if (value) *value = string;
    return YES;
}
- (BOOL)isPartialStringValid:(NSString*)text newEditingString:(NSString**)replacement
    errorDescription:(NSString**)error {
    return text.length <= self.limit &&
        [text rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location == NSNotFound;
}
@end

// AppKit owns editing, marked text and selection. Controller keys edit the
// very same field, so switching devices mid-word doesn't discard anything.
@interface ArmGTKeyboard : NSView <NSTextFieldDelegate>
- (void)pollIn:(NSView*)parent channel:(armgt::TextInput*)channel;
@end

@implementation ArmGTKeyboard {
    NSTextField* _field;
    NSTextField* _counter;
    NSMutableArray<NSButton*>* _keys;
    armgt::TextInput* _channel;
    uint32_t _serial, _last, _limit;
    NSInteger _focus;
    BOOL _upper, _armed;
}

- (BOOL)isFlipped { return YES; }

- (void)refresh {
    NSString* letters = @"1234567890qwertyuiopasdfghjkl-zxcvbnm.,_";
    if (_upper) letters = letters.uppercaseString;
    for (NSButton* b in _keys) {
        if (b.tag < 40) b.title = [letters substringWithRange:NSMakeRange(b.tag,1)];
        BOOL selected = b.tag == _focus;
        b.layer.backgroundColor = (selected ? [NSColor colorWithRed:0.09 green:0.38 blue:0.93 alpha:1]
                                            : [NSColor colorWithWhite:0.24 alpha:1]).CGColor;
    }
    _counter.stringValue = [NSString stringWithFormat:@"%lu / %u", (unsigned long)_field.stringValue.length, _limit];
}
- (instancetype)init {
    if (!(self = [super initWithFrame:NSMakeRect(0,0,660,390)])) return nil;
    self.wantsLayer = YES;
    self.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    self.layer.backgroundColor = [NSColor colorWithWhite:0.095 alpha:0.99].CGColor;
    self.layer.cornerRadius = 20;
    self.layer.borderWidth = 1;
    self.layer.borderColor = [NSColor colorWithWhite:1 alpha:0.22].CGColor;
    NSTextField* title = [NSTextField labelWithString:@"Enter text"];
    title.font = [NSFont boldSystemFontOfSize:18];
    title.frame = NSMakeRect(24,16,430,24);
    [self addSubview:title];
    _counter = [NSTextField labelWithString:@""];
    _counter.alignment = NSTextAlignmentRight;
    _counter.frame = NSMakeRect(490,19,144,20);
    [self addSubview:_counter];
    _field = [[NSTextField alloc] initWithFrame:NSMakeRect(24,53,612,34)];
    _field.font = [NSFont systemFontOfSize:21];
    _field.usesSingleLineMode = YES;
    _field.delegate = self;
    _field.formatter = [ArmGTTextLimit new];
    [self addSubview:_field];
    _keys = [NSMutableArray array];
    NSArray* actions = @[@"Shift", @"Space", @"Delete", @"Cancel", @"Done"];
    for (int i=0;i<45;++i) {
        NSButton* key = [NSButton buttonWithTitle:i<40 ? @"" : actions[i-40] target:self action:@selector(press:)];
        key.tag = i;
        key.bordered = NO;
        key.wantsLayer = YES;
        key.layer.cornerRadius = 8;
        key.font = [NSFont systemFontOfSize:17 weight:NSFontWeightMedium];
        key.contentTintColor = NSColor.whiteColor;
        key.focusRingType = NSFocusRingTypeNone;
        key.frame = NSMakeRect(24+(i<40 ? i%10 : (i-40)*2)*62, 104+i/10*48, i<40 ? 54 : 116,40);
        [_keys addObject:key];
        [self addSubview:key];
    }
    NSTextField* hints = [NSTextField labelWithString:@"D-pad  Move    ✕  Select    □  Delete    △  Space    L1  Shift    ○  Cancel    Options  Done"];
    hints.font = [NSFont systemFontOfSize:14];
    hints.textColor = NSColor.secondaryLabelColor;
    hints.alignment = NSTextAlignmentCenter;
    hints.frame = NSMakeRect(10,352,640,22);
    [self addSubview:hints];
    return self;
}
- (void)finish:(BOOL)accept {
    if (!_serial || _channel->request != _serial || _channel->reply == _serial) return;
    NSString* text = _field.stringValue;
    if (accept && (text.length > _limit || [text rangeOfCharacterFromSet:
        NSCharacterSet.controlCharacterSet].location != NSNotFound)) { NSBeep(); return; }
    if (accept) [text getCharacters:(unichar*)_channel->result range:NSMakeRange(0,text.length)];
    _channel->result[accept ? text.length : 0] = 0;
    _channel->accepted = accept;
    _channel->reply = _serial;
}
- (void)press:(NSButton*)key {
    if (!_field.currentEditor) [self.window makeFirstResponder:_field];
    NSTextView* editor = (NSTextView*)_field.currentEditor;
    switch (key.tag) {
        case 40: _upper = !_upper; break;
        case 41: [editor insertText:@" " replacementRange:editor.selectedRange]; break;
        case 42: [editor deleteBackward:nil]; break;
        case 43: [self finish:NO]; break;
        case 44: [self finish:YES]; break;
        default: [editor insertText:key.title replacementRange:editor.selectedRange]; break;
    }
    [self refresh];
}
- (BOOL)control:(NSControl*)control textView:(NSTextView*)editor doCommandBySelector:(SEL)action {
    if (action == @selector(insertNewline:)) { [self finish:YES]; return YES; }
    if (action == @selector(cancelOperation:)) { [self finish:NO]; return YES; }
    return NO;
}
- (void)controlTextDidChange:(NSNotification*)note { [self refresh]; }

- (void)pollIn:(NSView*)parent channel:(armgt::TextInput*)channel {
    uint32_t request = channel->request;
    if (_serial && request != _serial) {
        [parent.window makeFirstResponder:parent];
        [self removeFromSuperview];
        _field.stringValue = @"";
        std::fill_n(_channel->result,armgt::TextInput::capacity+1,0);
        _serial = 0;
    }
    if (!request) return;
    if (!_serial) {
        _limit = std::min(channel->limit.load(),armgt::TextInput::capacity);
        unichar initial[armgt::TextInput::capacity];
        uint32_t n=0;
        while (n<_limit && (initial[n]=channel->initial[n])) ++n;
        if (channel->request != request) return;
        _channel = channel;
        _serial = request;
        ((ArmGTTextLimit*)_field.formatter).limit = _limit;
        _field.stringValue = [[NSString alloc] initWithCharacters:initial length:n];
        _upper = _armed = NO;
        _focus = 10;
        _last = 0;
        [self refresh];
        [parent addSubview:self];
        [parent.window makeFirstResponder:_field];
    }
    NSSize size = parent.bounds.size;
    CGFloat scale = std::min({1.0, size.width/680., size.height/410.});
    self.frame = NSMakeRect(round((size.width-660*scale)/2),round((size.height-390*scale)/2),660*scale,390*scale);
    self.bounds = NSMakeRect(0,0,660,390);
    uint32_t now = channel->buttons;
    if (!_armed) { _armed = now == 0; return; }
    uint32_t edge = now & ~_last;
    _last = now;
    if (!edge || channel->reply == request) return;
    if (edge & 0x2000) { [self finish:NO]; return; }
    if (edge & 8) { [self finish:YES]; return; }
    if (edge & 0x4000) [self press:_keys[_focus]];
    else if (edge & 0x8000) [self press:_keys[42]];
    else if (edge & 0x1000) [self press:_keys[41]];
    else if (edge & 0x400) [self press:_keys[40]];
    else {
        NSInteger row = _focus/10, col = _focus%10, width = row==4 ? 5 : 10;
        if (edge & 0xa0) col = (col + ((edge & 0x20) ? 1 : width-1)) % width;
        if (edge & 0x50) {
            if (row==4) col *= 2;
            row = (row + ((edge & 0x40) ? 1 : 4)) % 5;
            if (row==4) col /= 2;
        }
        _focus = row*10 + col;
        [self refresh];
    }
}
@end
