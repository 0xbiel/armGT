import SwiftUI
import AppKit
import Carbon.HIToolbox

extension KeyMap {
    /// The name printed on the key, in the keyboard layout that is selected now.
    static func name(_ code: Int) -> String {
        let fixed: [Int: String] = [36: "Return", 76: "Enter", 48: "Tab", 49: "Space", 51: "Delete", 117: "Forward Delete", 53: "Esc",
                                    56: "Shift", 58: "Option", 59: "Control", 123: "←", 124: "→", 125: "↓", 126: "↑",
                                    115: "Home", 119: "End", 116: "Page Up", 121: "Page Down",
                                    122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6", 98: "F7", 100: "F8", 101: "F9", 109: "F10", 103: "F11", 111: "F12"]
        if let name = fixed[code] { return name }
        let keypad = (65...92).contains(code) ? "Keypad " : ""
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let pointer = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return "Key \(code)" }
        let layout = Unmanaged<CFData>.fromOpaque(pointer).takeUnretainedValue() as Data
        var dead: UInt32 = 0, length = 0, text = [UniChar](repeating: 0, count: 4)
        let status = layout.withUnsafeBytes {
            UCKeyTranslate($0.bindMemory(to: UCKeyboardLayout.self).baseAddress!, UInt16(code), UInt16(kUCKeyActionDisplay), 0,
                           UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, text.count, &length, &text)
        }
        let name = String(utf16CodeUnits: text, count: length).trimmingCharacters(in: .whitespacesAndNewlines.union(.controlCharacters))
        return status == noErr && !name.isEmpty ? keypad + name.uppercased() : "Key \(code)"
    }
}

/// The Controls page: choose a preset, or click a button and press the key for it.
struct ControlsEditor: View {
    @Binding var text: String
    @State private var waiting: KeyMap.Action?
    @State private var moved: String?
    @State private var hovered: KeyMap.Action?
    @State private var monitor: Any?

    private static let directions: [KeyMap.Action] = [.stickup, .stickdown, .up, .down, .left, .right]
    private enum Preset: String, CaseIterable { case standard = "Default", wasd = "WASD driving", custom = "Custom" }
    private var preset: Preset { map == .standard ? .standard : map == .wasd ? .wasd : .custom }
    private var summary: String {
        switch preset {
        case .standard: "Throttle is on Shift, brake on Option and steering on A and D."
        case .wasd: "Throttle is on W, brake on S and steering on A and D. Use the arrow keys in menus."
        case .custom: "These are your own keys. Choose Default or WASD to go back to a preset."
        }
    }
    private var map: KeyMap { text.isEmpty ? .standard : KeyMap(rawValue: text) ?? .standard }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 8) {
                    Text("Mac keyboard").font(.system(size: 15, weight: .semibold))
                    Spacer()
                    ChoiceStrip(title: "Key preset", options: preset == .custom ? Preset.allCases : [.standard, .wasd],
                                selection: Binding(get: { preset }, set: { if $0 != .custom { use($0 == .wasd ? .wasd : .standard) } })) { $0.rawValue }.fixedSize()
                }
                Text(waiting.map { "Press a key for \($0.label), or click it again to cancel." } ?? moved ?? "To change a key, click it and press the new one. If a button shows several keys, each one works. " + summary)
                    .font(.system(size: 13)).foregroundStyle(waiting == nil ? Brand.muted : Brand.warning).fixedSize(horizontal: false, vertical: true)
            }.panel()
            group("Driving", KeyMap.driving)
            group("Left stick and D-pad", Self.directions)
            group("Buttons", KeyMap.Action.allCases.filter { !KeyMap.driving.contains($0) && !Self.directions.contains($0) })
        }
        .onDisappear(perform: stop)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in stop() }
    }

    private func group(_ title: String, _ actions: [KeyMap.Action]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title).font(.system(size: 15, weight: .semibold))
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 44), GridItem(.flexible())], spacing: 8) {
                ForEach(actions, id: \.self, content: row)
            }
                .background { Rectangle().fill(Brand.border).frame(width: 1) }
        }.panel()
    }

    private func row(_ action: KeyMap.Action) -> some View {
        HStack(spacing: 6) {
            Text(action.label).font(.system(size: 13))
            if !action.button.isEmpty { Text(action.button).font(.caption).foregroundStyle(Brand.muted) }
            Spacer(minLength: 4)
            Button { stop(); change { $0.clear(action) } } label: { Image(systemName: "xmark.circle.fill").frame(width: 24, height: 28).contentShape(Rectangle()) }
                .buttonStyle(.plain).foregroundStyle(Brand.muted).opacity(map[action].isEmpty ? 0 : hovered == action ? 1 : 0.004).disabled(map[action].isEmpty)
                .accessibilityLabel("Clear \(action.label)").help("Clear \(action.label)")
            Button { waiting == action ? stop() : listen(for: action) } label: {
                HStack(spacing: 4) {
                    if waiting == action { Keycap(text: "Press a key…", active: true) }
                    else if map[action].isEmpty { Text("Not set").font(.system(size: 12)).foregroundStyle(Brand.muted) }
                    else { ForEach(map[action], id: \.self) { Keycap(text: KeyMap.name($0)) } }
                }.frame(minHeight: 28).contentShape(Rectangle())
            }.buttonStyle(BareAction()).accessibilityValue(map[action].map(KeyMap.name).joined(separator: ", ")).accessibilityLabel("Key for \(action.label)")
        }.contentShape(Rectangle()).onHover { hovered = $0 ? action : hovered == action ? nil : hovered }
    }

    private func use(_ preset: KeyMap) { stop(); moved = nil; text = preset == .standard ? "" : preset.rawValue }
    private func change(_ edit: (inout KeyMap) -> Void) {
        var next = map
        moved = nil
        edit(&next)
        text = next == .standard ? "" : next.rawValue
    }

    private func listen(for action: KeyMap.Action) {
        stop()
        waiting = action
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { event in
            if event.modifierFlags.contains(.command) { return event }
            // Ignore releasing a modifier that was already down.
            if event.type == .flagsChanged && event.modifierFlags.intersection([.shift, .option, .control]).isEmpty { return event }
            guard let code = KeyMap.usable(Int(event.keyCode)) else { return event }
            stop()
            change { map in
                let previous = map.set(code, for: action)
                if let previous { moved = "\(KeyMap.name(code)) was moved here from \(previous.label)." }
            }
            return nil
        }
    }
    private func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        waiting = nil
    }
}
