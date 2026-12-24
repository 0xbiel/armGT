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
    @State private var monitor: Any?

    private var map: KeyMap { KeyMap(rawValue: text) ?? .standard }

    var body: some View {
        VStack(alignment: .leading, spacing: 17) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Mac keyboard").font(.headline)
                    Spacer()
                    Button("Reset to Default") { use(.standard) }.disabled(map == .standard)
                    Button("Use WASD Driving") { use(.wasd) }.disabled(map == .wasd)
                }
                Text("WASD driving puts the throttle on W, the brake on S and steering on A and D. Use the arrow keys in menus.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Text(waiting.map { "Press a key for \($0.label), or click it again to cancel." } ?? moved ?? "Click a control, then press the key you want for it.")
                    .font(.callout).foregroundStyle(waiting == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.orange))
            }.panel()
            group("Driving", KeyMap.driving)
            group("Buttons", KeyMap.Action.allCases.filter { !KeyMap.driving.contains($0) })
        }
        .onDisappear(perform: stop)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in stop() }
    }

    private func group(_ title: String, _ actions: [KeyMap.Action]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title).font(.headline)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 28), GridItem(.flexible())], spacing: 8) {
                ForEach(actions, id: \.self, content: row)
            }
        }.panel()
    }

    private func row(_ action: KeyMap.Action) -> some View {
        HStack(spacing: 6) {
            Text(action.label)
            if !action.button.isEmpty { Text(action.button).font(.caption).foregroundStyle(.secondary) }
            Spacer(minLength: 4)
            Button { waiting == action ? stop() : listen(for: action) } label: {
                Text(waiting == action ? "Press a key…" : map[action].isEmpty ? "Not set" : map[action].map(KeyMap.name).joined(separator: " · "))
                    .lineLimit(1).foregroundStyle(map[action].isEmpty && waiting != action ? .secondary : .primary)
            }.accessibilityLabel("Key for \(action.label)")
            Button { stop(); change { $0.clear(action) } } label: { Image(systemName: "xmark.circle.fill") }
                .buttonStyle(.plain).foregroundStyle(.tertiary).opacity(map[action].isEmpty ? 0 : 1).disabled(map[action].isEmpty)
                .accessibilityLabel("Clear \(action.label)")
        }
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
