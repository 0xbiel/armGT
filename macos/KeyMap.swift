import Foundation

/// Which Mac keys press which PS4 buttons. Keys are macOS key codes, so they name positions, not letters.
struct KeyMap: Equatable, RawRepresentable {
    enum Action: String, CaseIterable, Sendable {
        case r2, l2, stickleft, stickright, stickup, stickdown
        case up, down, left, right, cross, circle, square, triangle, l1, r1, l3, r3, options, touchpad

        var label: String {
            switch self {
            case .r2: "Throttle"
            case .l2: "Brake"
            case .stickleft: "Steer left"
            case .stickright: "Steer right"
            case .stickup: "Stick up"
            case .stickdown: "Stick down"
            case .up: "Up"
            case .down: "Down"
            case .left: "Left"
            case .right: "Right"
            case .cross: "Cross"
            case .circle: "Circle"
            case .square: "Square"
            case .triangle: "Triangle"
            case .l1: "L1"
            case .r1: "R1"
            case .l3: "L3"
            case .r3: "R3"
            case .options: "Options"
            case .touchpad: "Touchpad button"
            }
        }
        var button: String {
            switch self {
            case .r2: "R2"
            case .l2: "L2"
            case .stickleft, .stickright, .stickup, .stickdown: "Left stick"
            case .up, .down, .left, .right: "D-pad"
            default: ""
            }
        }
    }
    static let driving: [Action] = [.r2, .l2, .stickleft, .stickright]

    private(set) var keys: [Action: [Int]] = [:]

    /// The same text as kDefaultKeys in metal-backend/include/armgt/host_keys.hpp.
    static let standardText = "up=126;down=125;left=123;right=124;cross=36,76,49,6,40;circle=53,51,7,37;square=8,38;triangle=9,34;"
        + "l1=12,32;r1=14,31;l2=18,58;r2=20,15,56;l3=3;r3=5;options=48,46,35;touchpad=17,45;"
        + "stickup=13;stickdown=1;stickleft=0;stickright=2"
    static let standard = KeyMap(rawValue: standardText)!
    /// W throttle, S brake, A and D steering. Menus still work with the arrow keys.
    static let wasd: KeyMap = {
        var map = standard
        map.keys[.stickup] = []
        map.keys[.stickdown] = []
        map.keys[.r2] = [13]
        map.keys[.l2] = [1]
        return map
    }()

    private init() {}
    init?(rawValue: String) {
        for item in rawValue.split(separator: ";") {
            let parts = item.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else { return nil }
            let codes = parts[1].split(separator: ",").map { Int($0) ?? -1 }
            guard codes.allSatisfy({ (0..<128).contains($0) }) else { return nil }
            if let action = Action(rawValue: String(parts[0])) { keys[action] = codes }
        }
    }
    var rawValue: String {
        Action.allCases.map { "\($0.rawValue)=\((keys[$0] ?? []).map(String.init).joined(separator: ","))" }.joined(separator: ";")
    }
    static func == (a: Self, b: Self) -> Bool { Action.allCases.allSatisfy { a[$0] == b[$0] } }

    subscript(action: Action) -> [Int] { keys[action] ?? [] }

    /// A key does one thing, so it leaves the button it was on before. Returns that button.
    @discardableResult mutating func set(_ code: Int, for action: Action) -> Action? {
        let previous = Action.allCases.first { $0 != action && self[$0].contains(code) }
        if let previous { keys[previous] = self[previous].filter { $0 != code } }
        keys[action] = [code]
        return previous
    }
    mutating func clear(_ action: Action) { keys[action] = [] }

    /// Left and right modifier keys count as the same key. Command, Caps Lock and Fn stay with macOS.
    static func usable(_ code: Int) -> Int? {
        switch code {
        case 60: 56 // Shift
        case 61: 58 // Option
        case 62: 59 // Control
        case 54, 55, 57, 63: nil
        default: (0..<128).contains(code) ? code : nil
        }
    }
}
