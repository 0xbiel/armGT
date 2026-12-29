import SwiftUI
import AppKit

/// Colors and shapes shared by every launcher page, for both appearances.
enum Brand {
    enum Radius {
        static let window: CGFloat = 10
        static let panel: CGFloat = 8
        static let control: CGFloat = 6
    }
    static func surface(_ dark: UInt32, _ light: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let hex = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
            return NSColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat((hex >> 8) & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: 1)
        })
    }
    // The blue and red of the armGT mark.
    static let blue = Color(red: 0.07, green: 0.38, blue: 0.96)
    static let red = Color(red: 0.945, green: 0.13, blue: 0.235)
    static let link = surface(0x8DB8FF, 0x1D55D0)
    static let ink = surface(0x101010, 0xEBEBEB)
    static let base = surface(0x191919, 0xF6F6F6)
    static let panel = surface(0x232323, 0xFFFFFF)
    static let hero = surface(0x1D1D1D, 0xFFFFFF)
    static let button = surface(0x363636, 0xFAFAFA)
    static let segment = surface(0x494949, 0xFFFFFF)
    static let ready = surface(0x8FE8B8, 0x086746)
    static let warning = surface(0xFFB86B, 0x9A4B00)
    static let danger = surface(0xFF957B, 0xC2321A)
    static let muted = surface(0xB8B8B8, 0x525252)
    static let selection = Color.primary.opacity(0.09)
    static let field = Color.primary.opacity(0.055)
    static let border = Color.primary.opacity(0.07)
}

// MARK: Buttons

/// The one main action of a page or card.
struct PrimaryAction: ButtonStyle {
    var large = false
    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration, large: large) }
    private struct Face: View {
        let configuration: Configuration
        let large: Bool
        @Environment(\.isEnabled) private var enabled
        @State private var hovered = false
        var body: some View {
            let shape = RoundedRectangle(cornerRadius: Brand.Radius.control)
            configuration.label.font(.system(size: large ? 15 : 13, weight: .semibold)).lineLimit(1)
                .foregroundStyle(enabled ? Color.white : Brand.muted)
                .padding(.horizontal, large ? 22 : 13).frame(height: large ? 44 : 28)
                .background(enabled ? Brand.blue : Color.primary.opacity(0.08), in: shape)
                .overlay(shape.fill(Color.white.opacity(enabled && hovered ? 0.1 : 0)))
                .overlay(shape.fill(Color.black.opacity(configuration.isPressed ? 0.16 : 0)))
                .contentShape(shape).onHover { hovered = $0 }
        }
    }
}

/// Every other button.
struct QuietAction: ButtonStyle {
    var large = false
    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration, large: large) }
    private struct Face: View {
        let configuration: Configuration
        let large: Bool
        @Environment(\.isEnabled) private var enabled
        @State private var hovered = false
        var body: some View {
            let shape = RoundedRectangle(cornerRadius: Brand.Radius.control)
            configuration.label.font(.system(size: large ? 15 : 13, weight: large ? .semibold : .medium)).lineLimit(1)
                .foregroundStyle(configuration.role == .destructive ? Brand.danger : Color.primary)
                .padding(.horizontal, large ? 22 : 11).frame(height: large ? 44 : 28)
                .background(Brand.button, in: shape)
                .overlay(shape.fill(Color.primary.opacity(configuration.isPressed ? 0.12 : hovered && enabled ? 0.06 : 0)))
                .overlay(shape.strokeBorder(Color.primary.opacity(0.13)))
                .opacity(enabled ? 1 : 0.55)
                .contentShape(shape).onHover { hovered = $0 }
        }
    }
}

/// A button drawn by its own label. Unlike the plain style, a locked one stays readable.
struct BareAction: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration) }
    private struct Face: View {
        let configuration: Configuration
        @Environment(\.isEnabled) private var enabled
        var body: some View { configuration.label.opacity(!enabled ? 0.72 : configuration.isPressed ? 0.8 : 1) }
    }
}

/// A text link such as “Manage ›”.
struct LinkAction: View {
    let title: String
    let action: () -> Void
    init(_ title: String, action: @escaping () -> Void) { self.title = title; self.action = action }
    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) { Text(title); Image(systemName: "chevron.right").font(.caption2.weight(.semibold)) }
                .font(.system(size: 13)).foregroundStyle(Brand.link).contentShape(Rectangle())
        }.buttonStyle(.plain)
    }
}

struct BrandToggle: ToggleStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        Button { configuration.isOn.toggle() } label: {
            Capsule().fill(configuration.isOn ? Brand.blue : Color.secondary.opacity(0.36))
                .frame(width: 32, height: 18)
                .overlay(alignment: configuration.isOn ? .trailing : .leading) {
                    Circle().fill(.white).shadow(color: .black.opacity(0.16), radius: 2, y: 1)
                        .overlay {
                            if configuration.isOn { Image(systemName: "checkmark").font(.system(size: 9, weight: .bold)).foregroundStyle(Brand.blue) }
                        }.padding(2)
                }
                .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: configuration.isOn)
                .frame(height: 28).contentShape(Rectangle())
        }.buttonStyle(.plain).opacity(enabled ? 1 : 0.72)
            .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label }.toggleStyle(.switch) }
    }
}

// MARK: Choices

/// A segmented control for two to four options.
struct ChoiceStrip<Value: Hashable>: View {
    let title: String
    let options: [Value]
    @Binding var selection: Value
    let label: (Value) -> String
    @State private var hovered: Value?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var enabled
    @Namespace private var track

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options, id: \.self) { option in
                let selected = option == selection
                Button { if !selected { selection = option } } label: {
                    Text(label(option)).lineLimit(1).minimumScaleFactor(0.85)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(Color.primary.opacity(selected || hovered == option ? 1 : 0.73))
                        .padding(.horizontal, 14).frame(maxWidth: .infinity).frame(height: 28)
                        .background {
                            if selected {
                                RoundedRectangle(cornerRadius: Brand.Radius.control).fill(Brand.segment)
                                    .shadow(color: .black.opacity(0.1), radius: 3, y: 1)
                                    .matchedGeometryEffect(id: "selection", in: track)
                            } else if hovered == option {
                                RoundedRectangle(cornerRadius: Brand.Radius.control).fill(Color.primary.opacity(0.07))
                            }
                        }.contentShape(Rectangle())
                }.buttonStyle(.plain).onHover { hovered = $0 ? option : nil }
                    .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .padding(3).background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: Brand.Radius.panel))
        .background(Brand.panel, in: RoundedRectangle(cornerRadius: Brand.Radius.panel))
        .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Brand.border))
        .opacity(enabled ? 1 : 0.72)
        .animation(reduceMotion ? nil : .easeInOut(duration: 0.16), value: selection)
        .accessibilityElement(children: .contain).accessibilityLabel(title)
    }
}

/// A menu for longer lists. It shows the current choice.
struct ChoiceMenu<Value: Hashable>: View {
    let title: String
    let options: [Value]
    @Binding var selection: Value
    var width: CGFloat?
    let label: (Value) -> String

    var body: some View {
        Menu {
            // Menu items take the styles around the menu. A hidden label or the drawn switch would leave them blank.
            ForEach(options, id: \.self) { option in
                Toggle(label(option), isOn: Binding(get: { option == selection }, set: { _ in selection = option }))
            }.toggleStyle(.automatic).buttonStyle(.automatic)
        } label: {
            HStack(spacing: 8) {
                Text(label(selection)).lineLimit(1).truncationMode(.tail)
                if width != nil { Spacer(minLength: 0) }
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 9, weight: .semibold)).foregroundStyle(Brand.muted)
            }.frame(width: width.map { $0 - 22 })
        }
        .menuStyle(.button).buttonStyle(QuietAction()).menuIndicator(.hidden).fixedSize()
        .accessibilityLabel(title).accessibilityValue(label(selection))
    }
}

/// A slider that stops at a few named values, with a dithered fill.
struct StopSlider: View {
    let title: String
    let stops: [String]
    @Binding var selection: Int
    var labels = true
    @State private var drag: CGFloat?
    @FocusState private var focused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var enabled
    private let thumb: CGFloat = 16, height: CGFloat = 28, margin: CGFloat = 2

    private var last: Int { max(1, stops.count - 1) }
    private func set(_ index: Int) { selection = min(stops.count - 1, max(0, index)) }

    var body: some View {
        VStack(spacing: 6) {
            GeometryReader { geometry in
                let step = max(1, geometry.size.width - thumb - margin * 2) / CGFloat(last)
                let position = drag ?? CGFloat(selection)
                let shape = RoundedRectangle(cornerRadius: Brand.Radius.control)
                ZStack(alignment: .leading) {
                    shape.fill(Color.primary.opacity(0.09)).overlay(shape.strokeBorder(Brand.border))
                    Dither(kind: .fill).frame(width: geometry.size.width)
                        .mask(alignment: .leading) { shape.frame(width: margin * 2 + thumb + position * step) }
                    ForEach(stops.indices, id: \.self) { i in
                        Capsule().fill(CGFloat(i) < position ? Color.white.opacity(0.75) : Brand.muted).frame(width: 1.5, height: labels || i % 6 == 0 ? 8 : 3)
                            .offset(x: margin + thumb / 2 + CGFloat(i) * step - 0.75)
                    }
                    RoundedRectangle(cornerRadius: 4).fill(.white).overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(.black.opacity(0.12))).shadow(color: .black.opacity(0.25), radius: 2, y: 1)
                        .frame(width: thumb, height: height - 4).offset(x: margin + position * step)
                }
                .overlay { if focused { shape.stroke(Brand.link, lineWidth: 2).padding(-2) } }
                .animation(drag == nil && !reduceMotion ? .spring(response: 0.25, dampingFraction: 0.85) : nil, value: position)
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { drag = min(CGFloat(stops.count - 1), max(0, ($0.location.x - margin - thumb / 2) / step)) }
                    .onEnded { _ in if let drag { set(Int(drag.rounded())) }; drag = nil })
            }.frame(height: height)
            if labels { GeometryReader { geometry in
                let step = max(1, geometry.size.width - thumb - margin * 2) / CGFloat(last)
                ForEach(stops.indices, id: \.self) { i in
                    let edge: Alignment = i == 0 ? .leading : i == last ? .trailing : .center
                    let x = margin + thumb / 2 + CGFloat(i) * step
                    Text(stops[i]).font(.system(size: 11, weight: i == selection ? .semibold : .regular)).monospacedDigit().fixedSize()
                        .foregroundStyle(i == selection ? Color.primary : Brand.muted)
                        .frame(width: 60, height: 14, alignment: edge).contentShape(Rectangle()).onTapGesture { set(i) }
                        .position(x: i == 0 ? 30 : i == last ? geometry.size.width - 30 : x, y: 7)
                }
            }.frame(height: 14) }
        }
        .compositingGroup().saturation(enabled ? 1 : 0.25).opacity(enabled ? 1 : 0.8).focusable(enabled, interactions: .activate).focusEffectDisabled().focused($focused)
        .onMoveCommand { if $0 == .right { set(selection + 1) } else if $0 == .left { set(selection - 1) } }
        .accessibilityElement(children: .ignore).accessibilityLabel(title)
        .accessibilityValue(stops.indices.contains(selection) ? stops[selection] : "")
        .accessibilityAdjustableAction { if $0 == .increment { set(selection + 1) } else if $0 == .decrement { set(selection - 1) } }
    }
}

// MARK: Dither

/// Ordered dithering drawn once per size into a bitmap, so it costs nothing afterwards.
struct Dither: View {
    enum Kind: String { case backdrop, header, fill }
    let kind: Kind
    @Environment(\.displayScale) private var scale
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geometry in
            let size = CGSize(width: geometry.size.width.rounded(), height: geometry.size.height.rounded())
            if size.width > 0, size.height > 0, let image = Self.image(kind, size, scale, dark: scheme == .dark) {
                Image(decorative: image, scale: scale).interpolation(.none)
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }

    private final class Box { let image: CGImage; init(_ image: CGImage) { self.image = image } }
    private static let cache: NSCache<NSString, Box> = { let cache = NSCache<NSString, Box>(); cache.countLimit = 24; return cache }()
    private static let bayer = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]

    private static func image(_ kind: Kind, _ size: CGSize, _ scale: CGFloat, dark: Bool) -> CGImage? {
        let key = "\(kind.rawValue) \(size) \(scale) \(dark)" as NSString
        if let hit = cache.object(forKey: key) { return hit.image }
        guard let cg = CGContext(data: nil, width: Int(size.width * scale), height: Int(size.height * scale), bitsPerComponent: 8, bytesPerRow: 0,
                                 space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        cg.translateBy(x: 0, y: CGFloat(cg.height))
        cg.scaleBy(x: scale, y: -scale)
        if kind == .fill {
            cg.setFillColor(CGColor(srgbRed: 0.07, green: 0.38, blue: 0.96, alpha: 1))
            cg.fill(CGRect(origin: .zero, size: size))
        }
        let cell: CGFloat = kind == .fill ? 2 : kind == .header ? 3 : 4
        for row in 0..<Int((size.height / cell).rounded(.up)) {
            for column in 0..<Int((size.width / cell).rounded(.up)) {
                let u = (CGFloat(column) + 0.5) * cell / size.width, v = (CGFloat(row) + 0.5) * cell / size.height
                let threshold = CGFloat(bayer[(row & 3) * 4 + (column & 3)] + 1) / 17
                let density = kind == .fill ? pow(u, 1.35) * 0.75 + 0.08 : max(0, (kind == .header ? 0.34 : 0.18) + u * 0.75 - v * (kind == .header ? 0.8 : 1.05))
                guard density > threshold else { continue }
                if kind == .fill {
                    cg.setFillColor(CGColor(srgbRed: 0.55, green: 0.76, blue: 1, alpha: 0.2 + density * 0.45))
                } else {
                    // Blue on the left becomes red on the right, like the stripes in the mark.
                    let t = min(1, max(0, (u - 0.62) / 0.3))
                    cg.setFillColor(CGColor(srgbRed: 0.2 + 0.7 * t, green: 0.5 - 0.3 * t, blue: 1 - 0.7 * t, alpha: (dark ? 0.26 : 0.17 - 0.07 * t) * (kind == .header ? 1.7 : 1) * min(1, density + 0.25)))
                }
                let dot = kind == .fill ? cell - 0.5 : 1.5
                cg.fill(CGRect(x: CGFloat(column) * cell, y: CGFloat(row) * cell, width: dot, height: dot))
            }
        }
        guard let image = cg.makeImage() else { return nil }
        cache.setObject(Box(image), forKey: key)
        return image
    }
}

// MARK: Circuit

/// An original abstract circuit, independent of any game artwork or track data.
struct CircuitArt: View {
    /// A car laps the circuit while this is on.
    let moving: Bool
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static let route: Path = {
        var p = Path()
        p.move(to: CGPoint(x: -92, y: 30))
        p.addCurve(to: CGPoint(x: 80, y: -56), control1: CGPoint(x: -63, y: 15), control2: CGPoint(x: 60, y: -55))
        p.addCurve(to: CGPoint(x: 86, y: -9), control1: CGPoint(x: 116, y: -60), control2: CGPoint(x: 116, y: -12))
        p.addCurve(to: CGPoint(x: 38, y: 45), control1: CGPoint(x: 39, y: -4), control2: CGPoint(x: 70, y: 35))
        p.addCurve(to: CGPoint(x: -30, y: 36), control1: CGPoint(x: 4, y: 58), control2: CGPoint(x: -2, y: 27))
        p.addLine(to: CGPoint(x: -78, y: 55))
        p.addCurve(to: CGPoint(x: -92, y: 30), control1: CGPoint(x: -106, y: 65), control2: CGPoint(x: -112, y: 40))
        return p
    }()
    // The ground plane, seen from above and to one side.
    private static let tilt = CGAffineTransform(a: 1.16, b: -0.10, c: 0.42, d: 0.98, tx: -4, ty: 0)
    private static let track = route.applying(tilt)
    private static let points: [CGPoint] = (0..<240).compactMap { route.trimmedPath(from: 0, to: (CGFloat($0) + 0.5) / 240).currentPoint }
    private static func place(_ context: inout GraphicsContext, _ size: CGSize) {
        let unit = min(size.width / 310, size.height / 190)
        context.translateBy(x: size.width / 2, y: size.height / 2)
        context.scaleBy(x: unit, y: unit)
    }

    var body: some View {
        ZStack {
            Canvas { context, size in
                Self.place(&context, size)
                let dark = scheme == .dark
                let livery = GraphicsContext.Shading.linearGradient(
                    Gradient(stops: [.init(color: Color(red: 0.27, green: 0.67, blue: 1), location: 0), .init(color: Brand.blue, location: 0.5),
                                     .init(color: Brand.red, location: 0.6), .init(color: Color(red: 1, green: 0.36, blue: 0.34), location: 1)]),
                    startPoint: CGPoint(x: -110, y: 30), endPoint: CGPoint(x: 110, y: -30))
                let wide = StrokeStyle(lineWidth: 13, lineCap: .round, lineJoin: .round)
                // The wall below the track gives it height.
                for i in stride(from: 11, to: 0, by: -1) {
                    var wall = context
                    wall.translateBy(x: 0, y: CGFloat(i))
                    wall.stroke(Self.track, with: livery, style: wide)
                    wall.stroke(Self.track, with: .color(.black.opacity(dark ? 0.62 : 0.42)), style: wide)
                }
                context.stroke(Self.track, with: livery, style: wide)
                context.stroke(Self.track, with: .color(dark ? Color(white: 0.09) : Color(white: 0.16)), style: StrokeStyle(lineWidth: 9, lineJoin: .round))
                context.stroke(Self.track, with: .color(.white.opacity(0.55)), style: StrokeStyle(lineWidth: 0.8, lineJoin: .round, dash: [5, 5]))
            }
            TimelineView(.animation(minimumInterval: 1.0 / 30, paused: !moving || reduceMotion)) { time in
                Canvas { context, size in
                    Self.place(&context, size)
                    let lap = moving && !reduceMotion ? time.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 14) / 14 : 0.3
                    let count = Self.points.count
                    func at(_ offset: Double) -> CGPoint {
                        let value = (lap + offset + 1).truncatingRemainder(dividingBy: 1) * Double(count)
                        let i = Int(value) % count, next = (i + 1) % count, f = value - value.rounded(.down)
                        let a = Self.points[i], b = Self.points[next]
                        return CGPoint(x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f).applying(Self.tilt)
                    }
                    for i in 0..<18 {
                        let p = at(-Double(i) * 0.0045), r = 2.6 - Double(i) * 0.1
                        context.fill(Path(ellipseIn: CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2)), with: .color(.white.opacity(0.4 * (1 - Double(i) / 18))))
                    }
                    let p = at(0)
                    context.fill(Path(ellipseIn: CGRect(x: p.x - 6.5, y: p.y - 6.5, width: 13, height: 13)), with: .color(.white.opacity(0.22)))
                    context.fill(Path(ellipseIn: CGRect(x: p.x - 3.4, y: p.y - 3.4, width: 6.8, height: 6.8)), with: .color(.white))
                }
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }
}

// MARK: Cards and rows

extension View {
    /// `fill` stretches a card to the height of the one beside it.
    func panel(fill: Bool = false) -> some View {
        padding(16).frame(maxWidth: .infinity, maxHeight: fill ? .infinity : nil, alignment: .topLeading)
            .background(Brand.panel, in: RoundedRectangle(cornerRadius: Brand.Radius.panel))
            .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Brand.border))
    }
    /// A text field that matches the buttons beside it.
    func fieldSurface() -> some View { modifier(FieldSurface()) }
}

private struct FieldSurface: ViewModifier {
    @FocusState private var focused: Bool
    @Environment(\.isEnabled) private var enabled
    func body(content: Content) -> some View {
        content.textFieldStyle(.plain).focused($focused).padding(.horizontal, 10).frame(height: 28)
            .background(Brand.field, in: RoundedRectangle(cornerRadius: Brand.Radius.control))
            .overlay(RoundedRectangle(cornerRadius: Brand.Radius.control).strokeBorder(focused ? Brand.link : Color.primary.opacity(0.11), lineWidth: focused ? 1.5 : 1))
            .opacity(enabled ? 1 : 0.72)
    }
}

/// The top of every page: what it is for, on the same surface as the status card.
struct PageHeading<Accessory: View>: View {
    let symbol: String
    let title: String
    let detail: String
    @ViewBuilder let accessory: Accessory
    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: symbol).font(.system(size: 19, weight: .medium)).foregroundStyle(Brand.link)
                .frame(width: 44, height: 44).background(Brand.link.opacity(0.12), in: RoundedRectangle(cornerRadius: Brand.Radius.panel))
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.system(size: 22, weight: .semibold)).tracking(-0.6).accessibilityAddTraits(.isHeader)
                Text(detail).font(.system(size: 13)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            }.frame(maxWidth: .infinity, alignment: .leading)
            accessory
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .background { Dither(kind: .backdrop) }.background(Brand.hero)
        .clipShape(RoundedRectangle(cornerRadius: Brand.Radius.panel))
        .overlay(RoundedRectangle(cornerRadius: Brand.Radius.panel).strokeBorder(Brand.border))
    }
}

/// One key of the keyboard.
struct Keycap: View {
    let text: String
    var active = false
    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 5)
        Text(text).font(.system(size: 12, weight: .semibold)).lineLimit(1).fixedSize()
            .foregroundStyle(active ? Brand.warning : Color.primary)
            .padding(.horizontal, 7).frame(minWidth: 26, minHeight: 24)
            .background(active ? Brand.warning.opacity(0.14) : Brand.button, in: shape)
            .overlay(shape.strokeBorder(active ? Brand.warning : Color.primary.opacity(0.16)))
            .background(shape.fill(Color.black.opacity(0.35)).offset(y: 1.5))
    }
}

/// What GT7 and armGT take on disk.
struct SpaceUse {
    enum Kind: String {
        case game = "Game", stage = "Native stage", shaders = "Shader cache", saves = "Saves"
        /// For the small card.
        var short: String {
            switch self {
            case .game: "Game"
            case .stage: "Stage"
            case .shaders: "Shaders"
            case .saves: "Saves"
            }
        }
        var tint: Color {
            switch self {
            case .game: Brand.blue
            case .stage: Color(red: 0.33, green: 0.72, blue: 1)
            case .shaders: Brand.red
            case .saves: Color(red: 0.36, green: 0.8, blue: 0.56)
            }
        }
        var detail: String {
            switch self {
            case .game: "Your GT7 files"
            case .stage: "The game’s code, translated for your Mac"
            case .shaders: "Compiled shaders and pipelines"
            case .saves: "Every profile, for both renderers"
            }
        }
    }
    struct Item: Identifiable {
        let kind: Kind
        let bytes: Int64
        /// The drive's name when it isn't the data drive. The bar leaves these out.
        let elsewhere: String?
        var id: Kind { kind }
    }
    let items: [Item]
    let free, total: Int64
    let drive: String
    var other: Int64 { max(0, total - free - items.filter { $0.elsewhere == nil }.reduce(0) { $0 + $1.bytes }) }

    static func text(_ bytes: Int64) -> String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }

    /// `known` holds earlier sizes. While GT7 runs, only the shader cache is measured again.
    static func measure(_ config: Session, root: URL, volume: String, shaders: Int64, known: SpaceUse?) throws -> SpaceUse {
        let keys: Set<URLResourceKey> = [.volumeNameKey, .volumeURLKey]
        let info = try FileManager.default.attributesOfFileSystem(forPath: volume)
        let home = try? URL(fileURLWithPath: volume).resourceValues(forKeys: keys)
        func item(_ kind: Kind, _ at: String, _ bytes: @autoclosure () -> Int64) -> Item {
            if kind != .shaders, let old = known?.items.first(where: { $0.kind == kind }) { return old }
            let place = try? URL(fileURLWithPath: at).resourceValues(forKeys: keys)
            let same = place?.volume == nil || place?.volume == home?.volume
            return Item(kind: kind, bytes: bytes(), elsewhere: same ? nil : place?.volumeName ?? "another drive")
        }
        var items: [Item] = []
        if Session.readable(config.game + "/sce_sys/param.sfo") { items.append(item(.game, config.game, size(config.game))) }
        if Session.executable(config.stage + "/armgt-game") { items.append(item(.stage, config.stage, size(config.stage))) }
        items.append(item(.shaders, volume, shaders))
        items.append(item(.saves, volume, ["main", "direct"].flatMap { [$0 + "/saves", $0 + "/players"] }.reduce(0) { $0 + size(root.appendingPathComponent($1).path) }))
        return SpaceUse(items: items, free: (info[.systemFreeSize] as? NSNumber)?.int64Value ?? 0,
                        total: (info[.systemSize] as? NSNumber)?.int64Value ?? 0, drive: home?.volumeName ?? "this drive")
    }
    /// Links inside the folder are not followed.
    private static func size(_ path: String) -> Int64 {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .fileSizeKey]
        let folder = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        guard let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: Array(keys)) else { return 0 }
        var sum: Int64 = 0
        for case let file as URL in files {
            if let values = try? file.resourceValues(forKeys: keys), values.isRegularFile == true { sum += Int64(values.fileSize ?? 0) }
        }
        return sum
    }
}

struct SpaceBar: View {
    let space: SpaceUse
    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Brand.Radius.control)
        GeometryReader { geometry in
            let unit = geometry.size.width / CGFloat(max(1, space.total))
            HStack(spacing: 1.5) {
                ForEach(space.items.filter { $0.elsewhere == nil && $0.bytes > 0 }) { item in
                    Rectangle().fill(item.kind.tint).frame(width: max(2.5, CGFloat(item.bytes) * unit - 1.5))
                }
                Rectangle().fill(Color.primary.opacity(0.34)).frame(width: max(0, CGFloat(space.other) * unit - 1.5))
                Rectangle().fill(Color.primary.opacity(0.1))
            }.frame(width: geometry.size.width, alignment: .leading).clipShape(shape)
                .overlay(shape.strokeBorder(Color.primary.opacity(0.16)))
        }.accessibilityHidden(true)
    }
}

private struct SpaceDot: View {
    let tint: Color
    var body: some View {
        RoundedRectangle(cornerRadius: 2.5).fill(tint).overlay(RoundedRectangle(cornerRadius: 2.5).strokeBorder(Color.primary.opacity(0.2))).frame(width: 9, height: 9)
    }
}

/// A size under its name, for the small card.
struct SpaceFigure: View {
    let tint: Color
    let name: String
    let bytes: Int64
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                SpaceDot(tint: tint)
                Text(name).font(.system(size: 12)).foregroundStyle(Brand.muted).lineLimit(1)
            }
            Text(SpaceUse.text(bytes)).font(.system(size: 13, weight: .semibold)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.8)
        }.accessibilityElement(children: .combine)
    }
}

struct SpaceRow: View {
    let tint: Color
    let name, detail: String
    let bytes: Int64
    init(tint: Color, name: String, detail: String, bytes: Int64) { (self.tint, self.name, self.detail, self.bytes) = (tint, name, detail, bytes) }
    init(item: SpaceUse.Item) {
        self.init(tint: item.kind.tint, name: item.kind.rawValue, detail: item.kind.detail + (item.elsewhere.map { ". On \($0), so the bar leaves it out." } ?? ""), bytes: item.bytes)
    }
    var body: some View {
        HStack(spacing: 10) {
            SpaceDot(tint: tint)
            Text(name).font(.system(size: 13, weight: .medium))
            Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted).lineLimit(1).truncationMode(.middle)
            Spacer(minLength: 12)
            Text(SpaceUse.text(bytes)).font(.system(size: 13)).monospacedDigit()
        }.frame(height: 34).accessibilityElement(children: .combine)
    }
}

/// One step of the first setup: done, or with the button that does it.
struct SetupStep: View {
    let number: Int
    let title: String
    let detail: String
    let done: Bool
    var note: String?
    let button: String
    let action: () -> Void
    var body: some View {
        HStack(spacing: 13) {
            ZStack {
                RoundedRectangle(cornerRadius: Brand.Radius.control).fill((done ? Brand.ready : Brand.link).opacity(0.14))
                if done { Image(systemName: "checkmark").font(.system(size: 12, weight: .bold)).foregroundStyle(Brand.ready) }
                else { Text("\(number)").font(.system(size: 13, weight: .semibold)).monospacedDigit().foregroundStyle(Brand.link) }
            }.frame(width: 28, height: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .medium))
                Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 12)
            if done { Text("Done").font(.system(size: 13)).foregroundStyle(Brand.ready) }
            else if let note { Text(note).font(.system(size: 13)).foregroundStyle(Brand.muted) }
            else { Button(button, action: action) }
        }.frame(minHeight: 36)
    }
}

/// The title of a card, with an optional link to its page.
struct CardHeader: View {
    let title: String
    var badge: String?
    var link: String?
    var action: () -> Void = {}
    var body: some View {
        HStack(spacing: 8) {
            Text(title).font(.system(size: 15, weight: .semibold)).accessibilityAddTraits(.isHeader)
            if let badge { Badge(text: badge, tint: Brand.muted) }
            Spacer()
            if let link { LinkAction(link, action: action) }
        }
    }
}

/// One setting: its name and explanation on the left, its control on the right.
struct SettingRow<Control: View>: View {
    let title: String
    var symbol: String?
    var badge: String?
    var detail: String?
    var warning = false
    @ViewBuilder let control: Control
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        HStack(alignment: .center, spacing: 20) {
            HStack(spacing: 12) {
            if let symbol { Image(systemName: symbol).font(.system(size: 15)).frame(width: 24).foregroundStyle(Brand.muted) }
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(title).font(.system(size: 13, weight: .medium))
                    if let badge { Badge(text: badge, tint: Brand.muted) }
                }
                if let detail {
                    Text(detail).font(.system(size: 12)).foregroundStyle(warning ? Brand.warning : Brand.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            }.frame(maxWidth: .infinity, alignment: .leading).opacity(enabled ? 1 : 0.72)
            control.toggleStyle(BrandToggle())
        }.frame(minHeight: 28)
    }
}

/// A row that can be picked from a short list, with a check on the current one.
struct PickRow: View {
    var symbol: String?
    let title: String
    var badge: String?
    var detail: String?
    var value: String?
    let selected: Bool
    let action: () -> Void
    @State private var hovered = false
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        Button(action: action) {
            HStack(spacing: 11) {
                if let symbol { Image(systemName: symbol).font(.system(size: 15)).frame(width: 24).foregroundStyle(selected ? Brand.link : Brand.muted) }
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 7) {
                        Text(title).font(.system(size: 13, weight: .medium))
                        if let badge { Badge(text: badge, tint: Brand.muted) }
                    }
                    if let detail {
                        Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted).multilineTextAlignment(.leading)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                Spacer(minLength: 8)
                if let value { Text(value).font(.system(size: 12)).foregroundStyle(Brand.muted).monospacedDigit() }
                Image(systemName: "checkmark.circle.fill").font(.system(size: 14)).foregroundStyle(Brand.link).opacity(selected ? 1 : 0)
            }
            .padding(.horizontal, 10).padding(.vertical, detail == nil ? 7 : 9)
            .background(selected ? Brand.link.opacity(0.15) : Color.primary.opacity(hovered && enabled ? 0.05 : 0), in: RoundedRectangle(cornerRadius: Brand.Radius.control))
            .contentShape(Rectangle())
        }.buttonStyle(.plain).onHover { hovered = $0 }.opacity(enabled ? 1 : 0.6)
            .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct Badge: View {
    let text: String
    let tint: Color
    var body: some View {
        Text(text).font(.system(size: 11, weight: .semibold)).foregroundStyle(tint).lineLimit(1).fixedSize()
            .padding(.horizontal, 7).padding(.vertical, 2).background(tint.opacity(0.14), in: RoundedRectangle(cornerRadius: 5))
    }
}

/// A row that leads somewhere, like “LAN Battle  Off ›”.
struct DetailRow: View {
    let symbol: String
    let title: String
    let value: String
    var tint: Color = Brand.muted
    let action: () -> Void
    @State private var hovered = false
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: symbol).frame(width: 20).foregroundStyle(Brand.muted)
                Text(title).font(.system(size: 13, weight: .medium))
                Spacer(minLength: 8)
                Text(value).font(.system(size: 13)).foregroundStyle(tint).monospacedDigit().lineLimit(1)
                Image(systemName: "chevron.right").font(.caption2.weight(.semibold)).foregroundStyle(Brand.muted)
            }.padding(.horizontal, 8).frame(height: 32)
                .background(Color.primary.opacity(hovered ? 0.05 : 0), in: RoundedRectangle(cornerRadius: Brand.Radius.control))
                .contentShape(Rectangle())
        }.buttonStyle(.plain).onHover { hovered = $0 }.padding(.horizontal, -8)
    }
}

/// The top of a pop-over: what is chosen now, over the dithered colors of the mark.
struct PopoverHeader<Accessory: View>: View {
    var symbol: String
    let title: String
    let detail: String
    @ViewBuilder let accessory: Accessory
    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).font(.system(size: 20)).foregroundStyle(Brand.link).frame(width: 30)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 17, weight: .semibold)).tracking(-0.3)
                Text(detail).font(.system(size: 12)).foregroundStyle(Brand.muted).monospacedDigit()
            }
            Spacer()
            accessory
        }.padding(.horizontal, 18).frame(height: 68).background { Dither(kind: .header) }.background(Brand.panel)
            .overlay(alignment: .bottom) { Divider() }
    }
}

/// Says why the settings below can't be changed right now.
struct LockNote: View {
    let text: String
    var body: some View {
        Label(text, systemImage: "lock.fill").font(.system(size: 12)).foregroundStyle(Brand.muted)
    }
}
