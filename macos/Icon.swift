// Draw the armGT launcher mark directly; no image files are needed at build time.
import AppKit
private let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
private func color(_ hex: Int, alpha: CGFloat = 1) -> CGColor {
    let channels = [16, 8, 0].map { CGFloat((hex >> $0) & 255) / 255 }
    return CGColor(colorSpace: rgb, components: channels + [alpha])!
}

// The Works mark uses a 100-point, top-left-origin grid at every icon size.
private func drawIcon(_ cg: CGContext) {
    let plate = CGPath(roundedRect: CGRect(x: 5, y: 5, width: 90, height: 90),
                       cornerWidth: 20, cornerHeight: 20, transform: nil)
    cg.addPath(plate)
    cg.setFillColor(color(0x1e1e1e))
    cg.setStrokeColor(color(0xffffff, alpha: 0.14))
    cg.setLineWidth(0.55)
    cg.drawPath(using: .fillStroke)

    cg.translateBy(x: 18, y: 30)
    cg.scaleBy(x: 0.97, y: 0.97)
    drawWorksMark(cg, lightInk: true)
}

// Transparent 81 × 41 mark. The sidebar supplies its own background.
func drawWorksMark(_ cg: CGContext, lightInk: Bool) {
    cg.concatenate(CGAffineTransform(a: 1, b: 0, c: -tan(9 * CGFloat.pi / 180), d: 1, tx: 0, ty: 0))
    func move(_ x: CGFloat, _ y: CGFloat) { cg.move(to: CGPoint(x: x, y: y)) }
    func line(_ x: CGFloat, _ y: CGFloat) { cg.addLine(to: CGPoint(x: x, y: y)) }
    func quad(_ x: CGFloat, _ y: CGFloat, _ u: CGFloat, _ v: CGFloat) {
        cg.addQuadCurve(to: CGPoint(x: u, y: v), control: CGPoint(x: x, y: y))
    }
    func curve(_ x: CGFloat, _ y: CGFloat, _ u: CGFloat, _ v: CGFloat, _ a: CGFloat, _ b: CGFloat) {
        cg.addCurve(to: CGPoint(x: a, y: b), control1: CGPoint(x: x, y: y), control2: CGPoint(x: u, y: v))
    }

    // Lowercase arm, including the counter of the a.
    cg.setFillColor(color(lightInk ? 0xfafafa : 0x191a1d))
    move(22, 1); line(22, 21); line(15.5, 21); line(15.5, 19)
    curve(13.8, 20.7, 12, 21.5, 9.5, 21.5); curve(3.9, 21.5, 0, 17, 0, 11)
    curve(0, 5, 4, 0.5, 9.5, 0.5); curve(12, 0.5, 14, 1.3, 15.5, 3); line(15.5, 1); cg.closePath()
    move(15.5, 11); curve(15.5, 4.7, 6.7, 4.7, 6.7, 11); curve(6.7, 17.3, 15.5, 17.3, 15.5, 11)
    move(25, 1); line(31.5, 1); line(31.5, 4); quad(33.5, 0.2, 39, 0.65)
    line(39, 7.5); quad(31.7, 6.7, 31.7, 13); line(31.7, 21); line(25, 21)
    move(41, 1); line(47.5, 1); line(47.5, 3.3); quad(49.5, 0.5, 53.5, 0.5)
    quad(58, 0.5, 59.6, 3.9); quad(62, 0.5, 66.5, 0.5); quad(74, 0.5, 74, 9)
    line(74, 21); line(67.3, 21); line(67.3, 10); quad(67.3, 6.4, 64.3, 6.4)
    quad(60.8, 6.4, 60.8, 10.5); line(60.8, 21); line(54.2, 21); line(54.2, 10)
    quad(54.2, 6.4, 51.2, 6.4); quad(47.7, 6.4, 47.7, 10.5); line(47.7, 21); line(41, 21)
    cg.fillPath(using: .evenOdd)

    cg.translateBy(x: 0, y: 25)
    func stripe(_ top: Int, _ bottom: Int) {
        cg.saveGState()
        cg.clip()
        let gradient = CGGradient(colorsSpace: rgb, colors: [color(top), color(bottom)] as CFArray, locations: nil)!
        cg.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: 0, y: 16), options: [])
        cg.restoreGState()
    }
    move(0, 0); line(26, 0); line(20, 16); line(0, 16); stripe(0x46acff, 0x1265ff)
    move(29, 0); line(42, 0); line(36, 16); line(23, 16); stripe(0xff534d, 0xf1213c)

    cg.translateBy(x: 43, y: 0)
    cg.scaleBy(x: 0.69, y: 0.69)
    move(22, 0); line(9, 0); quad(0, 0, 0, 10); line(0, 14); quad(0, 23, 9, 23)
    line(22, 23); line(22, 9); line(11, 9); line(11, 14); line(16, 14); line(16, 17)
    line(10, 17); quad(7, 17, 7, 14); line(7, 9); quad(7, 6, 10, 6); line(22, 6)
    move(24, 0); line(45, 0); line(45, 6); line(38, 6); line(38, 23); line(31, 23)
    line(31, 6); line(24, 6); cg.fillPath()
}

#if ARMGT_ICON_TOOL
@main
private enum IconTool {
    static func main() throws {
        let folder = URL(fileURLWithPath: CommandLine.arguments[1])
        for base in [16, 32, 128, 256, 512] {
            for scale in [1, 2] {
                let pixels = base * scale
                let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
                let context = NSGraphicsContext(bitmapImageRep: image)!
                NSGraphicsContext.current = context
                let cg = context.cgContext
                cg.translateBy(x: 0, y: CGFloat(pixels))
                cg.scaleBy(x: CGFloat(pixels) / 100, y: -CGFloat(pixels) / 100)
                drawIcon(cg)
                NSGraphicsContext.current = nil
                let file = "icon_\(base)x\(base)" + (scale == 2 ? "@2x" : "") + ".png"
                try image.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(file))
            }
        }
    }
}
#endif
