// Draw the armGT launcher mark directly; no image files are needed at build time.
import AppKit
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
        cg.scaleBy(x: CGFloat(pixels)/1024, y: CGFloat(pixels)/1024)
        let plate = NSBezierPath(roundedRect: NSRect(x: 70, y: 70, width: 884, height: 884), xRadius: 205, yRadius: 205)
        NSGradient(starting: NSColor(srgbRed: 0.06, green: 0.12, blue: 0.19, alpha: 1),
                   ending: NSColor(srgbRed: 0.07, green: 0.32, blue: 0.38, alpha: 1))!.draw(in: plate, angle: 75)
        let mark = NSBezierPath()
        mark.move(to: NSPoint(x: 183, y: 276))
        for p in [(483,762),(629,762),(839,276),(684,276),(537,612),(339,276)] {
            mark.line(to: NSPoint(x: p.0, y: p.1))
        }
        mark.close(); NSColor.white.setFill(); mark.fill()
        let dot = NSBezierPath(ovalIn: NSRect(x: 443, y: 267, width: 150, height: 150))
        NSColor(srgbRed: 0.24, green: 0.95, blue: 0.77, alpha: 1).setFill(); dot.fill()
        NSGraphicsContext.current = nil
        let file = "icon_\(base)x\(base)" + (scale == 2 ? "@2x" : "") + ".png"
        try image.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(file))
    }
}
