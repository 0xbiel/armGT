"""Build the drag-to-install disk image from the same signed app as the update ZIP."""
import sys
import tempfile
from pathlib import Path

from dmgbuild import build_dmg
from PIL import Image, ImageDraw, ImageFont


def artwork(directory, version, scale):
    s = scale * 3
    canvas = Image.new('RGB', (660 * s, 400 * s), '#1e1e1e')
    pen = ImageDraw.Draw(canvas)

    def points(*coords):
        return [int(n * s) for n in coords]

    def label(x, y, text, size, face, color):
        font = ImageFont.truetype('/System/Library/Fonts/' + face, size * s)
        pen.text(points(x, y), text, color, font=font, anchor='lm')

    # Sweeping circuit contours behind the header and the installation lane.
    for i in range(24):
        pen.rounded_rectangle(points(396 + i * 7, -258, 814 + i * 7, 96 + i * 7),
                              radius=120 * s, outline='#28313c', width=s)
    for i, color in enumerate(('#277aff', '#ff3445')):
        x = 36 + i * 26
        pen.polygon(points(x, 58, x + 12, 31, x + 34, 31, x + 22, 58), color)
    label(106, 44, 'armGT', 30, 'Supplemental/Arial Bold Italic.ttf', 'white')
    label(38, 89, 'Drag armGT to Applications', 22, 'SFNS.ttf', '#eeeeef')
    label(493, 45, 'APPLE SILICON', 13, 'Menlo.ttc', '#a8bedf')
    for x in (161, 499):
        pen.rounded_rectangle(points(x - 96, 127, x + 96, 311), radius=s * 28,
                              fill='#292a2e', outline='#43454b', width=s)
    for i, shade in enumerate(('#204f99', '#2d81ff', '#ff394b')):
        x = 288 + i * 30
        pen.polygon(points(x, 181, x + 13, 181, x + 30, 203, x + 13, 225, x, 225, x + 17, 203), shade)
    pen.line(points(38, 342, 622, 342), '#383a40', s)
    label(38, 369, 'Open armGT from Applications after copying.', 14, 'SFNS.ttf', '#c1c3c9')
    label(559, 369, 'v' + version, 13, 'Menlo.ttc', '#c1c3c9')
    suffix = '@2x' if scale == 2 else ''
    canvas.resize((660 * scale, 400 * scale), Image.Resampling.LANCZOS).save(
        directory / f'install{suffix}.png', dpi=(72 * scale, 72 * scale))


if __name__ == '__main__':
    app, version, output = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        for scale in (1, 2):
            artwork(Path(work), version, scale)
        build_dmg(output, 'armGT ' + version, settings={
            'files': [app], 'symlinks': {'Applications': '/Applications'},
            'icon': str(Path(app) / 'Contents/Resources/armGT.icns'),
            'background': str(Path(work) / 'install.png'),
            'window_rect': ((170, 140), (660, 400)), 'icon_size': 108, 'text_size': 13,
            'icon_locations': {'armGT.app': (161, 203), 'Applications': (499, 203)},
            'format': 'UDZO', 'size': '160M', 'shrink': False,
        })
