"""
On-screen telemetry panels for the Project 2 videos.

Text sits on see-through black panels: labels on the left in gray, values on the right in
white, like a flight display. The font is IBM Plex Mono (SIL Open Font License, see
fonts/OFL.txt). Every character has the same width, so
changing numbers do not jitter.
"""
import os
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
PANEL_ALPHA = 0.62              # opacity of the black behind the text
WHITE, LABEL, DIM, RULE = (240, 242, 244), (172, 178, 184), (130, 136, 142), (92, 97, 102)
GOAL = (90, 225, 110)
PAD = 18                        # px between panel edge and text
ROW = 32                        # px per table row
WHEEL_COL = 74                  # px per column when a value has several parts


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "IBMPlexMono-SemiBold.ttf" if bold else "IBMPlexMono-Medium.ttf"), size)


TITLE, BODY, SMALL = font(22, bold=True), font(19), font(16)


def shade(img, box, alpha=PANEL_ALPHA):
    """Darken a rectangle of `img` in place (see-through black)."""
    box = tuple(int(v) for v in box)
    region = img.crop(box)
    img.paste(Image.blend(region, Image.new("RGB", region.size), alpha), box)


def panel_height(n_rows):
    return PAD + 34 + 12 + ROW * n_rows + PAD - 6


def telemetry_panel(img, x, y, width, title, rows, key_color=None):
    """Panel with a title and label/value rows. A value is a string, or a list of strings
    drawn in fixed right-aligned columns. A row may have a third entry, the value's color.
    `key_color` draws a short line before the title: the color of that run's path."""
    height = panel_height(len(rows))
    shade(img, (x, y, x + width, y + height))
    d = ImageDraw.Draw(img)
    left, right = x + PAD, x + width - PAD
    cy = y + PAD + 14
    tx = left
    if key_color is not None:
        d.line([(left, cy), (left + 26, cy)], fill=key_color, width=5)
        tx += 38
    d.text((tx, cy), title, fill=WHITE, font=TITLE, anchor="lm")
    cy += 27
    d.line([(left, cy), (right, cy)], fill=RULE, width=1)
    cy += 5 + ROW // 2
    for label, value, *color in rows:
        fill = color[0] if color else WHITE
        d.text((left, cy), label, fill=LABEL, font=BODY, anchor="lm")
        parts = value if isinstance(value, (list, tuple)) else [value]
        for k, part in enumerate(reversed(parts)):
            d.text((right - k * WHEEL_COL, cy), part, fill=fill, font=BODY, anchor="rm")
        cy += ROW
    return height


def caption(img, x, y, text):
    """One line of text on a see-through panel."""
    d = ImageDraw.Draw(img)
    w = d.textlength(text, font=BODY)
    shade(img, (x, y, x + w + 2 * PAD, y + 44))
    ImageDraw.Draw(img).text((x + PAD, y + 22), text, fill=WHITE, font=BODY, anchor="lm")


def map_panel(img, map_img, right, bottom, title, size_text, scale_px, scale_text, path_color, goal=False):
    """Map with a header (title, size) and a footer (scale bar, symbol key), so no text is
    drawn on top of the map itself. `right`, `bottom` is the panel's lower-right corner."""
    m, head, foot = 10, 38, 36
    w, h = map_img.width + 2 * m, map_img.height + head + foot
    x, y = right - w, bottom - h
    shade(img, (x, y, right, bottom))
    img.paste(map_img, (x + m, y + head))
    d = ImageDraw.Draw(img)
    cy = y + head // 2
    d.text((x + m, cy), title, fill=WHITE, font=SMALL, anchor="lm")
    d.text((right - m, cy), size_text, fill=LABEL, font=SMALL, anchor="rm")
    # scale bar with end ticks
    cy = bottom - foot // 2
    sx = x + m
    d.line([(sx, cy), (sx + scale_px, cy)], fill=WHITE, width=2)
    for tx in (sx, sx + scale_px):
        d.line([(tx, cy - 5), (tx, cy + 5)], fill=WHITE, width=2)
    d.text((sx + scale_px + 9, cy), scale_text, fill=LABEL, font=SMALL, anchor="lm")
    # symbol key, right to left
    cx = right - m
    for name in (["Goal"] if goal else []) + ["Rover", "Start"]:
        d.text((cx, cy), name, fill=LABEL, font=SMALL, anchor="rm")
        cx -= d.textlength(name, font=SMALL) + 12
        if name == "Start":
            d.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], outline=WHITE, width=2)
        elif name == "Rover":
            d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=path_color)
        else:
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=GOAL, width=2)
        cx -= 18
