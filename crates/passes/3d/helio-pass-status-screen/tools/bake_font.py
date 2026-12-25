#!/usr/bin/env python3
"""Bakes the status screen's glyph atlas: a signed distance field of printable
ASCII in IBM Plex Sans Regular and Bold (SIL OFL 1.1, assets/OFL.txt).

Writes assets/status_font.r8 (the atlas, one byte a texel, row by row) and
src/font_data.rs (its size and each glyph's metrics). Python 3 alone: it reads
the TrueType tables it needs itself.

    python bake_font.py <dir with IBMPlexSans-{Regular,Bold}.ttf>
"""
import math
import os
import struct
import sys

EM = 32          # atlas texels per em
SPREAD = 4       # texels of distance stored either side of an edge
WIDTH = 512      # atlas width
FIRST, LAST = 32, 126
STEPS = 8        # line segments per quadratic curve


class Font:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.d = f.read()
        count = struct.unpack_from(">H", self.d, 4)[0]
        self.tables = {}
        for i in range(count):
            tag, _, offset, length = struct.unpack_from(">4sIII", self.d, 12 + 16 * i)
            self.tables[tag.decode()] = (offset, length)
        head = self.tables["head"][0]
        self.upem = self.u16(head + 18)
        self.long_loca = self.i16(head + 50) == 1
        self.metrics_count = self.u16(self.tables["hhea"][0] + 34)
        self.cmap = self.read_cmap()

    def u16(self, o):
        return struct.unpack_from(">H", self.d, o)[0]

    def i16(self, o):
        return struct.unpack_from(">h", self.d, o)[0]

    def u32(self, o):
        return struct.unpack_from(">I", self.d, o)[0]

    def read_cmap(self):
        base = self.tables["cmap"][0]
        for i in range(self.u16(base + 2)):
            platform, _ = self.u16(base + 4 + 8 * i), self.u16(base + 6 + 8 * i)
            sub = base + self.u32(base + 8 + 8 * i)
            if platform in (0, 3) and self.u16(sub) == 4:
                return self.format4(sub)
        raise SystemExit("no format 4 cmap")

    def format4(self, sub):
        seg = self.u16(sub + 6) // 2
        ends = sub + 14
        starts = ends + 2 * seg + 2
        deltas = starts + 2 * seg
        ranges = deltas + 2 * seg
        mapping = {}
        for code in range(FIRST, LAST + 1):
            for s in range(seg):
                if code <= self.u16(ends + 2 * s):
                    start = self.u16(starts + 2 * s)
                    if code >= start:
                        delta = self.u16(deltas + 2 * s)
                        ro = self.u16(ranges + 2 * s)
                        if ro == 0:
                            mapping[code] = (code + delta) & 0xFFFF
                        else:
                            g = self.u16(ranges + 2 * s + ro + 2 * (code - start))
                            mapping[code] = (g + delta) & 0xFFFF if g else 0
                    break
        return mapping

    def advance(self, glyph):
        hmtx = self.tables["hmtx"][0]
        return self.u16(hmtx + 4 * min(glyph, self.metrics_count - 1))

    def offset(self, glyph):
        loca = self.tables["loca"][0]
        if self.long_loca:
            return self.u32(loca + 4 * glyph), self.u32(loca + 4 * glyph + 4)
        return 2 * self.u16(loca + 2 * glyph), 2 * self.u16(loca + 2 * glyph + 2)

    def contours(self, glyph):
        """The glyph's outline as polylines in font units."""
        start, end = self.offset(glyph)
        if start == end:
            return []
        o = self.tables["glyf"][0] + start
        n = self.i16(o)
        if n < 0:
            return self.composite(o + 10)
        o += 10
        ends = [self.u16(o + 2 * i) for i in range(n)]
        o += 2 * n
        o += 2 + self.u16(o)
        total = ends[-1] + 1
        flags = []
        while len(flags) < total:
            flag = self.d[o]
            o += 1
            flags.append(flag)
            if flag & 8:
                flags.extend([flag] * self.d[o])
                o += 1
        coords = []
        for short, same in ((2, 16), (4, 32)):
            value, out = 0, []
            for flag in flags:
                if flag & short:
                    value += self.d[o] if flag & same else -self.d[o]
                    o += 1
                elif not flag & same:
                    value += self.i16(o)
                    o += 2
                out.append(value)
            coords.append(out)
        points = [(x, y, f & 1) for x, y, f in zip(coords[0], coords[1], flags)]
        out, first = [], 0
        for last in ends:
            out.append(flatten(points[first:last + 1]))
            first = last + 1
        return out

    def composite(self, o):
        out = []
        while True:
            flags, glyph = self.u16(o), self.u16(o + 2)
            o += 4
            if flags & 1:
                dx, dy = self.i16(o), self.i16(o + 2)
                o += 4
            else:
                dx, dy = struct.unpack_from(">bb", self.d, o)
                o += 2
            if not flags & 2:
                raise SystemExit("composite placed by points")
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            if flags & 8:
                a = d = self.i16(o) / 16384
                o += 2
            elif flags & 64:
                a, d = self.i16(o) / 16384, self.i16(o + 2) / 16384
                o += 4
            elif flags & 128:
                a, b, c, d = (self.i16(o + 2 * i) / 16384 for i in range(4))
                o += 8
            for contour in self.contours(glyph):
                out.append([(a * x + c * y + dx, b * x + d * y + dy) for x, y in contour])
            if not flags & 32:
                return out


def flatten(points):
    """A closed TrueType contour (on/off curve points) as a polyline."""
    expanded = []
    for i, p in enumerate(points):
        q = points[(i + 1) % len(points)]
        expanded.append(p)
        if not p[2] and not q[2]:
            expanded.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, 1))
    start = next(i for i, p in enumerate(expanded) if p[2])
    expanded = expanded[start:] + expanded[:start]
    expanded.append(expanded[0])
    line = [expanded[0][:2]]
    i = 1
    while i < len(expanded):
        p = expanded[i]
        if p[2]:
            line.append(p[:2])
            i += 1
        else:
            a, c, b = line[-1], p, expanded[i + 1]
            for s in range(1, STEPS + 1):
                t = s / STEPS
                u = 1 - t
                line.append((u * u * a[0] + 2 * u * t * c[0] + t * t * b[0],
                             u * u * a[1] + 2 * u * t * c[1] + t * t * b[1]))
            i += 2
    return line


def field(contours, scale):
    """(left, top, width, height, bytes) of the glyph's distance field, in
    texels; left and top are from the pen position on the baseline, y down."""
    segments = []
    for contour in contours:
        pts = [(x * scale, -y * scale) for x, y in contour]
        segments += [(a, b) for a, b in zip(pts, pts[1:]) if a != b]
    xs = [p[0] for s in segments for p in s]
    ys = [p[1] for s in segments for p in s]
    left, top = math.floor(min(xs)) - SPREAD, math.floor(min(ys)) - SPREAD
    w, h = math.ceil(max(xs)) + SPREAD - left, math.ceil(max(ys)) + SPREAD - top
    out = bytearray(w * h)
    for j in range(h):
        py = top + j + 0.5
        crossings = sorted(
            (ax + (py - ay) * (bx - ax) / (by - ay), 1 if by > ay else -1)
            for (ax, ay), (bx, by) in segments
            if (ay <= py) != (by <= py))
        near = [s for s in segments
                if min(s[0][1], s[1][1]) - SPREAD <= py <= max(s[0][1], s[1][1]) + SPREAD]
        for i in range(w):
            px = left + i + 0.5
            best = SPREAD * SPREAD
            for (ax, ay), (bx, by) in near:
                dx, dy = bx - ax, by - ay
                t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
                t = 0.0 if t < 0 else 1.0 if t > 1 else t
                d = (px - ax - dx * t) ** 2 + (py - ay - dy * t) ** 2
                if d < best:
                    best = d
            winding = sum(s for x, s in crossings if x < px)
            d = math.sqrt(best) * (1 if winding else -1)
            out[j * w + i] = max(0, min(255, round(255 * (0.5 + d / (2 * SPREAD)))))
    return left, top, w, h, bytes(out)


def main():
    source = sys.argv[1]
    crate = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    glyphs = []
    for weight in ("Regular", "Bold"):
        font = Font(os.path.join(source, f"IBMPlexSans-{weight}.ttf"))
        for code in range(FIRST, LAST + 1):
            glyph = font.cmap[code]
            contours = font.contours(glyph)
            box = field(contours, EM / font.upem) if contours else (0, 0, 0, 0, b"")
            glyphs.append((font.advance(glyph) / font.upem, box))

    # Shelf packing, tallest first.
    places = {}
    x = y = shelf = 0
    for index in sorted(range(len(glyphs)), key=lambda i: -glyphs[i][1][3]):
        w, h = glyphs[index][1][2], glyphs[index][1][3]
        if x + w > WIDTH:
            x, y, shelf = 0, y + shelf, 0
        places[index] = (x, y)
        x += w
        shelf = max(shelf, h)
    height = (y + shelf + 3) // 4 * 4
    atlas = bytearray(WIDTH * height)
    for index, (_, (_, _, w, h, data)) in enumerate(glyphs):
        ax, ay = places[index]
        for row in range(h):
            start = (ay + row) * WIDTH + ax
            atlas[start:start + w] = data[row * w:(row + 1) * w]
    with open(os.path.join(crate, "assets", "status_font.r8"), "wb") as f:
        f.write(atlas)

    rows = []
    for index, (advance, (left, top, w, h, _)) in enumerate(glyphs):
        ax, ay = places[index]
        rows.append(f"    g({advance:.4f}, [{ax}, {ay}, {w}, {h}], [{left}, {top}]),")
    text = (
        "//! Generated by `tools/bake_font.py`; do not edit.\n\n"
        "use crate::font::{g, Glyph};\n\n"
        f"pub const ATLAS_SIZE: [u32; 2] = [{WIDTH}, {height}];\n"
        "/// Atlas texels per em.\n"
        f"pub const EM: f32 = {EM}.0;\n"
        "/// Texels of distance the field stores either side of an edge.\n"
        f"pub const SPREAD: f32 = {SPREAD}.0;\n\n"
        "/// Printable ASCII, regular then bold.\n"
        "#[rustfmt::skip]\n"
        f"pub const GLYPHS: [Glyph; {len(glyphs)}] = [\n" + "\n".join(rows) + "\n];\n")
    with open(os.path.join(crate, "src", "font_data.rs"), "w", newline="\n") as f:
        f.write(text)
    print(f"{WIDTH}x{height} = {WIDTH * height} bytes")


if __name__ == "__main__":
    main()
