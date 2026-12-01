"""Generate the Veil toolbar icons (16, 48, 128 px PNG) with the stdlib only.

The icon is a rounded indigo square with three horizontal "veil" bands, the
middle one blurred-looking (lighter). Run from anywhere:

    python extension/icons/make_icons.py
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

SIZES = (16, 48, 128)
BACKGROUND = (67, 56, 202)  # indigo
BAND = (238, 242, 255)
BAND_SOFT = (165, 180, 252)

Pixel = tuple[int, int, int, int]


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_png(width: int, height: int, pixels: list[list[Pixel]]) -> bytes:
    """Encode RGBA rows as a PNG (colour type 6, 8 bits, no filtering)."""
    raw = b"".join(b"\x00" + b"".join(bytes(p) for p in row) for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


def _inside_rounded_square(x: float, y: float, size: int, radius: float) -> bool:
    cx = min(max(x, radius), size - radius)
    cy = min(max(y, radius), size - radius)
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius**2


def draw_icon(size: int) -> list[list[Pixel]]:
    radius = size * 0.22
    bands = [(0.28, 0.38, BAND), (0.45, 0.55, BAND_SOFT), (0.62, 0.72, BAND)]
    margin = size * 0.2
    rows: list[list[Pixel]] = []
    for y in range(size):
        row: list[Pixel] = []
        for x in range(size):
            # 4x supersampling for smooth edges.
            hits = 0
            colour_sum = [0, 0, 0]
            for sy in range(4):
                for sx in range(4):
                    px, py = x + (sx + 0.5) / 4, y + (sy + 0.5) / 4
                    if not _inside_rounded_square(px, py, size, radius):
                        continue
                    hits += 1
                    colour = BACKGROUND
                    for top, bottom, band in bands:
                        if top * size <= py < bottom * size and margin <= px < size - margin:
                            colour = band
                    for i in range(3):
                        colour_sum[i] += colour[i]
            if hits == 0:
                row.append((0, 0, 0, 0))
            else:
                r, g, b = (round(c / hits) for c in colour_sum)
                row.append((r, g, b, round(255 * hits / 16)))
        rows.append(row)
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    for size in SIZES:
        path = out_dir / f"icon{size}.png"
        path.write_bytes(encode_png(size, size, draw_icon(size)))
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
