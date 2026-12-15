#!/usr/bin/env python3
"""Convert QEMU's binary screendump to PNG without image-library dependencies."""
from pathlib import Path
import struct
import sys
import zlib


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def main() -> None:
    source, target = map(Path, sys.argv[1:3])
    data = source.read_bytes()
    header = data.split(b"\n", 3)
    if len(header) != 4 or header[0] != b"P6" or header[2] != b"255":
        raise SystemExit("expected simple QEMU P6 screendump")
    width, height = map(int, header[1].split())
    pixels = header[3]
    if len(pixels) != width * height * 3:
        raise SystemExit("screendump pixel count mismatch")
    scanlines = b"".join(b"\0" + pixels[row * width * 3:(row + 1) * width * 3]
                         for row in range(height))
    target.write_bytes(b"\x89PNG\r\n\x1a\n"
                       + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                       + chunk(b"IDAT", zlib.compress(scanlines, 9))
                       + chunk(b"IEND", b""))


if __name__ == "__main__":
    main()
