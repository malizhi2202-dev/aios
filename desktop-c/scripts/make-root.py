#!/usr/bin/env python3
import os, pathlib, struct, sys, zlib
dist, out = map(pathlib.Path, sys.argv[1:])
parts = [(dist / f"user-{x}.elf").read_bytes() for x in ("check", "init", "child")]
parts.append((dist / "package-catalog.bin").read_bytes())
buf = bytearray(b"AIOSRB02")
for part in parts:
    if not part:
        raise SystemExit("empty root member")
    buf.extend(struct.pack("<II", len(part), zlib.crc32(part)))
buf.extend(b"".join(parts))
if len(buf) > 640 * 1024:
    raise SystemExit("root exceeds firmware buffer")
if os.environ.get("AIOS_FIXTURE") == "corrupt":
    buf[-1] ^= 1
out.write_bytes(buf)
