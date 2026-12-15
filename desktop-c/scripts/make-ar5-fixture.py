#!/usr/bin/env python3
"""Create a new, test-only 4 MiB raw service disk for AR-5 QEMU."""
from pathlib import Path
import argparse
import hashlib
import struct

SECTOR = 512
SECTORS = 8192
MARKER_LBA = 63
MARKER = b"AIOS-M32-AR5-DISPOSABLE-20261130"
FILE_REGIONS = (range(64, 132), range(136, 170), range(2304, 2542))
APPROVAL_REGIONS = (range(132, 136), range(170, 172), range(2542, 2558))
PACKAGE_REGION = range(256, 2304)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    path = args.path.resolve()
    expected_parent = (Path(__file__).resolve().parent.parent / "dist" / "ar5-qemu").resolve()
    if path.parent != expected_parent or path.suffix != ".raw":
        raise SystemExit("refusing service disk outside dist/ar5-qemu or with a non-.raw suffix")
    if path.is_symlink() or path.exists():
        raise SystemExit("refusing to overwrite an existing service disk")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as image:
        for lba in range(SECTORS):
            image.write(struct.pack("<I", lba) * (SECTOR // 4))
        image.seek(MARKER_LBA * SECTOR)
        image.write(MARKER + bytes(SECTOR - len(MARKER)))
        for region in (*FILE_REGIONS, *APPROVAL_REGIONS, PACKAGE_REGION):
            for lba in region:
                image.seek(lba * SECTOR)
                image.write(bytes(SECTOR))
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    print(f"SERVICE_DISK={path}")
    print(f"SERVICE_DISK_BYTES={path.stat().st_size}")
    print(f"SERVICE_DISK_SHA256={digest}")
    print(f"MARKER_LBA={MARKER_LBA}; FILE_WINDOWS=64..131,136..169,2304..2541; "
          f"APPROVAL_WINDOWS=132..135,170..171,2542..2557")
    print(f"PACKAGE_LBAS={PACKAGE_REGION.start}..{PACKAGE_REGION.stop - 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
