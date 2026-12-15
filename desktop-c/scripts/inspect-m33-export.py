#!/usr/bin/env python3
"""Read one bounded C4 file from a disposable raw service disk."""
import argparse
import hashlib
import struct
import zlib
from pathlib import Path

SECTOR = 512
REGION_FIRST = 136
REGION_SECTORS = 34
EXPECTED_PATH = b'/result.txt'

parser = argparse.ArgumentParser()
parser.add_argument('disk', type=Path)
args = parser.parse_args()
disk = args.disk.read_bytes()
if len(disk) != 4 * 1024 * 1024:
    raise SystemExit('unexpected service disk size')

manifests = []
for bank in (0, 1):
    first = REGION_FIRST + bank * (REGION_SECTORS // 2)
    block = disk[first * SECTOR:(first + 1) * SECTOR]
    if block[:8] != b'AIOSFS04':
        continue
    crc, = struct.unpack_from('<I', block, 508)
    if zlib.crc32(block[:508]) != crc:
        raise SystemExit(f'bank {bank} manifest CRC mismatch')
    generation, = struct.unpack_from('<Q', block, 8)
    count = block[16]
    capacity, = struct.unpack_from('<H', block, 17)
    if not 1 <= count <= 8 or capacity != 16:
        raise SystemExit(f'bank {bank} manifest layout invalid')
    manifests.append((generation, bank, first, block, count))
if not manifests:
    raise SystemExit('no valid workspace 12 manifest')
generation, bank, first, block, count = max(manifests)
for index in range(count):
    entry = block[24 + index * 48:24 + (index + 1) * 48]
    path_len = entry[0]
    path = entry[1:1 + path_len]
    if path != EXPECTED_PATH:
        continue
    length, = struct.unpack_from('<I', entry, 33)
    start, sectors = struct.unpack_from('<HH', entry, 37)
    data_crc, = struct.unpack_from('<I', entry, 41)
    if length != 5 or sectors != 1 or start + sectors > 16:
        raise SystemExit('exported file layout invalid')
    data = disk[(first + 1 + start) * SECTOR:(first + 1 + start + sectors) * SECTOR]
    if zlib.crc32(data[:length]) != data_crc:
        raise SystemExit('exported file CRC mismatch')
    if data[:length] != b'olleh':
        raise SystemExit('exported file did not match task result')
    print(f'EXPORT_READBACK_PASS generation={generation} bank={bank} lba={first + 1 + start}')
    print('path=' + path.decode('ascii'))
    print('bytes_sha256=' + hashlib.sha256(data[:length]).hexdigest().upper())
    print('disk_sha256=' + hashlib.sha256(disk).hexdigest().upper())
    break
else:
    raise SystemExit('exported result.txt missing from workspace 12')
