#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

output=dist
mkdir -p "$output"
key="tests/fixtures/test-signing-key.hex"
key_id="tests/fixtures/test-key-id.hex"

for app in alpha beta; do
    cargo run --offline --locked --quiet --features host-package-builder --bin package-builder -- \
        "tests/fixtures/${app}.manifest" "dist/package-${app}.elf" "$key" "$key_id" \
        "$output/org.example.${app}.aiospkg"
done

python3 - "$output" <<'PY'
import pathlib, struct, sys, zlib

out = pathlib.Path(sys.argv[1])
packages = [(out / f"org.example.{name}.aiospkg").read_bytes() for name in ("alpha", "beta")]
if any(not item for item in packages):
    raise SystemExit("empty package fixture")
catalog = bytearray(b"AIOSCAT1")
catalog.append(len(packages))
catalog.extend(bytes(7))
for package in packages:
    catalog.extend(struct.pack("<II", len(package), zlib.crc32(package)))
    catalog.extend(package)
(out / "package-catalog.bin").write_bytes(catalog)
print(f"AIOS PACKAGE CATALOG BUILT packages={len(packages)} bytes={len(catalog)}")
PY
