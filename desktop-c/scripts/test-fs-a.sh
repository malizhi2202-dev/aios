#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for variant in missing corrupt oversize; do
    out="dist/fs-a-$variant"
    AIOS_OUTPUT_DIR="$out" AIOS_FIXTURE="$variant" bash scripts/build-iso.sh
    case "$variant" in
        missing)  expected="AIOS SELFTEST FAIL ROOT READ 0x800000000000000e";;
        corrupt)  expected="AIOS SELFTEST FAIL ROOT BUNDLE Checksum";;
        oversize) expected="AIOS SELFTEST FAIL ROOT READ 0x8000000000000002";;
    esac
    AIOS_OUTPUT_DIR="$out" AIOS_EXPECT_ROOT_REJECT="$expected" python3 scripts/test-qemu.py
done
