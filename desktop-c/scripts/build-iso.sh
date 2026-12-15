#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/build-user.sh
bash scripts/build-package-fixtures.sh
export SOURCE_DATE_EPOCH=1795843200
output="${AIOS_OUTPUT_DIR:-dist}"
cargo build --release --locked --features "${AIOS_FEATURES:-uefi}" --target x86_64-unknown-uefi --bin aios-boot
mkdir -p "$output"
work=$(mktemp -d "$output/.iso-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
tree="$work/tree"
mkdir -p "$tree/EFI/BOOT"
cp target/x86_64-unknown-uefi/release/aios-boot.efi "$tree/EFI/BOOT/BOOTX64.EFI"
touch -d "@$SOURCE_DATE_EPOCH" "$tree/EFI/BOOT/BOOTX64.EFI"
truncate -s 4M "$tree/esp.img"
mkfs.fat --invariant -F 12 -n AIOS_EFI "$tree/esp.img" >/dev/null
MTOOLS_SKIP_CHECK=1 mmd -i "$tree/esp.img" ::/EFI ::/EFI/BOOT
MTOOLS_SKIP_CHECK=1 mcopy -m -i "$tree/esp.img" "$tree/EFI/BOOT/BOOTX64.EFI" ::/EFI/BOOT/BOOTX64.EFI
python3 scripts/make-root.py dist "$work/AIOSROOT.BIN"
if [[ "${AIOS_FIXTURE:-}" == "oversize" ]]; then truncate -s 131073 "$work/AIOSROOT.BIN"; fi
touch -d "@$SOURCE_DATE_EPOCH" "$work/AIOSROOT.BIN"
if [[ "${AIOS_FIXTURE:-}" != "missing" ]]; then
    mcopy -m -i "$tree/esp.img" "$work/AIOSROOT.BIN" ::/AIOSROOT.BIN
fi
xorriso -as mkisofs -quiet -R -V AIOS -e esp.img -no-emul-boot -o "$work/aios-x86_64.iso" "$tree"
mv "$work/aios-x86_64.iso" "$output/aios-x86_64.iso"
(cd "$output" && sha256sum aios-x86_64.iso > SHA256SUMS)
