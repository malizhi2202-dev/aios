#!/usr/bin/env python3
"""Build a disposable UEFI test disk and userspace bundle using bundled tools."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
TOOLCHAIN = WORKSPACE / ".toolchain"
MSYS = TOOLCHAIN / "msys64" / "ucrt64" / "bin"
DIST = ROOT / "dist" / "ar5-qemu"
TASK_ASM = ("-Wa,-defsym,TASK_WORKSPACE_TEST=1",
            "-Wa,-defsym,FILE_WORKSPACE_TEST=1",
            "-Wa,-defsym,PACKAGE_STORE_TEST=1")


def run(argv: list[str], *, env: dict[str, str], cwd: Path = ROOT) -> None:
    print("+", subprocess.list2cmdline(argv), flush=True)
    subprocess.run(argv, cwd=cwd, env=env, check=True)


def write_fat12_esp(path: Path, efi: bytes, root_bundle: bytes) -> None:
    total_sectors = 8192
    sectors_per_cluster = 4
    reserved = 1
    fat_count = 2
    root_entries = 512
    root_sectors = root_entries * 32 // 512
    fat_sectors = 6
    data_start = reserved + fat_count * fat_sectors + root_sectors
    cluster_count = (total_sectors - data_start) // sectors_per_cluster
    cluster_size = sectors_per_cluster * 512
    image = bytearray(total_sectors * 512)
    boot = memoryview(image)[:512]
    boot[0:3] = b"\xeb\x3c\x90"
    boot[3:11] = b"MSWIN4.1"
    struct.pack_into("<HBHBHHBHHHII", boot, 11,
                     512, sectors_per_cluster, reserved, fat_count, root_entries,
                     0, 0xF8, fat_sectors, 63, 255, 0, total_sectors)
    boot[36] = 0x80
    boot[38] = 0x29
    struct.pack_into("<I", boot, 39, 0xA1052026)
    boot[43:54] = b"AIOS_EFI   "
    boot[54:62] = b"FAT12   "
    boot[510:512] = b"\x55\xaa"

    fat = bytearray(fat_sectors * 512)

    def fat_set(cluster: int, value: int) -> None:
        offset = cluster + cluster // 2
        if cluster & 1:
            fat[offset] = (fat[offset] & 0x0F) | ((value << 4) & 0xF0)
            fat[offset + 1] = (value >> 4) & 0xFF
        else:
            fat[offset] = value & 0xFF
            fat[offset + 1] = (fat[offset + 1] & 0xF0) | ((value >> 8) & 0x0F)

    fat_set(0, 0xFF8)
    fat_set(1, 0xFFF)

    def chain(first: int, count: int) -> None:
        if count == 0:
            raise ValueError("FAT files must occupy at least one cluster")
        if first + count > cluster_count + 2:
            raise ValueError("EFI image does not fit in the 4 MiB boot disk")
        for index in range(count):
            fat_set(first + index, first + index + 1 if index + 1 < count else 0xFFF)

    def allocate(data: bytes, first: int) -> tuple[int, int]:
        count = max(1, (len(data) + cluster_size - 1) // cluster_size)
        chain(first, count)
        for index in range(count):
            chunk = data[index * cluster_size:(index + 1) * cluster_size]
            sector = data_start + (first + index - 2) * sectors_per_cluster
            start = sector * 512
            image[start:start + len(chunk)] = chunk
        return first, first + count

    # Clusters 2 and 3 are the EFI and BOOT directories.
    chain(2, 1)
    chain(3, 1)
    next_cluster = 4
    efi_cluster, next_cluster = allocate(efi, next_cluster)
    root_cluster, next_cluster = allocate(root_bundle, next_cluster)

    for index in range(fat_count):
        start = (reserved + index * fat_sectors) * 512
        image[start:start + len(fat)] = fat

    def short_entry(name: bytes, attr: int, cluster: int, size: int = 0) -> bytes:
        if len(name) != 11:
            raise ValueError(f"invalid 8.3 entry: {name!r}")
        entry = bytearray(32)
        entry[:11] = name
        entry[11] = attr
        struct.pack_into("<H", entry, 26, cluster)
        struct.pack_into("<I", entry, 28, size)
        return bytes(entry)

    root_offset = (reserved + fat_count * fat_sectors) * 512
    root_dir = bytearray(root_sectors * 512)
    root_dir[0:32] = short_entry(b"EFI        ", 0x10, 2)
    root_dir[32:64] = short_entry(b"AIOSROOTBIN", 0x20, root_cluster, len(root_bundle))
    image[root_offset:root_offset + len(root_dir)] = root_dir

    def dot_entry(name: bytes, cluster: int) -> bytes:
        return short_entry(name, 0x10, cluster)

    def write_dir(cluster: int, entries: list[bytes]) -> None:
        sector = data_start + (cluster - 2) * sectors_per_cluster
        offset = sector * 512
        data = bytearray(cluster_size)
        for index, entry in enumerate(entries):
            data[index * 32:(index + 1) * 32] = entry
        image[offset:offset + len(data)] = data

    write_dir(2, [dot_entry(b".          ", 2), dot_entry(b"..         ", 0),
                  short_entry(b"BOOT       ", 0x10, 3)])
    write_dir(3, [dot_entry(b".          ", 3), dot_entry(b"..         ", 2),
                  short_entry(b"BOOTX64 EFI", 0x20, efi_cluster, len(efi))])
    path.write_bytes(image)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="uefi,task-workspace-test")
    parser.add_argument("--boot-name", default="boot-esp.raw")
    args = parser.parse_args()
    DIST.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CARGO_HOME"] = str(TOOLCHAIN / "cargo")
    env["RUSTUP_HOME"] = str(TOOLCHAIN / "rustup")
    env["PATH"] = str(TOOLCHAIN / "cargo" / "bin") + os.pathsep + str(MSYS) + os.pathsep + env.get("PATH", "")
    env["SOURCE_DATE_EPOCH"] = "1795843200"
    clang = str(MSYS / "clang.exe")
    linker = str(MSYS / "ld.lld.exe")
    for program in ("check", "init", "child"):
        symbols = TASK_ASM if program != "check" else ()
        if program != "check" and ("approval-recovery-test" in args.features or "ar5-crash-before-adapter" in args.features):
            symbols = (*symbols, "-Wa,-defsym,APPROVAL_RECOVERY_TEST=1")
        obj = DIST / f"user-{program}.o"
        elf = DIST / f"user-{program}.elf"
        run([clang, "--target=x86_64-unknown-linux-gnu", "-c", *symbols,
             str(ROOT / "user" / f"{program}.S"), "-o", str(obj)], env=env)
        run([linker, "-m", "elf_x86_64", "-z", "max-page-size=0x1000", "-T",
             str(ROOT / "user" / "link.ld"), "-o", str(elf), str(obj)], env=env)
    for app in ("alpha", "beta"):
        obj = DIST / f"package-{app}.o"
        elf = DIST / f"package-{app}.elf"
        run([clang, "--target=x86_64-unknown-linux-gnu", "-c",
             str(ROOT / "user" / f"app-{app}.S"), "-o", str(obj)], env=env)
        run([linker, "-m", "elf_x86_64", "-z", "max-page-size=0x1000", "-T",
             str(ROOT / "user" / "link.ld"), "-o", str(elf), str(obj)], env=env)
        run([str(TOOLCHAIN / "cargo" / "bin" / "cargo.exe"), "run", "--offline", "--locked",
             "--quiet", "--features", "host-package-builder", "--bin", "package-builder", "--",
             str(ROOT / "tests" / "fixtures" / f"{app}.manifest"), str(elf),
             str(ROOT / "tests" / "fixtures" / "test-signing-key.hex"),
             str(ROOT / "tests" / "fixtures" / "test-key-id.hex"),
             str(DIST / f"org.example.{app}.aiospkg")], env=env)
    packages = [(DIST / f"org.example.{app}.aiospkg").read_bytes() for app in ("alpha", "beta")]
    catalog = bytearray(b"AIOSCAT1" + bytes([len(packages)]) + bytes(7))
    for package in packages:
        catalog += struct.pack("<II", len(package), zlib.crc32(package)) + package
    (DIST / "package-catalog.bin").write_bytes(catalog)
    root_path = DIST / "AIOSROOT.BIN"
    run([sys.executable, str(ROOT / "scripts" / "make-root.py"), str(DIST), str(root_path)], env=env)
    run([str(TOOLCHAIN / "cargo" / "bin" / "cargo.exe"), "build", "--release", "--locked",
         "--features", args.features, "--target", "x86_64-unknown-uefi", "--bin", "aios-boot"], env=env)
    efi_path = ROOT / "target" / "x86_64-unknown-uefi" / "release" / "aios-boot.efi"
    esp_path = DIST / args.boot_name
    write_fat12_esp(esp_path, efi_path.read_bytes(), root_path.read_bytes())
    print(f"BOOT_ESP={esp_path} SHA256={hashlib.sha256(esp_path.read_bytes()).hexdigest()}")
    print(f"SERVICE_DISK_DIR={DIST}")
    print(f"FEATURES={args.features}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
