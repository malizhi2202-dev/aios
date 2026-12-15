#!/usr/bin/env python3
"""Run one disposable QEMU guest and enforce the AR-5 serial/disk gate."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
DIST = ROOT / "dist" / "ar5-qemu"
QEMU = WORKSPACE / ".toolchain" / "msys64" / "ucrt64" / "bin" / "qemu-system-x86_64.exe"
QEMU_SHARE = WORKSPACE / ".toolchain" / "msys64" / "ucrt64" / "share" / "qemu"
FIRMWARE = QEMU_SHARE / "edk2-x86_64-code.fd"
VARS_TEMPLATE = QEMU_SHARE / "edk2-i386-vars.fd"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def changed_lbas(before: bytes, after: bytes) -> list[int]:
    return [lba for lba in range(len(before) // 512)
            if before[lba * 512:(lba + 1) * 512] != after[lba * 512:(lba + 1) * 512]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--service-disk", type=Path, default=DIST / "approval-service.raw")
    parser.add_argument("--boot-esp", type=Path, default=DIST / "boot-esp.raw")
    parser.add_argument("--run", default="red")
    parser.add_argument("--baseline-marker", default="AIOS TASK WORKFLOW PASS")
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--allow-disk-change", action="store_true")
    parser.add_argument("--expected-exit-code", type=int, default=33)
    args = parser.parse_args()
    required = args.require or ["AIOS AR5 QEMU PASS"]
    service = args.service_disk.resolve()
    if not service.is_file() or service.is_symlink() or service.stat().st_size != 4 * 1024 * 1024:
        raise SystemExit("service disk must be a regular 4 MiB .raw file")
    if service.parent != DIST.resolve() or service.suffix != ".raw":
        raise SystemExit("service disk must be inside dist/ar5-qemu and end in .raw")
    boot_esp = args.boot_esp.resolve()
    if boot_esp.parent != DIST.resolve() or boot_esp.suffix != ".raw":
        raise SystemExit("boot ESP must be inside dist/ar5-qemu and end in .raw")
    if not all(path.is_file() for path in (QEMU, FIRMWARE, VARS_TEMPLATE, boot_esp)):
        raise SystemExit("QEMU, EDK2 firmware, variables template, or boot-esp.raw is missing")
    DIST.mkdir(parents=True, exist_ok=True)
    vars_path = DIST / f"vars-{args.run}.fd"
    serial_path = DIST / f"qemu-{args.run}-serial.log"
    process_path = DIST / f"qemu-{args.run}-process.log"
    for path in (vars_path, serial_path, process_path):
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing run evidence: {path}")
    shutil.copyfile(VARS_TEMPLATE, vars_path)
    disk_before = service.read_bytes()
    # The current test ATA driver talks legacy primary-master PIO ports.
    args_qemu = [str(QEMU), "-machine", "pc,accel=tcg", "-m", "64",
                 "-drive", f"if=pflash,format=raw,readonly=on,file={FIRMWARE}",
                 "-drive", f"if=pflash,format=raw,file={vars_path}",
                 "-drive", f"file={service},format=raw,if=ide,index=0,cache=writeback",
                 "-drive", f"file={boot_esp},format=raw,if=ide,index=1",
                 "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
                 "-boot", "order=c", "-display", "none", "-monitor", "none",
                 "-serial", f"file:{serial_path}", "-nic", "none", "-no-reboot"]
    env = os.environ.copy()
    env["QEMU_AUDIO_DRV"] = "none"
    print("QEMU_ARGS=" + subprocess.list2cmdline(args_qemu), flush=True)
    started = time.perf_counter()
    outcome = "timed out"
    exit_code: int | None = None
    with process_path.open("xb") as proc_log:
        process = subprocess.Popen(args_qemu, stdout=proc_log, stderr=subprocess.STDOUT,
                                   env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while time.perf_counter() - started < args.timeout_seconds:
                serial = serial_path.read_text(errors="replace") if serial_path.exists() else ""
                if any(marker in serial for marker in required):
                    outcome = "required marker observed"
                    break
                if args.baseline_marker in serial:
                    outcome = "baseline guest complete; AR-5 marker absent"
                    break
                if "AIOS SELFTEST FAIL" in serial or "AIOS AR5 FAIL" in serial:
                    outcome = "guest emitted failure marker"
                    break
                exit_code = process.poll()
                if exit_code is not None:
                    outcome = "QEMU exited"
                    break
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                if outcome == "required marker observed":
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                else:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            exit_code = process.returncode
    disk_after = service.read_bytes()
    differences = changed_lbas(disk_before, disk_after)
    # The same disposable disk hosts the accepted M2.3 package fixture
    # at 256..2303, plus AR-5 file and approval windows at 64..135.
    allowed = set(range(64, 136)) | set(range(256, 2304))
    unauthorized = [lba for lba in differences if lba not in allowed]
    serial = serial_path.read_text(errors="replace") if serial_path.exists() else ""
    missing = [marker for marker in required if marker not in serial]
    print(f"OUTCOME={outcome}")
    print(f"QEMU_EXIT_CODE={exit_code}")
    print(f"SERIAL_SHA256={digest(serial_path) if serial_path.exists() else 'MISSING'}")
    print(f"SERVICE_DISK_BEFORE_SHA256={hashlib.sha256(disk_before).hexdigest().upper()}")
    print(f"SERVICE_DISK_AFTER_SHA256={hashlib.sha256(disk_after).hexdigest().upper()}")
    print(f"CHANGED_LBAS={differences}")
    print(f"UNAUTHORIZED_CHANGED_LBAS={unauthorized}")
    if missing:
        print(f"MISSING_REQUIRED_MARKERS={missing}")
    if outcome == "required marker observed" and exit_code != args.expected_exit_code:
        print(f"FAIL expected QEMU exit code {args.expected_exit_code}, got {exit_code}")
        return 1
    if unauthorized:
        print("FAIL service disk writes escaped the authorized AR-5 test window")
        return 1
    if differences and not args.allow_disk_change:
        print("FAIL disk changed without --allow-disk-change")
        return 1
    if missing:
        print("FAIL required AR-5 guest markers were not observed")
        return 1
    print("PASS AR-5 required guest markers and disk window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
