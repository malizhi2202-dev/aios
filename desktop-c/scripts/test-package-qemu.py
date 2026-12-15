#!/usr/bin/env python3
"""Fresh QEMU acceptance for package install, invocation, revocation and storage faults."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
REGION_START = 256 * 512
REGION_END = 2304 * 512
DISK_BYTES = 8192 * 512
PASS = "AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def qemu_path(value: Path | str) -> str:
    raw = str(value)
    if raw.startswith("/"):
        cygpath = shutil.which("cygpath")
        if cygpath:
            try:
                return subprocess.check_output([cygpath, "-m", raw], text=True).strip()
            except subprocess.CalledProcessError:
                pass
    return raw.replace("\\", "/")


def require_ordered(text: str, markers: list[str], label: str) -> None:
    cursor = -1
    for marker in markers:
        found = text.find(marker, cursor + 1)
        if found < 0:
            raise RuntimeError(f"{label}: missing or out-of-order marker: {marker}")
        cursor = found


def verify_success(log: str, expected_inventory: str, tag: str) -> None:
    if "AIOS SELFTEST FAIL" in log or PASS not in log:
        raise RuntimeError(f"{tag}: guest did not complete cleanly")
    if expected_inventory not in log:
        raise RuntimeError(f"{tag}: missing cold-store inventory {expected_inventory!r}")
    require_ordered(log, [
        expected_inventory,
        "AIOS PACKAGE INSTALL PASS count=2",
        "AIOS PACKAGE INVOKE PASS app=org.example.alpha capability=alpha.echo.v1 bytes=6",
        "AIOS PACKAGE INVOKE PASS app=org.example.beta capability=beta.echo.v1 bytes=16",
        "AIOS PACKAGE INVOKE DENIED caller=8 result=-13",
        "AIOS PACKAGE REVOKE app=org.example.alpha",
        "AIOS PACKAGE INVOKE DENIED caller=7 result=-2",
        PASS,
    ], tag)
    for marker in (
        "AIOS EFI ENTRY", "AIOS EXIT_BOOT_SERVICES OK", "AIOS M0 MEMORY PASS",
        "AIOS USER IO DENIED", "AIOS USER TEXT WRITE DENIED", "AIOS USER DATA EXEC DENIED",
        "AIOS HW PF CONTAINED", "AIOS M1 PASS", "AIOS M2.1 PASS",
    ):
        if marker not in log:
            raise RuntimeError(f"{tag}: missing baseline regression marker {marker}")


def audit_disk(path: Path, tag: str, require_package_bytes: bool = True) -> dict[str, object]:
    data = path.read_bytes()
    if len(data) != DISK_BYTES:
        raise RuntimeError(f"{tag}: disk length {len(data)} != {DISK_BYTES}")
    if any(data[:REGION_START]) or any(data[REGION_END:]):
        raise RuntimeError(f"{tag}: nonzero bytes escaped package LBA 256..2303")
    if require_package_bytes and not any(data[REGION_START:REGION_END]):
        raise RuntimeError(f"{tag}: package store region remained empty")
    return {
        "sha256": sha256(path),
        "changed_sectors": sum(
            1 for sector in range(8192)
            if any(data[sector * 512:(sector + 1) * 512])
        ),
        "allowed_range": "LBA 256..2303 inclusive",
        "outside_range_zero": True,
        "package_bytes_present": any(data[REGION_START:REGION_END]),
    }


def run_guest(
    *, tag: str, run_dir: Path, iso: Path, disk: Path, qemu: str,
    firmware_code: Path, firmware_vars: Path, qemu_data: Path, timeout: int,
    fault: str | None = None,
) -> tuple[str, Path]:
    vars_copy = run_dir / f"vars-{tag}.fd"
    shutil.copyfile(firmware_vars, vars_copy)
    serial = run_dir / f"{tag}-serial.log"
    stdout = run_dir / f"{tag}-qemu.stdout.log"
    stderr = run_dir / f"{tag}-qemu.stderr.log"
    drive = disk.name
    if fault:
        event = "write_aio" if fault == "write" else "flush_to_disk"
        config = run_dir / f"inject-{fault}.conf"
        contents = f'[inject-error]\nevent = "{event}"\nerrno = "5"\n'
        if fault == "write":
            contents += 'sector = "257"\n'
        config.write_text(contents, encoding="ascii")
        drive = f"blkdebug:{config.name}:{disk.name}"

    options = [
        qemu, "-machine", "pc,accel=tcg", "-m", "128",
        "-drive", f"if=pflash,format=raw,readonly=on,file={qemu_path(firmware_code)}",
        "-drive", f"if=pflash,format=raw,file={qemu_path(vars_copy)}",
        "-cdrom", qemu_path(iso), "-boot", "order=d",
        "-drive", f"file={drive},format=raw,if=ide,index=0,cache=writeback,werror=report",
        "-display", "none", "-monitor", "none", "-serial", f"file:{qemu_path(serial)}",
        "-nic", "none", "-no-reboot", "-L", qemu_path(qemu_data),
    ]
    env = os.environ.copy()
    env["QEMU_DATA"] = qemu_path(qemu_data)
    with stdout.open("wb") as out, stderr.open("wb") as err:
        process = subprocess.Popen(options, cwd=run_dir, env=env, stdout=out, stderr=err)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                text = serial.read_text(errors="replace") if serial.exists() else ""
                if PASS in text or "AIOS SELFTEST FAIL" in text:
                    break
                if process.poll() is not None:
                    break
                time.sleep(0.1)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    text = serial.read_text(errors="replace") if serial.exists() else ""
    if not text:
        detail = stderr.read_text(errors="replace") if stderr.exists() else "no QEMU stderr"
        raise RuntimeError(f"{tag}: no serial output; {detail[-1000:]}")
    return text, serial


def verify_fault(log: str, fault: str) -> None:
    expected = "AIOS PACKAGE SYSCALL op=23 caller=7 result=-5" if fault == "write" else "AIOS PACKAGE SYSCALL op=25 caller=7 result=-5"
    if expected not in log or "AIOS SELFTEST FAIL" not in log or "AIOS PACKAGE INSTALL PASS" in log:
        raise RuntimeError(f"{fault} injection did not fail closed at the expected package syscall")


def main() -> int:
    qemu = os.environ.get("QEMU", r"D:\ai\aios\.toolchain\msys64\ucrt64\bin\qemu-system-x86_64.exe")
    firmware_code = Path(os.environ.get("OVMF_CODE", r"D:\ai\aios\.toolchain\msys64\ucrt64\share\qemu\edk2-x86_64-code.fd"))
    firmware_vars = Path(os.environ.get("OVMF_VARS", r"D:\ai\aios\.toolchain\msys64\ucrt64\share\qemu\edk2-i386-vars.fd"))
    qemu_data = Path(os.environ.get("QEMU_DATA", r"D:\ai\aios\.toolchain\msys64\ucrt64\share\qemu"))
    timeout = int(os.environ.get("AIOS_PACKAGE_QEMU_TIMEOUT", "75"))
    iso = DIST / "aios-x86_64.iso"
    checksum_file = DIST / "SHA256SUMS"
    fixture_a = DIST / "org.example.alpha.aiospkg"
    fixture_b = DIST / "org.example.beta.aiospkg"
    key_id = ROOT / "tests" / "fixtures" / "test-key-id.hex"
    private_key = ROOT / "tests" / "fixtures" / "test-signing-key.hex"
    if not all(path.is_file() for path in (iso, checksum_file, fixture_a, fixture_b, key_id, private_key, firmware_code, firmware_vars)):
        raise RuntimeError("ISO, signed fixtures, key fixtures or local UEFI firmware is missing")
    expected_iso = checksum_file.read_text(encoding="ascii").split()[0].upper()
    actual_iso = sha256(iso)
    if actual_iso != expected_iso:
        raise RuntimeError(f"ISO checksum mismatch: {actual_iso} != {expected_iso}")
    private_text = private_key.read_text(encoding="ascii").strip().encode("ascii")
    if private_text in iso.read_bytes():
        raise RuntimeError("private signing key text is present in the guest ISO")

    run_dir = DIST / ("package-qemu-" + uuid.uuid4().hex[:12])
    run_dir.mkdir(parents=True, exist_ok=False)
    disk = run_dir / "package-store.raw"
    disk.write_bytes(bytes(DISK_BYTES))
    if any(disk.read_bytes()):
        raise RuntimeError("fresh QEMU package disk is not zero-filled")

    results: dict[str, object] = {
        "qemu": qemu,
        "iso_sha256": actual_iso,
        "alpha_package_sha256": sha256(fixture_a),
        "beta_package_sha256": sha256(fixture_b),
        "key_id": key_id.read_text(encoding="ascii").strip(),
        "fresh_disk_bytes": DISK_BYTES,
        "fresh_disk_zeroed": True,
        "boots": [],
        "faults": [],
    }
    for index, inventory in ((1, "AIOS PACKAGE STORE INVENTORY generation=0 count=0"),
                              (2, "AIOS PACKAGE STORE INVENTORY generation=3 count=1")):
        tag = f"boot-{index}"
        log, serial = run_guest(tag=tag, run_dir=run_dir, iso=iso, disk=disk, qemu=qemu,
            firmware_code=firmware_code, firmware_vars=firmware_vars, qemu_data=qemu_data,
            timeout=timeout)
        verify_success(log, inventory, tag)
        disk_record = audit_disk(disk, tag)
        results["boots"].append({"tag": tag, "serial": serial.name, "serial_sha256": sha256(serial), **disk_record})
        print(f"PASS {tag}: {serial} disk_sha256={disk_record['sha256']}")

    for fault in ("write", "flush"):
        fault_disk = run_dir / f"package-{fault}-fault.raw"
        fault_disk.write_bytes(bytes(DISK_BYTES))
        log, serial = run_guest(tag=f"fault-{fault}", run_dir=run_dir, iso=iso, disk=fault_disk,
            qemu=qemu, firmware_code=firmware_code, firmware_vars=firmware_vars,
            qemu_data=qemu_data, timeout=timeout, fault=fault)
        verify_fault(log, fault)
        disk_record = audit_disk(fault_disk, f"fault-{fault}", require_package_bytes=False)
        results["faults"].append({"fault": fault, "serial": serial.name, "serial_sha256": sha256(serial), **disk_record})
        print(f"PASS fail-closed {fault} fault: {serial}")

    results["harness_sha256"] = sha256(Path(__file__).resolve())
    result_path = run_dir / "acceptance.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"AIOS PACKAGE QEMU ACCEPTANCE PASS: {result_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"AIOS PACKAGE QEMU ACCEPTANCE FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
