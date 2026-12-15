#!/usr/bin/env python3
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

def qemu_path(path):
    if sys.platform == "cygwin":
        return subprocess.check_output(("cygpath", "-m", str(path)), text=True).strip()
    return str(path)

root = Path(__file__).resolve().parent.parent
dist = Path(os.environ.get("AIOS_OUTPUT_DIR", str(root / "dist"))).resolve()
negative = os.environ.get("AIOS_EXPECT_ROOT_REJECT")
ata = os.environ.get("AIOS_ATA")
ata_disk = os.environ.get("AIOS_ATA_DISK")
journal_disk = os.environ.get("AIOS_TEST_JOURNAL_DISK")
iso = dist / "aios-x86_64.iso"
firmware = os.environ.get("OVMF_CODE", "/usr/share/OVMF/OVMF_CODE_4M.fd")
vars_template = os.environ.get("OVMF_VARS", "/usr/share/OVMF/OVMF_VARS_4M.fd")
qemu = os.environ.get("QEMU", "qemu-system-x86_64")
sentinels = ("AIOS EFI ENTRY", "AIOS BOOT ROOT VERIFIED", "AIOS EXIT_BOOT_SERVICES OK", "AIOS FRAMES OK", "AIOS ELF TRUNCATED REJECTED", "AIOS ELF PLAN OK", "AIOS ELF PAGE POLICY OK", "AIOS LIFE POOL OOM ATOMIC", "AIOS KERNEL TABLES OK", "AIOS RING3 OK", "AIOS TIMER SWITCH", "AIOS USER IO DENIED", "AIOS USER TEXT WRITE DENIED", "AIOS USER DATA EXEC DENIED", "AIOS HW PF CONTAINED", "AIOS LIFE RECYCLE OK", "AIOS IPC AND PRIVATE MEMORY OK", "AIOS M1 PASS", "AIOS M2.1 PASS", "AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32")
if not iso.is_file():
    raise SystemExit(f"Boot image missing: {iso}; run scripts/build-iso.sh")
for machine, mem in ((("pc",128),) if ata else (("q35",64),) if negative else (("q35",64), ("q35",256), ("pc",128))):
    log = dist / f"qemu-{machine}-{mem}.log"
    log.unlink(missing_ok=True)
    vars_file = dist / f"vars-{machine}-{mem}.fd"
    shutil.copyfile(vars_template, vars_file)
    options = [qemu, "-machine", machine + ",accel=tcg", "-m", str(mem),
               "-drive", f"if=pflash,format=raw,readonly=on,file={qemu_path(firmware)}",
               "-drive", f"if=pflash,format=raw,file={qemu_path(vars_file)}", "-cdrom", qemu_path(iso), "-boot", "order=d",
               "-display", "none", "-monitor", "none", "-serial", f"file:{qemu_path(log)}",
               "-nic", "none", "-no-reboot"]
    if ata_disk:
        options += ["-drive", f"file={qemu_path(ata_disk)},format=raw,if=ide,index=0,snapshot=on"]
    if journal_disk:
        disk = Path(journal_disk)
        if ata_disk or disk.is_symlink() or not disk.is_file() or disk.stat().st_size != 8192 * 512:
            raise SystemExit("expected one regular 4 MiB test image")
        path = disk.resolve()
        if path.parent != dist or path.suffix != ".raw" or "," in str(path):
            raise SystemExit("journal fixture must be a .raw image inside the test output directory")
        image_arg = qemu_path(path)
        if fault := os.environ.get("AIOS_JOURNAL_FAULT"):
            if fault not in ("write", "flush"):
                raise SystemExit("unsupported fault")
            config_path = dist / f"inject-{fault}.conf"
            event = "write_aio" if fault == "write" else "flush_to_disk"
            config = f'[inject-error]\nevent = "{event}"\nerrno = "5"\n'
            if fault == "write":
                sector = os.environ.get("AIOS_JOURNAL_WRITE_SECTOR", "30")
                if sector not in ("30", "40", "65"):
                    raise SystemExit("unsupported journal write sector")
                config += f'sector = "{sector}"\n'
            config_path.write_text(config)
            if os.environ.get("MSYSTEM") or sys.platform == "cygwin":
                image_arg = f"blkdebug:{config_path.name}:{path.name}"
            else:
                image_arg = f"blkdebug:{config_path}:{path}"
        options += ["-drive", f"file={image_arg},format=raw,if=ide,index=0,cache=writeback,werror=report"]
    if qemu_data := os.environ.get("QEMU_DATA"):
        options += ["-L", qemu_path(qemu_data)]
    with subprocess.Popen(options) as proc:
        try:
            start = time.monotonic()
            while time.monotonic() - start < 35 and proc.poll() is None:
                content = log.read_text(errors="replace") if log.exists() else ""
                if sentinels[-1] in content or "FAIL" in "\n".join(l for l in content.splitlines() if l.startswith("AIOS ")):
                    break
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    content = log.read_text(errors="replace") if log.exists() else ""
    if negative:
        if negative not in content or "AIOS EXIT_BOOT_SERVICES OK" in content or "AIOS BOOT ROOT VERIFIED" in content:
            raise SystemExit(f"wrong rejection {negative!r}: {content[-2000:]}")
        print(f"PASS early root rejection: {negative}")
        continue
    if ata and ata not in content:
        raise SystemExit(f"ATA marker not seen: {ata!r}: {content[-2000:]}")
    pos = [content.find(x) for x in sentinels]
    if "AIOS ELF USER DATA BSS OK" not in content or -1 in pos or pos != sorted(pos) or "FAIL" in "\n".join(l for l in content.splitlines() if l.startswith("AIOS ")):
        raise SystemExit(f"FAIL {machine}/{mem} MiB: {content[-2000:]}")
    print(f"PASS {machine}/{mem} MiB: " + ", ".join(x for x in content.splitlines() if x.startswith("AIOS ")))
