#!/usr/bin/env python3
"""Boot the disposable M33 ISO under QEMU and verify UI_DRAW completion."""
from __future__ import annotations

import hashlib
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
DIST = ROOT / "dist"
QEMU_BIN = WORKSPACE / ".toolchain" / "msys64" / "ucrt64" / "bin"
QEMU = QEMU_BIN / "qemu-system-x86_64.exe"
QEMU_SHARE = WORKSPACE / ".toolchain" / "msys64" / "ucrt64" / "share" / "qemu"
FIRMWARE = QEMU_SHARE / "edk2-x86_64-code.fd"
VARS_TEMPLATE = QEMU_SHARE / "edk2-i386-vars.fd"
ISO = DIST / "aios-x86_64.iso"
COMMON_REQUIRED = (
    "AIOS M33 GOP READY",
    "AIOS AR5 DEVICE READY",
    "AIOS M33 UI_DRAW PASS",
)
DISPLAY_REQUIRED = (
    "AIOS PACKAGE INSTALL PASS count=2",
    "AIOS M33 UI_LIST_TASKS PASS owner=11 count=0",
    "AIOS M33 UI_SUBMIT_REQUEST PASS",
    "AIOS M33 UI_LIST_TASKS PASS owner=11 count=1",
    "AIOS M33 UI_READ_RESULT PASS",
    "AIOS TASK WORKFLOW PASS completed=2",
)
WORKBENCH_REQUIRED = (
    "AIOS PACKAGE INSTALL PASS count=2",
    "AIOS M33 UI_DRAW PASS desktop frame",
    "AIOS M33 INPUT WAIT BLOCK slot=0 task=",
    "AIOS M33 UI_SUBMIT_REQUEST PASS",
    "AIOS M33 UI_LIST_TASKS PASS owner=11 count=1",
    "AIOS M33 UI_READ_RESULT PASS owner=11 handle=2 bytes=5",
)
INPUT_REQUIRED = (
    "AIOS M33 INPUT IRQ READY vector=0x21",
    "AIOS M33 INPUT WAIT BLOCK slot=0 task=",
    "AIOS M33 INPUT WAIT WAKE slot=0 task=",
    "AIOS TASK WORKFLOW PASS completed=1",
)
FAILURE_MARKERS = (
    "AIOS SELFTEST FAIL", "AIOS M33 UI_DRAW DENIED",
    "AIOS M33 UI_SUBMIT_REQUEST DENIED", "AIOS AR5 FAIL",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def changed_lbas(before: bytes, after: bytes) -> list[int]:
    if len(before) != len(after) or len(before) % 512:
        raise ValueError("service disk size changed or is not sector aligned")
    return [lba for lba, offset in enumerate(range(0, len(before), 512))
            if before[offset:offset + 512] != after[offset:offset + 512]]


def pinyin_pixels_visible(path: Path) -> bool:
    header = path.read_bytes().split(b"\n", 3)
    if len(header) != 4 or header[:3] != [b"P6", b"1280 800", b"255"]:
        return False
    pixels = header[3]
    if len(pixels) != 1280 * 800 * 3:
        return False
    # Four antialiased 16px CJK cells in the new composer, separated by a colon.
    for x in (261, 277, 297, 313):
        if not any(pixels[(y*1280+x+dx)*3] < 130
                   for y in range(566,586) for dx in range(11,16)):
            return False
    return True


def inject_hmp_key(process: subprocess.Popen, key: str) -> None:
    if process.stdin is None:
        raise RuntimeError("QEMU monitor input pipe is unavailable")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789") | {
        "shift-semicolon", "ret", "spc", "esc", "ctrl-f", "ctrl-p", "ctrl-n", "ctrl-up", "ctrl-down", "left", "ctrl-t", "ctrl-a", "ctrl-e", "ctrl-x", "ctrl-spc"
    }
    if key not in allowed:
        raise ValueError("unsupported HMP key for M33 input smoke")
    process.stdin.write(f"sendkey {key}\n".encode("ascii"))
    process.stdin.flush()


def check_sessions(process, run):
    def keys(*sequence):
        for key in sequence:
            inject_hmp_key(process, key)
            time.sleep(0.09)

    def capture(name):
        time.sleep(0.35)
        path = DIST / f"sessions-{run}-{name}.ppm"
        process.stdin.write(f"screendump {path.as_posix()}\n".encode("ascii"))
        process.stdin.flush()
        time.sleep(0.35)
        header = path.read_bytes().split(b"\n", 3)
        if header[:3] != [b"P6", b"1280 800", b"255"] or len(header[3]) != 1280*800*3:
            raise AssertionError(f"Invalid session frame {name}")
        pixels = header[3]
        def region(x, y, w, h):
            return b"".join(pixels[(i*1280+x)*3:(i*1280+x+w)*3] for i in range(y, y+h))
        return region(251,554,430,48),region(917,597,290,38),region(245,494,372,34)

    keys(*"blue", "left", "ctrl-t", *"tasks", "ctrl-t", "ctrl-spc", *"nihao")
    blue = capture("blue")
    keys("ctrl-up")
    empty = capture("empty")
    keys(*"amber", "ctrl-t", *"help", "ctrl-t")
    amber = capture("amber")
    keys("ctrl-down")
    restored = capture("restored")
    if any(a == b for a,b in zip(blue,empty)) or restored != blue:
        raise AssertionError("Task switch failed to isolate or restore chat, terminal or candidates")
    if any(a == b for a,b in zip(amber[:2],empty[:2])):
        raise AssertionError("Second session did not accept its own drafts")
    keys("ctrl-n")
    home = capture("home")
    keys("ctrl-down")
    if home[:2] != empty[:2] or capture("returned")[:2] != amber[:2]:
        raise AssertionError("New conversation lost or leaked another session's draft")
    print("PASS independent GUI, IME, terminal and home drafts", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-smoke", action="store_true",
                        help="send HMP key 'a' to the guest and verify UI_WAIT_EVENT")
    parser.add_argument("--interactive-smoke", action="store_true",
                        help="type echo:hello into the M33 Workbench on a boot VMDK")
    parser.add_argument("--approval-smoke", action="store_true",
                        help="approve, export, and cancel tasks through the guest native shell")
    parser.add_argument("--desktop-actions-smoke", action="store_true",
                        help="approve, export, and cancel tasks through graphical workbench shortcuts")
    parser.add_argument("--pinyin-smoke", action="store_true",
                        help="compose and capture Chinese text in the graphical workbench")
    parser.add_argument("--boot-vmdk", type=Path,
                        help="boot VMDK required by --interactive-smoke")
    args = parser.parse_args()
    if sum((args.input_smoke, args.interactive_smoke, args.approval_smoke,
            args.desktop_actions_smoke, args.pinyin_smoke)) > 1:
        raise SystemExit("input, interactive, and approval smoke modes are mutually exclusive")
    interactive = args.interactive_smoke or args.approval_smoke or args.desktop_actions_smoke or args.pinyin_smoke
    boot_vmdk = args.boot_vmdk.resolve() if args.boot_vmdk else None
    required_paths = [QEMU, FIRMWARE, VARS_TEMPLATE]
    if interactive:
        if boot_vmdk is None:
            raise SystemExit("--interactive-smoke requires --boot-vmdk")
        required_paths.append(boot_vmdk)
    else:
        required_paths.append(ISO)
    if not all(path.is_file() for path in required_paths):
        missing = [str(path) for path in required_paths if not path.is_file()]
        raise SystemExit("Missing QEMU gate input(s): " + ", ".join(missing))

    run = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    vars_path = DIST / f"m33-qemu-vars-{run}.fd"
    serial_path = DIST / f"m33-qemu-serial-{run}.log"
    process_path = DIST / f"m33-qemu-process-{run}.log"
    screenshot_path = DIST / f"m33-qemu-pinyin-{run}.ppm"
    candidate_path = DIST / f"m33-qemu-candidates-{run}.ppm"
    service_path = DIST / "ar5-qemu" / f"m33-service-{run}.raw"
    for path in (vars_path, serial_path, process_path, service_path, screenshot_path, candidate_path):
        if path.exists():
            raise SystemExit(f"Refusing to overwrite run evidence: {path}")
    shutil.copyfile(VARS_TEMPLATE, vars_path)
    service_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-ar5-fixture.py"), str(service_path)],
                   check=True)
    service_before_bytes = service_path.read_bytes()
    service_before = hashlib.sha256(service_before_bytes).hexdigest().upper()
    required = list(COMMON_REQUIRED)
    if args.input_smoke:
        required.extend(INPUT_REQUIRED)
    elif args.pinyin_smoke:
        required.extend(("AIOS PACKAGE INSTALL PASS count=2",
                         "AIOS M33 INPUT WAIT BLOCK slot=0 task=",
                         "AIOS M33 INPUT WAIT WAKE slot=0 task=",
                         "AIOS M33 UI_SUBMIT_REQUEST PASS handle=2 task=2",
                         f"AIOS M33 UI_REQUEST_HASH sha256={hashlib.sha256('你好'.encode()).hexdigest()}",
                         "AIOS M33 UI_READ_RESULT PASS owner=11 handle=2 bytes=6",
                         f"AIOS M33 UI_RESULT_HASH handle=2 sha256={hashlib.sha256('好你'.encode()).hexdigest()}",
                         "AIOS M33 UI_SUBMIT_REQUEST PASS handle=3 task=3",
                         f"AIOS M33 UI_REQUEST_HASH sha256={hashlib.sha256('拟好'.encode()).hexdigest()}",
                         "AIOS M33 UI_READ_RESULT PASS owner=11 handle=3 bytes=6",
                         f"AIOS M33 UI_RESULT_HASH handle=3 sha256={hashlib.sha256('好拟'.encode()).hexdigest()}"))
    elif args.interactive_smoke:
        required.extend(WORKBENCH_REQUIRED)
    elif args.approval_smoke:
        # Approval flow's result contract is verified through UI_EXPORT_RESULT;
        # the separate direct result-read contract remains in interactive smoke.
        required.extend(marker for marker in WORKBENCH_REQUIRED
                        if "UI_READ_RESULT" not in marker)
        required.extend((
            "AIOS M33 TASK REQUEST APPROVAL PASS",
            "AIOS M33 UI SYSCALL DENIED slot=1 number=64",
            "AIOS M33 UI_APPROVE PASS",
            "AIOS M33 UI_EXPORT_RESULT PASS",
            "AIOS M33 UI_CANCEL PASS",
            "AIOS M33 UI_CANCEL DENIED slot=0 result=-2",
            "AIOS M33 UI_EXPORT_RESULT WRITE_FAILED owner=11 workspace=12 handle=2 result=-28",
        ))
    elif args.desktop_actions_smoke:
        required.extend((
            "AIOS PACKAGE INSTALL PASS count=2",
            "AIOS M33 UI_DRAW PASS desktop frame",
            "AIOS M33 INPUT WAIT BLOCK slot=0 task=",
            "AIOS M33 UI_SUBMIT_REQUEST PASS handle=2 task=2",
            "AIOS M33 UI_APPROVE PASS",
            "AIOS TASK COMPLETE task=2 remaining=1",
            "AIOS M33 UI_EXPORT_RESULT PASS",
            "AIOS M33 UI_SUBMIT_REQUEST PASS handle=3 task=3",
            "AIOS M33 TASK REQUEST APPROVAL PASS task=3",
            "AIOS M33 UI SYSCALL DENIED slot=1 number=64",
            "AIOS M33 UI_CANCEL PASS",
        ))
    else:
        required.extend(DISPLAY_REQUIRED)

    command = [
        str(QEMU), "-machine", "pc,accel=tcg", "-m", "256",
        "-drive", f"if=pflash,format=raw,readonly=on,file={FIRMWARE}",
        "-drive", f"if=pflash,format=raw,file={vars_path}",
        "-drive", f"file={service_path},format=raw,if=ide,index=0,cache=writeback",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-display", "none", "-monitor", "stdio" if (args.input_smoke or interactive) else "none",
        "-serial", f"file:{serial_path}",
        "-nic", "none", "-no-reboot",
    ]
    compact = os.getenv("AIOS_COMPACT") == "1"
    if compact:
        command.extend(["-vga","none","-device","VGA,xres=1024,yres=768"])
    if interactive:
        command.extend(["-drive", f"file={boot_vmdk},format=vmdk,if=ide,index=1,cache=writeback",
                        "-boot", "order=c"])
    else:
        command.extend(["-cdrom", str(ISO), "-boot", "order=d"])
    env = os.environ.copy()
    env["PATH"] = str(QEMU_BIN) + os.pathsep + env.get("PATH", "")
    env["QEMU_AUDIO_DRV"] = "none"
    started = time.monotonic()
    outcome = "timeout"
    exit_code: int | None = None
    key_sent = False
    input_error: str | None = None
    approve_command_sent = False
    export_command_sent = False
    cancel_command_sent = False
    cancel_action_sent = False
    desktop_approve_sent = False
    desktop_export_sent = False
    desktop_second_submit_sent = False
    desktop_cancel_sent = False
    stale_cancel_sent = False
    extra_exports_sent = 0
    candidate_sent = False
    with process_path.open("xb") as process_log:
        needs_monitor = args.input_smoke or interactive
        process = subprocess.Popen(command, stdin=subprocess.PIPE if needs_monitor else subprocess.DEVNULL,
                                   stdout=process_log, stderr=subprocess.STDOUT, env=env,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while time.monotonic() - started < 60:
                serial = serial_path.read_text(errors="replace") if serial_path.exists() else ""
                failed = next((marker for marker in FAILURE_MARKERS if marker in serial), None)
                if failed:
                    outcome = f"guest failure marker: {failed}"
                    break
                if args.input_smoke and not key_sent and "AIOS M33 INPUT WAIT BLOCK slot=0 task=" in serial:
                    try:
                        inject_hmp_key(process, "a")
                        key_sent = True
                    except Exception as error:
                        input_error = str(error)
                        outcome = "could not inject HMP key"
                        break
                if args.pinyin_smoke and not key_sent and "AIOS M33 INPUT WAIT BLOCK slot=0 task=" in serial:
                    try:
                        keys = ["ctrl-spc", *"huixian", "ret",
                                "ctrl-spc", "shift-semicolon", "ctrl-spc",
                                *"ni", "spc", *"hao", "ret"]
                        for key in keys:
                            inject_hmp_key(process, key)
                            time.sleep(0.07)
                        key_sent = True
                        time.sleep(0.5)
                        process.stdin.write(f"screendump {screenshot_path.as_posix()}\n".encode("ascii"))
                        process.stdin.flush()
                        time.sleep(0.5)
                        request_keys = ["esc", "ctrl-spc", *"echo", "shift-semicolon",
                                        "ctrl-spc", *"ni", "spc", *"hao", "ret",
                                        "ctrl-spc", "ret"]
                        for key in request_keys:
                            inject_hmp_key(process, key)
                            time.sleep(0.07)
                    except Exception as error:
                        input_error = str(error)
                        outcome = "could not type or capture Pinyin text"
                        break
                if interactive and not args.pinyin_smoke and not key_sent and "AIOS M33 INPUT WAIT BLOCK slot=0 task=" in serial:
                    if os.getenv("AIOS_GREETING_CHECK") == "1":
                        for title,sequence in (("hello",[*"hello","ret"]),("terminal",["ctrl-n",*"terminal","ret"]),("follow",[*"how","ret"]),("nihao",["ctrl-n","ctrl-spc",*"nihao","spc","ret"])):
                            for key in sequence:
                                inject_hmp_key(process,key)
                                time.sleep(.09)
                            time.sleep(.3)
                            path = DIST / f"focus-{run}-{title}.ppm"
                            process.stdin.write(f"screendump {path.as_posix()}\n".encode("ascii"))
                            process.stdin.flush()
                            time.sleep(.35)
                            pixels=path.read_bytes().split(b"\n",3)[3]
                            if not any(pixels[(y*1280+x)*3]<100 for y in range(279,305) for x in range(241,320)):
                                raise AssertionError("No greeting in response area")
                        for key in ("ctrl-spc","ctrl-n"):
                            inject_hmp_key(process,key)
                            time.sleep(.1)
                        print("PASS greeting regions, direct hello and joined nihao",flush=True)
                    if compact:
                        path = DIST / f"desktop-{run}-compact.ppm"
                        process.stdin.write(f"screendump {path.as_posix()}\n".encode("ascii"))
                        process.stdin.flush()
                        time.sleep(0.4)
                    if args.interactive_smoke and os.getenv("AIOS_MOUSE_CHECK") == "1":
                        def monitor(cmd):
                            process.stdin.write((cmd+"\n").encode("ascii"))
                            process.stdin.flush()
                            time.sleep(.18)
                        def check(name, x, y, rgb):
                            path = DIST / f"mouse-{run}-{name}.ppm"
                            monitor(f"screendump {path.as_posix()}")
                            pixels = path.read_bytes().split(b"\n",3)[3]
                            pos=(y*1280+x)*3
                            actual=pixels[pos:pos+3].hex()
                            print(name, path, actual, flush=True)
                            if actual != rgb:
                                raise AssertionError((name, actual, rgb))
                        check("home",240,170,"ffffff")
                        monitor("mouse_move 220 -41")
                        monitor("mouse_button 1")
                        monitor("mouse_move -160 -100")
                        monitor("mouse_button 0")
                        check("drag",680,302,"101e32")
                        monitor("mouse_move 345 0")
                        monitor("mouse_button 1")
                        monitor("mouse_button 0")
                        check("maximize",60,180,"101e32")
                        monitor("mouse_move 120 -172")
                        monitor("mouse_button 1")
                        monitor("mouse_button 0")
                        check("minimize",900,500,"24697e")
                        monitor("mouse_move -525 651")
                        monitor("mouse_button 1")
                        monitor("mouse_button 0")
                        check("restore",60,180,"101e32")
                        monitor("mouse_move -215 0")
                        monitor("mouse_button 1")
                        monitor("mouse_button 0")
                        check("chat",60,180,"f1f5f9")

                    try:
                        initial = "approve:hello" if (args.approval_smoke or args.desktop_actions_smoke) else "echo:hello"
                        keys = ["shift-semicolon" if char == ":" else char for char in initial]
                        mouse_submit = args.interactive_smoke and os.getenv("AIOS_MOUSE_CHECK") == "1"
                        if not mouse_submit:
                            keys.append("ret")
                        for key in keys:
                            inject_hmp_key(process, key)
                            time.sleep(0.05)
                        if mouse_submit:
                            monitor("mouse_move 290 -107")
                            monitor("mouse_button 1")
                            monitor("mouse_button 0")
                        key_sent = True
                    except Exception as error:
                        input_error = str(error)
                        outcome = "could not type Workbench request"
                        break
                if args.pinyin_smoke and key_sent and not candidate_sent and "AIOS M33 UI_READ_RESULT PASS owner=11 handle=2 bytes=6" in serial:
                    try:
                        for key in [*"echo", "shift-semicolon", "ctrl-spc", *"nihao"]:
                            inject_hmp_key(process, key)
                            time.sleep(0.07)
                        time.sleep(0.4)
                        process.stdin.write(f"screendump {candidate_path.as_posix()}\n".encode("ascii"))
                        process.stdin.flush()
                        time.sleep(0.4)
                        for key in ("2", "ctrl-spc", "ret"):
                            inject_hmp_key(process, key)
                            time.sleep(0.07)
                        candidate_sent = True
                    except Exception as error:
                        input_error = str(error)
                        outcome = "could not select or capture Pinyin candidate"
                        break
                if args.approval_smoke and key_sent and not approve_command_sent and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 1:
                    for key in ("ctrl-t",):
                        inject_hmp_key(process, key)
                    time.sleep(0.25)
                    for char in "task approve 2":
                        inject_hmp_key(process, "spc" if char == " " else char)
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    approve_command_sent = True
                if args.approval_smoke and approve_command_sent and not export_command_sent and "AIOS TASK COMPLETE task=2 remaining=1" in serial:
                    time.sleep(0.35)
                    for char in "task export 2 result":
                        inject_hmp_key(process, "spc" if char == " " else char)
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    export_command_sent = True
                if args.approval_smoke and export_command_sent and not cancel_command_sent and "AIOS M33 UI_EXPORT_RESULT PASS" in serial:
                    pass
                if args.approval_smoke and export_command_sent and extra_exports_sent < 8:
                    successful_exports = serial.count("AIOS M33 UI_EXPORT_RESULT PASS owner=11 workspace=12 handle=2")
                    if successful_exports >= extra_exports_sent + 1:
                        time.sleep(0.15)
                        command = f"task export 2 f{extra_exports_sent + 1}"
                        for char in command:
                            inject_hmp_key(process, "spc" if char == " " else char)
                            time.sleep(0.04)
                        inject_hmp_key(process, "ret")
                        extra_exports_sent += 1
                if args.approval_smoke and export_command_sent and not cancel_command_sent and "UI_EXPORT_RESULT WRITE_FAILED owner=11 workspace=12 handle=2 result=-28" in serial:
                    time.sleep(0.2)
                    for char in "task run approve:bye":
                        inject_hmp_key(process, "spc" if char == " " else ("shift-semicolon" if char == ":" else char))
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    cancel_command_sent = True
                if args.approval_smoke and cancel_command_sent and not cancel_action_sent and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 2:
                    time.sleep(0.3)
                    for char in "task cancel 3":
                        inject_hmp_key(process, "spc" if char == " " else char)
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    cancel_action_sent = True
                if args.approval_smoke and cancel_action_sent and not stale_cancel_sent and "AIOS M33 UI_CANCEL PASS owner=11 handle=3" in serial:
                    time.sleep(0.2)
                    for char in "task cancel 999":
                        inject_hmp_key(process, "spc" if char == " " else char)
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    stale_cancel_sent = True
                if args.desktop_actions_smoke and key_sent and not desktop_approve_sent and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 1:
                    time.sleep(0.35)
                    path = DIST / f"desktop-{run}-pending.ppm"
                    process.stdin.write(f"screendump {path.as_posix()}\n".encode("ascii"))
                    process.stdin.flush()
                    time.sleep(0.25)
                    if os.getenv("AIOS_CLICK_APPROVAL") == "1":
                        for action in ("mouse_move -320 32", "mouse_button 1", "mouse_button 0"):
                            process.stdin.write((action+"\n").encode("ascii"))
                            process.stdin.flush()
                            time.sleep(0.2)
                    else:
                        inject_hmp_key(process, "ctrl-a")
                    desktop_approve_sent = True
                if args.desktop_actions_smoke and desktop_approve_sent and not desktop_export_sent and "AIOS TASK COMPLETE task=2 remaining=1" in serial:
                    time.sleep(0.2)
                    if os.getenv("AIOS_CLICK_APPROVAL") == "1":
                        for action in ("mouse_move 370 0", "mouse_button 1", "mouse_button 0"):
                            process.stdin.write((action+"\n").encode("ascii"))
                            process.stdin.flush()
                            time.sleep(0.2)
                    else:
                        inject_hmp_key(process, "ctrl-e")
                    desktop_export_sent = True
                if args.desktop_actions_smoke and desktop_export_sent and not desktop_second_submit_sent and "AIOS M33 UI_EXPORT_RESULT PASS" in serial:
                    time.sleep(0.2)
                    package_reads = serial.count("AIOS PACKAGE INSTALL PASS count=2")
                    for key, panel in (("ctrl-f", "files"), ("ctrl-p", "apps")):
                        inject_hmp_key(process, key)
                        time.sleep(0.35)
                        path = DIST / f"desktop-{run}-{panel}.ppm"
                        process.stdin.write(f"screendump {path.as_posix()}\n".encode("ascii"))
                        process.stdin.flush()
                        time.sleep(0.25)
                    inject_hmp_key(process, "esc")
                    time.sleep(0.2)
                    for char in "approve:bye":
                        inject_hmp_key(process, "shift-semicolon" if char == ":" else char)
                        time.sleep(0.05)
                    inject_hmp_key(process, "ret")
                    desktop_second_submit_sent = True
                if args.desktop_actions_smoke and desktop_second_submit_sent and not desktop_cancel_sent and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 2:
                    time.sleep(0.2)
                    if os.getenv("AIOS_CLICK_APPROVAL") == "1":
                        for action in ("mouse_move -249 0", "mouse_button 1", "mouse_button 0"):
                            process.stdin.write((action+"\n").encode("ascii"))
                            process.stdin.flush()
                            time.sleep(0.2)
                    else:
                        inject_hmp_key(process, "ctrl-x")
                    desktop_cancel_sent = True
                approval_done = (not args.approval_smoke) or (
                    approve_command_sent and export_command_sent and cancel_command_sent and cancel_action_sent and stale_cancel_sent
                    and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 2
                    and extra_exports_sent == 8
                    and all(marker in serial for marker in required[-7:])
                )
                desktop_done = (not args.desktop_actions_smoke) or (
                    desktop_approve_sent and desktop_export_sent and desktop_second_submit_sent and desktop_cancel_sent
                    and serial.count("AIOS M33 TASK REQUEST APPROVAL PASS") >= 2
                    and "AIOS DESKTOP FILES handle=2 workspace=12 count=1" in serial
                    and serial.count("AIOS PACKAGE INSTALL PASS count=2") > package_reads
                    and all(marker in serial for marker in required)
                )
                if all(marker in serial for marker in required) and approval_done and desktop_done and (not args.pinyin_smoke or (screenshot_path.exists() and candidate_path.exists())):
                    if args.desktop_actions_smoke and os.getenv("AIOS_CHECK_SESSIONS") == "1":
                        check_sessions(process, run)
                    outcome = "all guest markers observed"
                    if not interactive:
                        try:
                            exit_code = process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            outcome = "markers observed but debug-exit did not stop QEMU"
                    break
                exit_code = process.poll()
                if exit_code is not None:
                    outcome = "QEMU exited before all markers"
                    break
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            exit_code = process.returncode

    serial = serial_path.read_text(errors="replace") if serial_path.exists() else ""
    service_after_bytes = service_path.read_bytes()
    service_after = hashlib.sha256(service_after_bytes).hexdigest().upper()
    changed = changed_lbas(service_before_bytes, service_after_bytes)
    outside_service_windows = [lba for lba in changed if not (64 <= lba < 172 or 256 <= lba < 2558)]
    missing = [marker for marker in required if marker not in serial]
    print(f"OUTCOME={outcome}")
    print(f"QEMU_EXIT_CODE={exit_code}")
    if not interactive:
        print(f"ISO_SHA256={sha256(ISO)}")
    elif boot_vmdk is not None:
        print(f"BOOT_VMDK_SHA256={sha256(boot_vmdk)}")
    print(f"SERIAL_SHA256={sha256(serial_path) if serial_path.exists() else 'MISSING'}")
    print(f"SERVICE_DISK_SHA256={service_before} -> {service_after}")
    print(f"SERVICE_CHANGED_LBAS={len(changed)} OUTSIDE_SERVICE_WINDOWS={len(outside_service_windows)}")
    print(f"SERIAL_LOG={serial_path}")
    if missing:
        print(f"MISSING_MARKERS={missing}")
    if args.input_smoke or interactive:
        print(f"HMP_KEY_SENT={key_sent}")
        if input_error:
            print(f"HMP_ERROR={input_error}")
    if args.pinyin_smoke:
        print(f"PINYIN_SCREENSHOT={screenshot_path}")
        print(f"PINYIN_SCREENSHOT_SHA256={sha256(screenshot_path) if screenshot_path.exists() else 'MISSING'}")
        print(f"PINYIN_PIXELS_OK={pinyin_pixels_visible(screenshot_path) if screenshot_path.exists() else False}")
        print(f"PINYIN_CANDIDATES_SCREENSHOT={candidate_path}")
        print(f"PINYIN_CANDIDATES_SHA256={sha256(candidate_path) if candidate_path.exists() else 'MISSING'}")
    if args.input_smoke:
        import re
        blocked = re.search(r"AIOS M33 INPUT WAIT BLOCK slot=0 task=(\d+) workspace=(\d+)", serial)
        woken = re.search(r"AIOS M33 INPUT WAIT WAKE slot=0 task=(\d+) workspace=(\d+) unicode=(\d+)", serial)
        if not blocked or not woken or blocked.groups()[:2] != woken.groups()[:2] or woken.group(3) != "97":
            print("FAIL input event did not preserve task/workspace identity and deliver ASCII 'a'")
            return 1
    if "AIOS SELFTEST FAIL" in serial or "AIOS M33 UI_DRAW DENIED" in serial:
        print("FAIL guest emitted a failure marker")
        return 1
    if args.approval_smoke:
        print(f"APPROVAL_REQUESTS={serial.count('AIOS M33 TASK REQUEST APPROVAL PASS')} APPROVE_SENT={approve_command_sent} EXPORT_SENT={export_command_sent} CANCEL_SENT={cancel_command_sent and cancel_action_sent}")
        print(f"EXTRA_EXPORTS_SENT={extra_exports_sent}")
        print(f"EXPORT_LBAS_CHANGED={any(136 <= lba < 170 for lba in changed)} CHILD_APPROVAL_LBAS_CHANGED={any(170 <= lba < 172 or 2542 <= lba < 2558 for lba in changed)}")
    if args.desktop_actions_smoke:
        print(f"DESKTOP_APPROVE_SENT={desktop_approve_sent} DESKTOP_EXPORT_SENT={desktop_export_sent} DESKTOP_CANCEL_SENT={desktop_cancel_sent}")
        print(f"EXPORT_LBAS_CHANGED={any(136 <= lba < 170 for lba in changed)} CHILD_APPROVAL_LBAS_CHANGED={any(170 <= lba < 172 or 2542 <= lba < 2558 for lba in changed)}")
    debug_exit_failed = not interactive and exit_code != 33
    if missing or debug_exit_failed or outside_service_windows or ((args.input_smoke or interactive) and not key_sent) or (args.pinyin_smoke and (not screenshot_path.exists() or not candidate_path.exists() or not pinyin_pixels_visible(screenshot_path))):
        print("FAIL M33 QEMU gate did not meet marker, debug-exit, input, and service-window disk criteria")
        return 1
    print("PASS M33 QEMU UI and task submission markers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
