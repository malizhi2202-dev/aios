#!/usr/bin/env python3
"""Exercise the guest Workbench voice control with a silent QEMU HDA mic."""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT.parent / '.toolchain/msys64/ucrt64/bin'
SHARE = ROOT.parent / '.toolchain/msys64/ucrt64/share/qemu'
DIST = ROOT / 'dist/m33-voice-ui-qemu'
parser = argparse.ArgumentParser()
parser.add_argument('--no-hda', action='store_true')
parser.add_argument('--boot', type=Path, default=DIST / 'boot.vmdk')
args = parser.parse_args()
BOOT = args.boot.resolve()
run = time.strftime('%Y%m%d-%H%M%S') + ('-no-hda' if args.no_hda else '-hda')
var = DIST / f'vars-{run}.fd'
service = DIST / f'service-{run}.raw'
serial = DIST / f'serial-{run}.log'
output = DIST / f'process-{run}.log'
shutil.copyfile(SHARE / 'edk2-i386-vars.fd', var)
data = bytearray(4 * 1024 * 1024)
tag = b'AIOS-M32-AR5-DISPOSABLE-20261130'
data[63 * 512:63 * 512 + len(tag)] = tag
service.write_bytes(data)
before = hashlib.sha256(data).hexdigest().upper()
cmd = [str(BIN / 'qemu-system-x86_64.exe'), '-machine', 'pc,accel=tcg', '-m', '256',
       '-drive', f'if=pflash,format=raw,readonly=on,file={SHARE / "edk2-x86_64-code.fd"}',
       '-drive', f'if=pflash,format=raw,file={var}',
       '-drive', f'file={BOOT},format=vmdk,if=ide,index=1,cache=writeback',
       '-drive', f'file={service},format=raw,if=ide,index=0,cache=writeback',
       '-serial', f'file:{serial}', '-display', 'none', '-monitor', 'stdio',
       '-nic', 'none', '-no-reboot', '-boot', 'order=c']
if not args.no_hda:
    cmd += ['-audiodev', 'none,id=mic', '-device', 'intel-hda', '-device', 'hda-micro,audiodev=mic']
env = os.environ.copy()
env['PATH'] = str(BIN) + os.pathsep + env.get('PATH', '')
process_log = output.open('wb')
process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=process_log,
                           stderr=subprocess.STDOUT, env=env)

def wait_marker(marker: str, seconds: float) -> str:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        content = serial.read_text(errors='replace') if serial.exists() else ''
        if marker in content:
            return content
        if process.poll() is not None:
            raise RuntimeError(f'QEMU exited before {marker}')
        time.sleep(0.1)
    raise RuntimeError(f'timed out waiting for {marker}')

try:
    wait_marker('AIOS M33 INPUT WAIT BLOCK slot=0', 16)
    process.stdin.write(b'sendkey ctrl-v\n')
    process.stdin.flush()
    if args.no_hda:
        content = wait_marker('AIOS M33 AUDIO SYSCALL slot=0 op=67 result=-19', 8)
    else:
        wait_marker('AIOS M33 AUDIO START slot=0', 8)
        content = wait_marker('AIOS M33 AUDIO STOP slot=0', 40)
    final_marker = ('AIOS M33 AUDIO SYSCALL slot=0 op=67 result=-19' if args.no_hda
                    else 'AIOS M33 AUDIO STOP slot=0')
    until = time.monotonic() + 5
    while 'AIOS M33 UI_DRAW PASS' not in content[content.index(final_marker):] and time.monotonic() < until:
        time.sleep(0.1)
        content = serial.read_text(errors='replace')
    if 'AIOS M33 UI_DRAW PASS' not in content[content.index(final_marker):]:
        raise RuntimeError('Workbench did not redraw after voice capture stopped')
    if 'AIOS M33 UI_SUBMIT_REQUEST PASS' in content:
        raise RuntimeError('silent microphone created a task')
    if 'AIOS SELFTEST FAIL' in content or 'AIOS M33 UI_DRAW DENIED' in content:
        raise RuntimeError('guest UI failed')
    print('VOICE_UI_NO_DEVICE_PASS' if args.no_hda else 'VOICE_UI_SILENT_REJECT_PASS')
    if not args.no_hda:
        process.stdin.write(b'sendkey ctrl-v\n')
        process.stdin.flush()
        wait_marker('AIOS M33 AUDIO START slot=0 handle=2', 8)
        process.stdin.write(b'sendkey ctrl-x\n')
        process.stdin.flush()
        content = wait_marker('AIOS M33 AUDIO STOP slot=0 handle=2', 8)
        if 'AIOS M33 UI_SUBMIT_REQUEST PASS' in content:
            raise RuntimeError('cancelled microphone capture created a task')
        print('VOICE_UI_CANCEL_PASS')
    process.stdin.write(b'sendkey ctrl-t\n')
    process.stdin.flush()
    time.sleep(0.2)
    process.stdin.write(b'sendkey esc\n')
    process.stdin.flush()
    time.sleep(0.15)
    for key in ['t', 'a', 's', 'k', 'spc', 'r', 'u', 'n', 'spc',
                'e', 'c', 'h', 'o', 'shift-semicolon', 'h', 'e', 'l', 'l', 'o', 'ret']:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.06)
    wait_marker('AIOS M33 UI_SUBMIT_REQUEST PASS', 30)
    wait_marker('AIOS M33 UI_READ_RESULT PASS', 20)
    print('TERMINAL_AFTER_VOICE_PASS')
    # Exercise a second native-shell dispatch path after the completed task.
    before_list = serial.read_text(errors='replace').count('AIOS M33 UI_LIST_TASKS PASS')
    for key in ['t', 'a', 's', 'k', 's', 'spc', 'l', 'i', 's', 't', 'ret']:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.06)
    until = time.monotonic() + 8
    while serial.read_text(errors='replace').count('AIOS M33 UI_LIST_TASKS PASS') <= before_list:
        if time.monotonic() >= until or process.poll() is not None:
            raise RuntimeError('native shell tasks list did not reach supervisor')
        time.sleep(0.1)
    print('TERMINAL_TASKS_LIST_PASS')
    def send_shell_line(line: str) -> None:
        keys = ['spc' if ch == ' ' else 'dot' if ch == '.' else ch for ch in line]
        for key in keys + ['ret']:
            process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
            process.stdin.flush()
            time.sleep(0.06)

    def wait_new_marker(marker: str, old_count: int) -> None:
        until = time.monotonic() + 8
        while serial.read_text(errors='replace').count(marker) <= old_count:
            if time.monotonic() >= until or process.poll() is not None:
                raise RuntimeError(f'native shell did not reach {marker}')
            time.sleep(0.1)

    show_marker = 'AIOS M33 UI_READ_RESULT PASS owner=11 handle=2'
    before_show = serial.read_text(errors='replace').count(show_marker)
    send_shell_line('task show 2')
    wait_new_marker(show_marker, before_show)
    print('TERMINAL_TASK_SHOW_PASS')

    send_shell_line('task export 2 result.txt')
    wait_marker('AIOS M33 UI_EXPORT_RESULT PASS owner=11', 8)
    print('TERMINAL_TASK_EXPORT_PASS')

    send_shell_line('task export 999 missing.txt')
    wait_marker('AIOS M33 UI_EXPORT_RESULT DENIED slot=0', 8)
    print('TERMINAL_STALE_EXPORT_DENIED_PASS')

    install_marker = 'AIOS PACKAGE SYSCALL op=28 caller=7 result=2'
    before_apps = serial.read_text(errors='replace').count(install_marker)
    send_shell_line('apps list')
    wait_new_marker(install_marker, before_apps)
    print('TERMINAL_APPS_LIST_PASS')

    send_shell_line('task cancel 2')
    wait_marker('AIOS M33 UI_CANCEL DENIED slot=0', 8)
    print('TERMINAL_COMPLETED_CANCEL_DENIED_PASS')

    def capture_shell_screen(label: str) -> Path:
        screenshot = DIST / f'shell-{label}-{run}.ppm'
        process.stdin.write(f'screendump {screenshot.as_posix()}\n'.encode('ascii'))
        process.stdin.flush()
        until = time.monotonic() + 5
        while not screenshot.exists():
            if time.monotonic() >= until or process.poll() is not None:
                raise RuntimeError(f'QEMU screenshot missing after {label}')
            time.sleep(0.1)
        return screenshot

    for command in ('help', 'history', 'clear'):
        send_shell_line(command)
        screenshot = capture_shell_screen(command)
        print(f'TERMINAL_{command.upper()}_SCREEN={screenshot.name}')
    before_invalid = serial.read_text(errors='replace').count('AIOS M33 UI_SUBMIT_REQUEST PASS')
    send_shell_line('task run')
    screenshot = capture_shell_screen('invalid')
    if serial.read_text(errors='replace').count('AIOS M33 UI_SUBMIT_REQUEST PASS') != before_invalid:
        raise RuntimeError('incomplete native shell command submitted a task')
    print(f'TERMINAL_INVALID_REJECT_SCREEN={screenshot.name}')
    send_shell_line('gui')
    screenshot = capture_shell_screen('gui')
    print(f'TERMINAL_GUI_SCREEN={screenshot.name}')
    time.sleep(0.2)
    process.stdin.write(b'sendkey esc\n')
    process.stdin.flush()
    time.sleep(0.15)
    for key in ['e', 'c', 'h', 'o', 'shift-semicolon', 'w', 'o', 'r', 'l', 'd', 'ret']:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.06)
    wait_marker('AIOS M33 UI_SUBMIT_REQUEST PASS handle=3', 20)
    wait_marker('AIOS M33 UI_READ_RESULT PASS owner=11 handle=3', 20)
    print('GRAPHICAL_TEXT_AFTER_VOICE_PASS')
    process.stdin.write(b'sendkey ctrl-t\n')
    process.stdin.flush()
    time.sleep(0.2)
    process.stdin.write(b'sendkey esc\n')
    process.stdin.flush()
    for key in ['t', 'a', 's', 'k', 'spc', 'r', 'u', 'n', 'spc',
                'e', 'c', 'h', 'o', 'shift-semicolon', 'ctrl-spc',
                'n', 'i', 'spc', 'h', 'a', 'o', 'ret', 'ctrl-spc', 'ret']:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.07)
    content = wait_marker('AIOS M33 UI_SUBMIT_REQUEST PASS handle=4', 20)
    chinese_hash = hashlib.sha256('你好'.encode('utf-8')).hexdigest()
    if f'AIOS M33 UI_REQUEST_HASH sha256={chinese_hash}' not in content:
        raise RuntimeError('native shell Pinyin request bytes did not match 你好')
    content = wait_marker('AIOS M33 UI_READ_RESULT PASS owner=11 handle=4', 20)
    result_hash = hashlib.sha256('好你'.encode('utf-8')).hexdigest()
    if f'AIOS M33 UI_RESULT_HASH handle=4 sha256={result_hash}' not in content:
        raise RuntimeError('native shell Pinyin result bytes did not match 好你')
    print('TERMINAL_PINYIN_CHINESE_TASK_PASS')
    before_overflow = serial.read_text(errors='replace').count('AIOS M33 UI_SUBMIT_REQUEST PASS')
    process.stdin.write(b'sendkey esc\n')
    process.stdin.flush()
    for key in ['t', 'a', 's', 'k', 'spc', 'r', 'u', 'n', 'spc',
                'e', 'c', 'h', 'o', 'shift-semicolon'] + ['x'] * 250:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.06)
    time.sleep(0.5)
    screenshot = capture_shell_screen('overflow')
    print(f'TERMINAL_OVERFLOW_SCREEN={screenshot.name}')
    process.stdin.write(b'sendkey ret\n')
    process.stdin.flush()
    time.sleep(0.5)
    screenshot = capture_shell_screen('overflow-rejected')
    if serial.read_text(errors='replace').count('AIOS M33 UI_SUBMIT_REQUEST PASS') != before_overflow:
        raise RuntimeError('overflowed native shell command submitted a truncated task')
    print(f'TERMINAL_OVERFLOW_REJECTED_SCREEN={screenshot.name}')
    send_shell_line('gui')
    for key in ['e', 'c', 'h', 'o', 'shift-semicolon'] + ['y'] * 255:
        process.stdin.write(f'sendkey {key}\n'.encode('ascii'))
        process.stdin.flush()
        time.sleep(0.06)
    time.sleep(0.5)
    screenshot = capture_shell_screen('gui-overflow')
    print(f'GRAPHICAL_OVERFLOW_SCREEN={screenshot.name}')
    process.stdin.write(b'sendkey ret\n')
    process.stdin.flush()
    time.sleep(0.5)
    screenshot = capture_shell_screen('gui-overflow-rejected')
    if serial.read_text(errors='replace').count('AIOS M33 UI_SUBMIT_REQUEST PASS') != before_overflow:
        raise RuntimeError('overflowed graphical request submitted a truncated task')
    print(f'GRAPHICAL_OVERFLOW_REJECTED_SCREEN={screenshot.name}')
    print('service_sha256_before=' + before)
    after = service.read_bytes()
    print('service_sha256_after=' + hashlib.sha256(after).hexdigest().upper())
    changed = [lba for lba in range(len(data) // 512)
               if data[lba * 512:(lba + 1) * 512] != after[lba * 512:(lba + 1) * 512]]
    allowed = set(range(64, 172)) | set(range(256, 2558))
    if not set(changed) <= allowed:
        raise RuntimeError(f'service writes outside dedicated ranges: {changed}')
    print('changed_lbas=' + ','.join(map(str, changed)))
    print('serial_sha256=' + hashlib.sha256(serial.read_bytes()).hexdigest().upper())
finally:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    process_log.close()
