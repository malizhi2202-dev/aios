#!/usr/bin/env python3
"""Test-only synthetic PCM -> editable candidate -> Enter -> task/approval."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT.parent / '.toolchain/msys64/ucrt64/bin'
SHARE = ROOT.parent / '.toolchain/msys64/ucrt64/share/qemu'
DIST = ROOT / 'dist/m33-voice-fixture-qemu'
run = time.strftime('%Y%m%d-%H%M%S')
var = DIST / f'vars-{run}.fd'
service = DIST / f'service-{run}.raw'
serial = DIST / f'serial-{run}.log'
process_log = DIST / f'process-{run}.log'
shutil.copyfile(SHARE / 'edk2-i386-vars.fd', var)
data = bytearray(4 * 1024 * 1024)
tag = b'AIOS-M32-AR5-DISPOSABLE-20261130'
data[63 * 512:63 * 512 + len(tag)] = tag
service.write_bytes(data)
cmd = [str(BIN / 'qemu-system-x86_64.exe'), '-machine', 'pc,accel=tcg', '-m', '256',
       '-drive', f'if=pflash,format=raw,readonly=on,file={SHARE / "edk2-x86_64-code.fd"}',
       '-drive', f'if=pflash,format=raw,file={var}',
       '-drive', f'file={DIST / "boot.vmdk"},format=vmdk,if=ide,index=1,cache=writeback',
       '-drive', f'file={service},format=raw,if=ide,index=0,cache=writeback',
       '-serial', f'file:{serial}', '-display', 'none', '-monitor', 'stdio',
       '-nic', 'none', '-no-reboot', '-boot', 'order=c',
       '-audiodev', 'none,id=mic', '-device', 'intel-hda', '-device', 'hda-micro,audiodev=mic']
env = os.environ.copy()
env['PATH'] = str(BIN) + os.pathsep + env.get('PATH', '')
monitor_log = process_log.open('wb')
process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=monitor_log,
                           stderr=subprocess.STDOUT, env=env)

def read_serial() -> str:
    return serial.read_text(errors='replace') if serial.exists() else ''

def wait_count(marker: str, count: int, seconds: float = 15) -> str:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        content = read_serial()
        if content.count(marker) >= count:
            return content
        if 'AIOS SELFTEST FAIL' in content or process.poll() is not None:
            raise RuntimeError(f'guest failed before {marker} #{count}')
        time.sleep(0.1)
    raise RuntimeError(f'timeout waiting for {marker} #{count}')

def key(value: str) -> None:
    process.stdin.write(f'sendkey {value}\n'.encode('ascii'))
    process.stdin.flush()
    time.sleep(0.09)

try:
    wait_count('AIOS M33 INPUT WAIT BLOCK slot=0', 1)
    for seed, request_hash in [(1, hashlib.sha256('你好'.encode()).hexdigest()),
                               (2, hashlib.sha256(b'hello').hexdigest()),
                               (3, hashlib.sha256('你好'.encode()).hexdigest())]:
        previous = read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS')
        key(f'ctrl-{seed}')
        key('ctrl-v')
        content = wait_count('AIOS M33 AUDIO STOP slot=0', seed)
        wait_count('AIOS M33 INPUT WAIT BLOCK slot=0', seed + 1)
        if read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS') != previous:
            raise RuntimeError('transcription auto-submitted without Enter')
        key('ret')
        content = wait_count('AIOS M33 UI_SUBMIT_REQUEST PASS', previous + 1)
        if f'AIOS M33 UI_REQUEST_HASH sha256={request_hash}' not in content:
            raise RuntimeError(f'wrong request payload hash for fixture {seed}')
        if seed < 3:
            wait_count('AIOS M33 UI_READ_RESULT PASS', seed)
        else:
            wait_count('AIOS M33 TASK REQUEST APPROVAL PASS', 1)
            key('ctrl-t')
            time.sleep(0.2)
            for character in 'task approve 4':
                key('spc' if character == ' ' else character)
            key('ret')
            wait_count('AIOS M33 UI_APPROVE PASS', 1)
            wait_count('AIOS TASK COMPLETE task=4', 1)
            for character in 'task show 4':
                key('spc' if character == ' ' else character)
            key('ret')
            wait_count('AIOS M33 UI_READ_RESULT PASS owner=11 handle=4', 1)
            for character in 'task export 4 result':
                key('spc' if character == ' ' else character)
            key('ret')
            wait_count('AIOS M33 UI_EXPORT_RESULT PASS owner=11 workspace=14 handle=4', 1)
    # A second approval fixture is denied from the graphical Workbench.
    key('ctrl-t')
    time.sleep(0.2)
    previous = read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS')
    key('ctrl-3')
    key('ctrl-v')
    wait_count('AIOS M33 AUDIO STOP slot=0', 4)
    wait_count('AIOS M33 INPUT WAIT BLOCK slot=0', 5)
    if read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS') != previous:
        raise RuntimeError('denial fixture auto-submitted without Enter')
    key('ret')
    wait_count('AIOS M33 UI_SUBMIT_REQUEST PASS', previous + 1)
    wait_count('AIOS M33 TASK REQUEST APPROVAL PASS', 2)
    key('ctrl-t')
    time.sleep(0.2)
    for character in 'task cancel 5':
        key('spc' if character == ' ' else character)
    key('ret')
    content = wait_count('AIOS M33 UI_CANCEL PASS owner=11 handle=5', 1)
    if 'AIOS M33 UI_READ_RESULT PASS owner=11 handle=5' in content:
        raise RuntimeError('denied approval produced a readable result')
    key('ctrl-t')
    time.sleep(0.2)
    for seed, stop_count in [(4, 5), (5, 6)]:
        previous = read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS')
        key(f'ctrl-{seed}')
        key('ctrl-v')
        wait_count('AIOS M33 AUDIO START slot=0', stop_count)
        key('ret')
        wait_count('AIOS M33 AUDIO STOP slot=0', stop_count)
        wait_count('AIOS M33 INPUT WAIT BLOCK slot=0', stop_count + 1)
        if read_serial().count('AIOS M33 UI_SUBMIT_REQUEST PASS') != previous:
            raise RuntimeError(f'negative audio fixture {seed} submitted a task')
    content = read_serial()
    if 'AIOS SELFTEST FAIL' in content or 'AIOS M33 UI_DRAW DENIED' in content:
        raise RuntimeError('guest UI failed')
    after = service.read_bytes()
    changed = [lba for lba in range(len(data) // 512)
               if data[lba * 512:(lba + 1) * 512] != after[lba * 512:(lba + 1) * 512]]
    allowed = set(range(64, 172)) | set(range(256, 2558))
    if not set(changed) <= allowed:
        raise RuntimeError(f'write outside dedicated service ranges: {changed}')
    print('VOICE_FIXTURE_APPROVAL_DENIAL_UNKNOWN_MALFORMED_PASS')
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
    monitor_log.close()
