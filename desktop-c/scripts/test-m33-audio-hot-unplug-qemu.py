#!/usr/bin/env python3
"""Probe active HDA microphone codec removal in an isolated QEMU guest."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import time

root = Path(__file__).resolve().parent.parent
bin_dir = root.parent / '.toolchain/msys64/ucrt64/bin'
share = root.parent / '.toolchain/msys64/ucrt64/share/qemu'
dist = root / 'dist/m33-audio-hot-unplug-qemu'
dist.mkdir(exist_ok=True)
stamp = time.strftime('%Y%m%d-%H%M%S')
boot = root / 'dist/m33-voice-ui-qemu/boot.vmdk'
vars_file = dist / f'vars-{stamp}.fd'
service = dist / f'service-{stamp}.raw'
serial = dist / f'serial-{stamp}.log'
monitor = dist / f'monitor-{stamp}.log'
shutil.copyfile(share / 'edk2-i386-vars.fd', vars_file)
data = bytearray(4 * 1024 * 1024)
tag = b'AIOS-M32-AR5-DISPOSABLE-20261130'
data[63 * 512:63 * 512 + len(tag)] = tag
service.write_bytes(data)
before = hashlib.sha256(data).hexdigest()
cmd = [str(bin_dir / 'qemu-system-x86_64.exe'), '-machine', 'pc,accel=tcg', '-m', '256',
       '-drive', f'if=pflash,format=raw,readonly=on,file={share / "edk2-x86_64-code.fd"}',
       '-drive', f'if=pflash,format=raw,file={vars_file}',
       '-drive', f'file={boot},format=vmdk,if=ide,index=1,cache=writeback',
       '-drive', f'file={service},format=raw,if=ide,index=0,cache=writeback',
       '-serial', f'file:{serial}', '-display', 'none', '-monitor', 'stdio',
       '-nic', 'none', '-no-reboot', '-boot', 'order=c',
       '-audiodev', 'none,id=mic', '-device', 'intel-hda,id=hda0',
       '-device', 'hda-micro,id=mic0,audiodev=mic']
env = os.environ.copy()
env['PATH'] = str(bin_dir) + os.pathsep + env.get('PATH', '')

def wait(marker, limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        content = serial.read_text(errors='replace') if serial.exists() else ''
        if marker in content:
            return content
        if process.poll() is not None:
            raise RuntimeError(f'QEMU exited before {marker}')
        time.sleep(.1)
    raise RuntimeError(f'timeout waiting for {marker}')

with monitor.open('wb') as output:
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=output,
                               stderr=subprocess.STDOUT, env=env)
    supported = True
    try:
        wait('AIOS M33 INPUT WAIT BLOCK slot=0', 20)
        process.stdin.write(b'sendkey ctrl-v\n')
        process.stdin.flush()
        wait('AIOS M33 AUDIO START slot=0', 10)
        process.stdin.write(b'device_del mic0\n')
        process.stdin.flush()
        time.sleep(2)
        content = serial.read_text(errors='replace')
        monitor_text = monitor.read_text(errors='replace')
        if ('Device is not hotpluggable' in monitor_text
                or 'does not support hotplugging' in monitor_text):
            print('HOT_UNPLUG_UNSUPPORTED')
            supported = False
        elif 'AIOS M33 AUDIO DMA FENCED' in content or 'AIOS M33 AUDIO SYSCALL' in content:
            print('ACTIVE_REMOVAL_FAIL_CLOSED')
        else:
            print('ACTIVE_REMOVAL_NOT_YET_OBSERVED')
        print('serial=' + str(serial))
        print('monitor=' + str(monitor))
        print('service_before=' + before)
    finally:
        if process.poll() is None:
            process.stdin.write(b'quit\n')
            process.stdin.flush()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        print('service_after=' + hashlib.sha256(service.read_bytes()).hexdigest())
if not supported:
    sys.exit(2)
