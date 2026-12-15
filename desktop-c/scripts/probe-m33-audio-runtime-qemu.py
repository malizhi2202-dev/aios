from pathlib import Path
import os, shutil, subprocess, time, hashlib

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT.parent / '.toolchain/msys64/ucrt64/bin'
QEMU = BIN / 'qemu-system-x86_64.exe'
SHARE = ROOT.parent / '.toolchain/msys64/ucrt64/share/qemu'
DIST = ROOT / 'dist/m33-audio-runtime-qemu'
BOOT = DIST / 'boot.vmdk'

for kind in ('none', 'hda'):
    suffix = time.strftime('%Y%m%d-%H%M%S') + '-' + kind
    var = DIST / ('vars-' + suffix + '.fd')
    service = DIST / ('service-' + suffix + '.raw')
    serial = DIST / ('serial-' + suffix + '.log')
    log = DIST / ('qemu-' + suffix + '.log')
    shutil.copyfile(SHARE / 'edk2-i386-vars.fd', var)
    data = bytearray(4 * 1024 * 1024)
    tag = b'AIOS-M32-AR5-DISPOSABLE-20261130'
    data[63 * 512:63 * 512 + len(tag)] = tag
    service.write_bytes(data)
    cmd = [str(QEMU), '-machine', 'pc,accel=tcg', '-m', '256',
        '-drive', f'if=pflash,format=raw,readonly=on,file={SHARE / "edk2-x86_64-code.fd"}',
        '-drive', f'if=pflash,format=raw,file={var}',
        '-drive', f'file={BOOT},format=vmdk,if=ide,index=1,cache=writeback',
        '-drive', f'file={service},format=raw,if=ide,index=0,cache=writeback',
        '-serial', f'file:{serial}', '-display', 'none', '-monitor', 'none',
        '-nic', 'none', '-no-reboot', '-boot', 'order=c']
    if kind == 'hda':
        cmd += ['-audiodev', 'none,id=mic', '-device', 'intel-hda', '-device', 'hda-micro,audiodev=mic']
    env = os.environ.copy()
    env['PATH'] = str(BIN) + os.pathsep + env.get('PATH', '')
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
        output = f'exit={result.returncode}\n{result.stdout}\n{result.stderr}'
    except subprocess.TimeoutExpired as exc:
        output = f'timeout=20\n{exc.stdout or b""}\n{exc.stderr or b""}'
    log.write_text(output, encoding='utf-8')
    content = serial.read_text(errors='replace') if serial.exists() else ''
    lines = [line for line in content.splitlines() if 'AUDIO PCI' in line]
    print(kind, lines, 'serial_sha256=' + hashlib.sha256(serial.read_bytes()).hexdigest().upper() if serial.exists() else 'no serial')
    if not lines:
        raise SystemExit(f'no PCI audio marker in {kind}: {log}')
    if kind == 'none' and 'COUNT=0' not in lines[-1]:
        raise SystemExit('no-device negative failed')
    if kind == 'hda' and 'COUNT=1' not in lines[-1]:
        raise SystemExit('HDA positive failed')



    if 'AIOS TASK WORKFLOW PASS completed=1' not in content or 'AUDIO SYSCALL' not in content:
        raise SystemExit(f'audio guest syscall smoke incomplete in {kind}: {serial}')
    if kind == 'hda' and ('AIOS M33 AUDIO START' not in content or 'AIOS M33 AUDIO STOP' not in content or 'op=69 result=' not in content):
        raise SystemExit(f'HDA start/read/stop incomplete: {serial}')
    if kind == 'none' and 'op=67 result=-19' not in content:
        raise SystemExit(f'absent HDA errno not observed: {serial}')
