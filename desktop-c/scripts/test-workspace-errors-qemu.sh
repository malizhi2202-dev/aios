#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
output="$project/dist/c3b2-fault"
run_dir=$(mktemp -d "$output/qemu-run.XXXXXXXX")
cp "$output/aios-x86_64.iso" "$output/SHA256SUMS" "$run_dir/"
export AIOS_OUTPUT_DIR="$run_dir"
cd "$run_dir"
sha256sum -c SHA256SUMS
python3 - <<'PY'
from pathlib import Path
disk = bytearray(b'\xa5' * (8192 * 512))
for lba, byte in ((17, 0x12), (20, 0x34)):
    disk[512*lba:512*(lba+1)] = bytes([byte])*512
disk[512*39:512*44] = bytes(512*5)
disk[512*39:512*40] = b'AIOS-FSC3B-DISPOSABLE-20261128'.ljust(512,b'\0')
Path('baseline.raw').write_bytes(disk)
for mode in ('write', 'flush'):
    Path(mode+'.raw').write_bytes(disk)
PY
sha256sum baseline.raw > baseline.sha256
for mode in write flush; do
    if ! AIOS_ATA='AIOS INIT CYCLES OK' AIOS_TEST_JOURNAL_DISK="$PWD/$mode.raw" \
      AIOS_JOURNAL_WRITE_SECTOR=40 AIOS_JOURNAL_FAULT="$mode" \
      python3 "$project/scripts/test-qemu.py" > "$mode.log" 2>&1; then
        if [[ -f qemu-pc-128.log ]]; then cp qemu-pc-128.log "$mode-serial.log"; fi
        tail -35 "$mode.log"
        exit 1
    fi
    cp qemu-pc-128.log "$mode-serial.log"
done
python3 - <<'PY'
from pathlib import Path
a=Path('baseline.raw').read_bytes()
for mode,rc in [('write',-5),('flush',-1001)]:
    s=Path(mode+'-serial.log').read_text()
    prefix='AIOS WORKSPACE CALL slot=0 instance=0 owner=11 requested=11'
    assert f'{prefix} op=12 result={rc}' in s, (mode, 'initial error')
    assert f'{prefix} op=11 result=-1002' in s, (mode, 'fence')
    assert 'slot=1 instance=1 owner=22 requested=11 op=11 result=-1' in s
    assert 'slot=1 instance=1 owner=22 requested=22 op=12 result=-1002' in s
    assert ' op=12 result=1' not in s
    b=Path(mode+'.raw').read_bytes()
    assert len(a)==len(b) and a[:40*512]==b[:40*512] and a[41*512:]==b[41*512:]
    if mode=='write': assert a==b
    print(mode, 'PASS; target sector changed:', a!=b)
PY
sha256sum baseline.raw write.raw flush.raw *.log > evidence.sha256
echo "QEMU fault evidence: $AIOS_OUTPUT_DIR"
