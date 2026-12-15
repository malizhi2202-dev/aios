#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
output="$project/dist/fs-c4-fault"
run_dir=$(mktemp -d "$output/qemu-run.XXXXXXXX")
cp "$output/aios-x86_64.iso" "$output/SHA256SUMS" "$run_dir/"
export AIOS_OUTPUT_DIR="$run_dir"
cd "$run_dir"
sha256sum -c SHA256SUMS
python3 - <<'PY'
from pathlib import Path
disk=bytearray(b'\xa5'*(8192*512))
for lba,byte in ((17,0x12),(20,0x34)):
    disk[512*lba:512*(lba+1)]=bytes([byte])*512
disk[512*63:512*132]=bytes(512*69)
disk[512*63:512*64]=b'AIOS-FSC4-DISPOSABLE-20261128'.ljust(512,b'\0')
Path('baseline.raw').write_bytes(disk)
for mode in ('write','flush'):
    Path(mode+'.raw').write_bytes(disk)
PY
for mode in write flush; do
    if ! AIOS_ATA='AIOS INIT CYCLES OK' AIOS_TEST_JOURNAL_DISK="$PWD/$mode.raw" \
      AIOS_JOURNAL_WRITE_SECTOR=65 AIOS_JOURNAL_FAULT="$mode" \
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
    text=Path(mode+'-serial.log').read_text()
    assert f'AIOS FILE CALL slot=0 instance=0 owner=11 requested=11 op=18 result={rc}' in text
    assert 'AIOS FILE CALL slot=0 instance=0 owner=11 requested=11 op=19 result=-1002' in text
    assert 'AIOS FILE CALL slot=1 instance=1 owner=22 requested=11 op=19 result=-1' in text
    assert 'AIOS FILE CALL slot=1 instance=1 owner=22 requested=22 op=18 result=-1002' in text
    assert ' op=18 result=1' not in text
    assert 'AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32' in text
    b=Path(mode+'.raw').read_bytes()
    assert len(a)==len(b) and a[:64*512]==b[:64*512] and a[132*512:]==b[132*512:]
    assert a[64*512:65*512]==b[64*512:65*512], 'manifest committed after failed first flush'
    if mode=='write': assert a==b
    print(mode,'PASS; data sectors changed:',a!=b)
PY
sha256sum *.raw *.log > evidence.sha256
echo "QEMU C4 fault evidence: $AIOS_OUTPUT_DIR"
