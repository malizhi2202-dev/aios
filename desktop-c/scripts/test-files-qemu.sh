#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
output="$project/dist/fs-c4"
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
Path('unmarked.raw').write_bytes(disk)
Path('unmarked-baseline.raw').write_bytes(disk)
disk[512*63:512*64]=b'AIOS-FSC4-DISPOSABLE-20261128'.ljust(512,b'\0')
Path('baseline.raw').write_bytes(disk)
Path('live.raw').write_bytes(disk)
PY
run() {
    if ! AIOS_ATA="$3" AIOS_TEST_JOURNAL_DISK="$PWD/$2" python3 "$project/scripts/test-qemu.py" > "$1.log" 2>&1; then
        if [[ -f qemu-pc-128.log ]]; then cp qemu-pc-128.log "$1-serial.log"; fi
        tail -35 "$1.log"
        return 1
    fi
    cp qemu-pc-128.log "$1-serial.log"
}
run files-init live.raw 'AIOS FILE DEVICE READY'
cp live.raw committed.raw
run files-reboot live.raw 'AIOS FILE DEVICE READY'
run files-unmarked unmarked.raw 'AIOS FILE DEVICE CLOSED'
AIOS_ATA='AIOS FILE DEVICE CLOSED' python3 "$project/scripts/test-qemu.py" > files-nodisk.log 2>&1
cp qemu-pc-128.log files-nodisk-serial.log
python3 - <<'PY'
from pathlib import Path
for phase in ('init','reboot'):
    text=Path(f'files-{phase}-serial.log').read_text()
    for slot,instance,owner,peer,value in [(0,0,11,22,0x31),(1,1,22,11,0x72),(1,2,22,11,0x72),(0,3,11,22,0x31)]:
        prefix=f'AIOS FILE CALL slot={slot} instance={instance} owner={owner} requested='
        assert f'{prefix}{peer} op=19 result=-1' in text, (phase,slot,'peer denied')
        assert f'{prefix}{owner} op=19 result=512' in text, (phase,slot,'file read')
        assert f'{prefix}{owner} op=19 result=88' in text, (phase,slot,'second sector')
        assert f'{prefix}{owner} op=20 result=1' in text, (phase,slot,'list')
    assert text.count(' op=18 result=1')==(2 if phase=='init' else 0), phase
    assert text.count(' op=18 result=2')==(2 if phase=='init' else 0), phase
    assert text.count(' op=21 result=3')==(2 if phase=='init' else 0), phase
    assert 'AIOS WORKSPACE A RELAUNCHED generation=1' in text
    assert 'AIOS WORKSPACE A RECOVERED B ALIVE' in text
    assert 'AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32' in text
for phase in ('unmarked','nodisk'):
    text=Path(f'files-{phase}-serial.log').read_text()
    assert 'AIOS FILE DEVICE CLOSED' in text
    assert 'AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool=32' in text
a=Path('baseline.raw').read_bytes()
b=Path('live.raw').read_bytes()
c=Path('committed.raw').read_bytes()
u=Path('unmarked.raw').read_bytes()
assert b==c, 'cold reboot changed disk'
assert len(a)==len(b)==len(u)==8192*512
assert a[:64*512]==b[:64*512] and a[132*512:]==b[132*512:]
assert u==Path('unmarked-baseline.raw').read_bytes(), 'unmarked disk changed'
assert any(a[i*512:(i+1)*512]!=b[i*512:(i+1)*512] for i in range(64,132))
print('PASS QEMU C4: two named workspaces, A relaunch with B alive, cold readback, bounded disk writes')
PY
sha256sum *.raw *.log > evidence.sha256
echo "QEMU C4 evidence: $AIOS_OUTPUT_DIR"
