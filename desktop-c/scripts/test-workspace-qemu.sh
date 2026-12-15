#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
output="$project/dist/fs-c3b2"
run_dir=$(mktemp -d "$output/qemu-run.XXXXXXXX")
cp "$output/aios-x86_64.iso" "$output/SHA256SUMS" "$run_dir/"
export AIOS_OUTPUT_DIR="$run_dir"
cd "$run_dir"
python3 - <<'PY'
from pathlib import Path
disk = bytearray(b'\xa5' * (8192 * 512))
for lba, byte in ((17,0x12),(20,0x34)):
    disk[512*lba:512*(lba+1)] = bytes([byte])*512
disk[512*39:512*44] = bytes(512*5)
with Path('unmarked.raw').open('xb') as f: f.write(disk)
disk[512*39:512*40] = b'AIOS-FSC3B-DISPOSABLE-20261128'.ljust(512,b'\0')
for name in ('live.raw','baseline.raw'):
    with Path(name).open('xb') as f: f.write(disk)
PY
run() {
    if ! AIOS_ATA="$3" AIOS_TEST_JOURNAL_DISK="$PWD/$2" python3 "$project/scripts/test-qemu.py" > "$1.log" 2>&1; then
        if [[ -f qemu-pc-128.log ]]; then cp qemu-pc-128.log "$1-serial.log"; fi
        tail -35 "$1.log"
        return 1
    fi
    cp qemu-pc-128.log "$1-serial.log"
}
sha256sum -c SHA256SUMS
sha256sum unmarked.raw > unmarked.sha256
run workspace-init live.raw 'AIOS WORKSPACE DEVICE READY'
cp live.raw committed.raw
run workspace-reboot live.raw 'AIOS WORKSPACE DEVICE READY'
run workspace-unmarked unmarked.raw 'AIOS WORKSPACE DEVICE CLOSED'
sha256sum -c unmarked.sha256
python3 - <<'PY'
from pathlib import Path
import zlib
for phase in ('init','reboot'):
    text=Path(f'workspace-{phase}-serial.log').read_text()
    for slot,instance,owner,peer,value in [(0,0,11,22,49),(1,1,22,11,114),(1,2,22,11,114),(0,3,11,22,49)]:
        prefix=f'AIOS WORKSPACE CALL slot={slot} instance={instance} owner={owner} requested='
        for op in (11,12):
            assert f'{prefix}{peer} op={op} result=-1' in text, (phase,slot,instance,op)
        assert f'{prefix}{owner} op=11 result={value}' in text, (phase,slot,instance,value)
        expected = phase=='init' and (slot,instance) in ((0,0),(1,1))
        assert (f'{prefix}{owner} op=12 result=1' in text)==expected
    marks=['AIOS WORKSPACE B HELD', 'AIOS WORKSPACE A EXITED generation=0',
           'AIOS WORKSPACE A RELAUNCHED generation=1',
           'AIOS WORKSPACE CALL slot=0 instance=2 owner=11 requested=11 op=11 result=49',
           'AIOS WORKSPACE A RECOVERED B ALIVE',
           'AIOS WORKSPACE CALL slot=1 instance=2 owner=22 requested=22 op=11 result=114']
    positions=[text.index(mark) for mark in marks]
    assert positions==sorted(positions), (phase,positions)
    for op in (11,12):
        assert f'AIOS WORKSPACE CALL slot=0 instance=2 owner=11 requested=22 op={op} result=-1' in text
    assert text.count(' op=12 result=1')==(2 if phase=='init' else 0)
assert 'AIOS WORKSPACE CALL' not in Path('workspace-unmarked-serial.log').read_text()
a,b,c = [Path(n+'.raw').read_bytes() for n in ('baseline','live','committed')]
assert b==c, 'cold reboot changed disk'
assert len(a)==len(b)==8192*512
delta=[i for i in range(8192) if a[i*512:(i+1)*512]!=b[i*512:(i+1)*512]]
assert delta==[40,42], delta
for i,value in [(40,49),(42,114)]:
    sector=b[i*512:(i+1)*512]
    assert sector[:16]==b'AIOSJR01'+(1).to_bytes(8,'little')
    assert sector[16:508]==bytes([value])*492
    assert int.from_bytes(sector[508:],'little')==zlib.crc32(sector[:508])
print('PASS QEMU: A and B relaunch with peer alive; both recover after cold boot; only LBA 40,42 changed; unmarked unchanged')
PY
echo "QEMU evidence: $AIOS_OUTPUT_DIR"
