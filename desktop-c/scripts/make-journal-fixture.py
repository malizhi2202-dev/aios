from pathlib import Path
import sys
mode, path = sys.argv[1:]
if mode not in ("marked", "unmarked"):
    raise SystemExit("mode must be marked or unmarked")
disk = bytearray(b'\xa5' * (8192 * 512))
disk[17*512:18*512] = b'\x12' * 512
disk[20*512:21*512] = b'\x34' * 512
disk[29*512:30*512] = (b"AIOS-FSC2-DISPOSABLE-20261128".ljust(512, b"\0")
                        if mode == "marked" else bytes(512))
disk[30*512:32*512] = bytes(1024)
with Path(path).open("xb") as out:
    out.write(disk)
