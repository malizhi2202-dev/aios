import pathlib, sys
path=pathlib.Path(sys.argv[1])
with path.open("xb") as f:
    f.truncate(8192*512)
    for block, val in [(17, 0x12), (20, 0x34)]:
        f.seek(block*512)
        f.write(bytes([val])*512)
