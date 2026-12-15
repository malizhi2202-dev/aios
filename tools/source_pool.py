"""Build an immutable source snapshot and verify restoration against the originals."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json, sys

root = Path(__file__).resolve().parents[1]
pool = root / "source-pool"
manifest = pool / "paths.json"
def originals():
    for stage in sorted(root.glob("[MR]*")):
        for folder in ("src", "user"):
            for path in sorted((stage / folder).rglob("*")):
                if path.suffix in (".rs", ".S", ".inc") and path.is_file():
                    yield path.relative_to(root).as_posix(), path.read_bytes()

def restore(paths, dest):
    for name, digest in paths.items():
        target = (dest / name).resolve()
        if not target.is_relative_to(dest.resolve()) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(name)
        data = (pool / digest).read_bytes()
        if sha256(data).hexdigest()!=digest:
            raise ValueError(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)

if __name__ == "__main__":
    files = dict(originals())
    if sys.argv[1:] == ["create"]:
        pool.mkdir()
        paths = {}
        for name, data in files.items():
            digest = sha256(data).hexdigest()
            if not (pool / digest).exists():
                (pool / digest).write_bytes(data)
            paths[name] = digest
        manifest.write_text(json.dumps(paths, indent=2))
    paths = json.loads(manifest.read_text())
    if paths.keys()!=files.keys():
        raise ValueError("stage inventory changed")
    with TemporaryDirectory(dir=root) as tmp:
        restore(paths, Path(tmp))
        for name, data in files.items():
            if (Path(tmp)/name).read_bytes()!=data:
                raise ValueError(name)
    def lines(items):
        return sum(bool(line.strip()) for data in items for line in data.splitlines())
    print(len(paths),len(set(paths.values())),lines(files.values()),lines(set(files.values())))
