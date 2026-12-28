"""Compare the optional external model archive against all three manifests."""

from pathlib import Path
import csv, hashlib, sys, zipfile

base = Path(__file__).resolve().parent


def manifest(file, col):
    with file.open() as stream:
        d = {r["key"]: r[col] for r in csv.DictReader(stream)}
        assert len(d) == 360
        return d


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with zipfile.ZipFile(sys.argv[1]) as z:
        for ext in ("pmml", "onnx", "tl"):
            folder = "treelite" if ext == "tl" else ext
            hashes = (
                manifest(base / "results/treelite_manifest.csv", "artifact_sha256")
                if ext == "tl"
                else manifest(base.parent / "ensembles/results/fit_hashes.csv", ext)
            )
            for k, h in hashes.items():
                name = f"{folder}/{k}.{ext}"
                assert hashlib.sha256(z.read(name)).hexdigest() == h, name
            print(f"{folder} matched {len(hashes)} files.")
