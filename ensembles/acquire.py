from pathlib import Path
from urllib.request import urlopen
import hashlib

raw = Path(__file__).resolve().parent / "data"
raw.mkdir(exist_ok=True)
for n, slug, digest in [
    (
        17,
        "breast+cancer+wisconsin+diagnostic",
        "bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af",
    ),
    (
        45,
        "heart+disease",
        "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc",
    ),
    (
        296,
        "diabetes+130-us+hospitals+for+years+1999-2008",
        "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a",
    ),
]:
    target = raw / f"{n}.zip"
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(
            f"https://archive.ics.uci.edu/static/public/{n}/{slug}.zip", timeout=120
        ) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected UCI archive {n}. Check version and URL.")
    if not target.exists():
        target.write_bytes(data)
    print(n, digest)
path = raw / "data.csv"
if not path.exists():
    with urlopen(
        "https://archive.ics.uci.edu/static/public/880/data.csv", timeout=120
    ) as r:
        body = r.read()
    assert (
        hashlib.sha256(body).hexdigest()
        == "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de"
    )
    path.write_bytes(body)
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de"
)
print("SUPPORT2 verified")
