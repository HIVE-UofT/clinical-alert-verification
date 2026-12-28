"""Keep archive parts small enough to distribute with ordinary Git."""

from zipfile import ZipFile, ZIP_STORED


def groups(folder, keys):
    keys = sorted(keys)
    assert len(keys) == len(set(keys)) == 360
    for start in range(2028, 2058, 10):
        part = [k for k in keys if start <= int(k.split("_")[1]) < start + 10]
        assert len(part) == 120
        yield folder / f"transfer_{start}_{start + 9}.zip", part


def pack(source, folder, keys):
    for path, part in groups(folder, keys):
        with ZipFile(path, "w", compression=ZIP_STORED) as z:
            for key in part:
                z.write(source / (key + ".npz"), key + ".npz")


def entries(folder, keys):
    for path, part in groups(folder, keys):
        with ZipFile(path) as z:
            assert sorted(z.namelist()) == [k + ".npz" for k in part]
            for k in part:
                yield k, z.read(k + ".npz")
