"""Three UCI sources reserved for testing support and numerical display."""

import argparse
import io
import zipfile

import numpy as np
from measure import checksum, require
from scipy.io.arff import loadarff
from sklearn.model_selection import train_test_split
from sources import DATA, UCI, checked_file

ARCHIVES = {
    "glass": (
        "42/glass+identification.zip",
        6380,
        "499c07a17115bf63100bb19cc1fdefad7f464bf5dc2b168930fa2071fd6b6e65",
        (214, 9),
    ),
    "raisin": (
        "850/raisin.zip",
        114677,
        "5d516c040923fd154ecf85e31b6e1b5a096724fa0e68d588c33fb5a2f0c3e5db",
        (900, 7),
    ),
    "vehicle": (
        "149/statlog+vehicle+silhouettes.zip",
        26406,
        "66ca807d5be5e3403cf035a579e85113880c3019d6cde825670deff05a4a71e0",
        (846, 18),
    ),
}
N_TEST = 64


def parse(name, archive):
    if name == "glass":
        a = np.loadtxt(io.BytesIO(archive.read("glass.data")), delimiter=",")
        require(np.array_equal(a[:, 0], np.arange(1, 215)))
        require(set(a[:, -1]) == {1, 2, 3, 5, 6, 7})
        return a[:, 1:-1], a[:, -1] >= 5
    if name == "raisin":
        with zipfile.ZipFile(io.BytesIO(archive.read("Raisin_Dataset.zip"))) as z:
            b = z.read("Raisin_Dataset/Raisin_Dataset.arff")
        a, _ = loadarff(io.StringIO(b.decode("utf-8")))
        cols = a.dtype.names
        labels = a[cols[-1]]
        require(set(labels) == {b"Besni", b"Kecimen"})
        return np.column_stack([a[c] for c in cols[:-1]]), labels == b"Besni"
    require(name == "vehicle")
    rows = []
    for suffix in "abcdefghi":
        rows.extend(
            line.split()
            for line in archive.read("xa" + suffix + ".dat").splitlines()
            if line.strip()
        )
    labels = [r[-1] for r in rows]
    require(set(labels) == {b"opel", b"saab", b"van", b"bus"})
    return np.asarray([r[:-1] for r in rows], dtype=float), np.array(labels) == b"van"


def distinct(x, y):
    first = {}
    conflicts = set()
    for i, row in enumerate(x):
        key = tuple(row.tolist())
        index = first.setdefault(key, i)
        if y[index] != y[i]:
            conflicts.add(key)
    return [i for key, i in first.items() if key not in conflicts], len(conflicts)


def split(name, download=False):
    uri, size, digest, shape = ARCHIVES[name]
    b = checked_file(DATA / (name + ".zip"), UCI + uri, size, digest, download=download)
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw, labels = parse(name, z)
    x = np.ascontiguousarray(raw, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    require(x.shape == shape and y.shape == (len(x),) and np.isfinite(x).all())
    keep, conflicts = distinct(x, y)
    train, test = train_test_split(
        keep, test_size=N_TEST, stratify=y[keep], random_state=94101
    )
    require(
        not set(map(tuple, x[train].tolist())).intersection(
            map(tuple, x[test].tolist())
        )
    )
    meta = {
        "archive_sha256": digest,
        "shape": list(x.shape),
        "conflicting_unique_vectors_removed": conflicts,
        "source_rows_removed": len(x) - len(keep),
        "training_rows": len(train),
        "test_rows": len(test),
        "training_positive": int(y[train].sum()),
        "test_positive": int(y[test].sum()),
        "split_sha256": checksum([train, test]),
        "unique_training_values": [int(len(np.unique(v))) for v in x[train].T],
    }
    return x[train], y[train], x[test], meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    for name in ARCHIVES:
        print(name, split(name, args.download)[-1])
