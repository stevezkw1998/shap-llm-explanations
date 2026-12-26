"""Source, split and fit contracts for the observed-support diagnostic."""

import argparse
import hashlib
import io
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from measure import require
from scipy.io.arff import loadarff
from sklearn.model_selection import train_test_split
from sources import DATA, UCI, checked_file

SOURCES = {
    "steel": (
        "198/steel+plates+faults.zip",
        100890,
        "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919",
        "Other_Faults",
    ),
    "bean": (
        "602/dry+bean+dataset.zip",
        4738776,
        "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f",
        "DERMASON",
    ),
    "landsat": (
        "146/statlog+landsat+satellite.zip",
        103388,
        "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c",
        "damp_or_very_damp_grey_soil",
    ),
}
CONFIG = {
    "objective": "binary:logistic",
    "booster": "gbtree",
    "device": "cpu",
    "nthread": 1,
    "tree_method": "hist",
    "max_depth": 5,
    "eta": 0.1,
    "seed": 82013,
}
ROUNDS = 96
COUNT = 384
FOLLOWUP_COUNT = 96


@dataclass(frozen=True)
class Data:
    name: str
    names: tuple[str, ...]
    target: str
    x: np.ndarray
    y: np.ndarray
    test: np.ndarray
    labels: np.ndarray
    eligible: tuple[int, ...]
    splits: dict

    def fit(self):
        return xgb.train(
            CONFIG, xgb.DMatrix(self.x, label=self.y, nthread=1), num_boost_round=ROUNDS
        )


def digest(x, y):
    """Lengths and order are part of the typed little-endian array digest."""
    h = hashlib.sha256()
    for a, dtype in ((x, "<f4"), (y, "<i4")):
        h.update(str((a.shape, dtype)).encode())
        h.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return h.hexdigest()


def grouped(x, y):
    """Keep first source order and drop whole conflicting binary groups."""
    _, index, inv, counts = np.unique(
        x, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    bad = np.unique(inv[y != y[index[inv]]])
    keep = np.sort(np.delete(index, bad))
    report = {
        "source_rows": len(x),
        "groups": len(index),
        "repeat_rows": len(x) - len(index),
        "conflicting_groups": len(bad),
        "conflicting_rows": int(counts[bad].sum()),
        "kept": len(keep),
    }
    return x[keep], y[keep], report


def keys(x):
    # Python tuples consider +0 and -0 equal. Inputs must be finite.
    return set(map(tuple, x.tolist()))


def matrix(name, archive):
    if name == "steel":
        raw = np.loadtxt(io.BytesIO(archive.read("Faults.NNA")), dtype=np.float32)
        labels = raw[:, 27:]
        names = archive.read("Faults27x7_var").decode().splitlines()
        require(raw.shape == (1941, 34) and names[-1] == "Other_Faults")
        require(np.isin(labels, [0, 1]).all() and (labels.sum(1) == 1).all())
        return raw[:, :27], labels[:, -1], names[:27], None
    if name == "bean":
        raw = archive.read("DryBeanDataset/Dry_Bean_Dataset.arff")
        frame = pd.DataFrame(loadarff(io.StringIO(raw.decode("utf-8")))[0])
        labels = frame.pop("Class")
        require(frame.shape == (13611, 16) and len(set(labels)) == 7)
        return (
            frame.to_numpy(dtype=np.float32),
            (labels == b"DERMASON").to_numpy(),
            list(frame),
            None,
        )
    train, test = (
        np.loadtxt(io.BytesIO(archive.read(f"sat.{ext}")), dtype=np.float32)
        for ext in ("trn", "tst")
    )
    require(train.shape == (4435, 37) and test.shape == (2000, 37))
    raw = np.vstack([train, test])
    require(set(raw[:, -1]) == {1, 2, 3, 4, 5, 7})
    return (
        raw[:, :36],
        np.isin(raw[:, -1], [4, 7]),
        [f"Attribute{i + 1}" for i in range(36)],
        len(train),
    )


def load(name, download=False, *, followup=False):
    require(type(followup) is bool)
    url, size, sha, target = SOURCES[name]
    raw = checked_file(DATA / (name + ".zip"), UCI + url, size, sha, download=download)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        x, y, names, boundary = matrix(name, archive)
    require(np.isfinite(x).all() and set(y) == {0, 1} and len(set(names)) == x.shape[1])
    y = y.astype(np.int32)
    if boundary is None:
        x, y, report = grouped(x, y)
        tr, te, yt, ye = train_test_split(
            x, y, stratify=y, test_size=0.25, random_state=82011
        )
        splits = {"all": report}
    else:
        known = keys(x[:boundary])
        tr, yt, train_report = grouped(x[:boundary], y[:boundary])
        te, ye, test_report = grouped(x[boundary:], y[boundary:])
        keep = np.array([tuple(row) not in known for row in te.tolist()])
        splits = {
            "source_train": train_report,
            "source_test": test_report,
            "overlap_removed": int((~keep).sum()),
        }
        te, ye = te[keep], ye[keep]
    require(keys(tr).isdisjoint(keys(te)))
    picks = np.random.default_rng(82012).choice(len(te), COUNT, replace=False)
    if followup:
        remaining = np.setdiff1d(np.arange(len(te)), picks)
        next_picks = np.random.default_rng(82016).choice(
            remaining, FOLLOWUP_COUNT, replace=False
        )
        require(keys(te[picks]).isdisjoint(keys(te[next_picks])))
        splits.update(
            previous_evaluation_sha256=digest(te[picks], ye[picks]), previous_overlap=0
        )
        picks = next_picks
    splits.update(
        train=len(tr),
        test=len(te),
        evaluated=len(picks),
        cross_partition_overlap=0,
        train_sha256=digest(tr, yt),
        evaluation_sha256=digest(te[picks], ye[picks]),
    )
    exclude = {"TypeOfSteel_A300", "TypeOfSteel_A400"}
    eligible = tuple(
        j
        for j, col in enumerate(names)
        if col not in exclude and np.min(tr[:, j]) < np.max(tr[:, j])
    )
    return Data(
        name,
        tuple(names),
        target,
        np.ascontiguousarray(tr),
        yt,
        np.ascontiguousarray(te[picks]),
        ye[picks],
        eligible,
        splits,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    flags = cli.parse_args()
    for name in SOURCES:
        data = load(name, flags.download)
        print(name, len(data.eligible), data.splits)
