"""Explicit acquisition and parsing of the three XGBoost holdouts."""

import argparse
import io
import zipfile

import numpy as np
import pandas as pd
from measure import require
from scipy.io.arff import loadarff
from sources import DATA, UCI, checked_file

SOURCES = {
    "banknote": (
        "267/banknote+authentication.zip",
        46562,
        "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
        "data_banknote_authentication.txt",
        (1372, 4),
    ),
    "rice": (
        "545/rice+cammeo+and+osmancik.zip",
        171738,
        "fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9",
        "Rice_Cammeo_Osmancik.arff",
        (3810, 7),
    ),
    "htru": (
        "372/htru2.zip",
        1563015,
        "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379",
        "HTRU_2.csv",
        (17898, 8),
    ),
}


def load(name, download=False):
    uri, size, digest, member, shape = SOURCES[name]
    blob = checked_file(
        DATA / (name + ".zip"), UCI + uri, size, digest, download=download
    )
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        raw = archive.read(member)
    if name == "rice":
        df = pd.DataFrame(loadarff(io.StringIO(raw.decode("utf-8")))[0])
        labels = df.pop("Class")
        require(set(labels) == {b"Cammeo", b"Osmancik"})
        y = (labels == b"Osmancik").to_numpy(dtype=np.int32)
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None)
        y = df.pop(df.columns[-1]).to_numpy()
        require(set(y) == {0, 1})
    x = df.to_numpy(dtype=np.float32)
    require(x.shape == shape and np.isfinite(x).all())
    return x, y.astype(np.int32), digest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    for name in SOURCES:
        x, y, digest = load(name, args.download)
        print(name, x.shape, digest)
