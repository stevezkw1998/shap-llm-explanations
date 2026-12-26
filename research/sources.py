"""Pinned UCI archives. Downloads are explicit and never needed for unit tests."""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UCI = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "wine-red": (
        "186/wine+quality.zip",
        91353,
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
    ),
    "concrete": (
        "165/concrete+compressive+strength.zip",
        34444,
        "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
    ),
    "energy": (
        "374/appliances+energy+prediction.zip",
        11979507,
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    ),
}


def checked_file(
    path: Path, url: str, size: int, digest: str, *, download=False
) -> bytes:
    """Check the exact bytes before parsing. Never silently replace a local input."""
    if path.is_file():
        with path.open("rb") as stream:
            b = stream.read(size + 1)
    elif download:
        with urllib.request.urlopen(url, timeout=90) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected an HTTPS source")
            b = response.read(size + 1)
    else:
        raise FileNotFoundError(
            f"Missing {path.name}. Run the documented download first."
        )
    if len(b) != size or hashlib.sha256(b).hexdigest() != digest:
        raise ValueError(f"Source digest or length mismatch for {path.name}")
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(b)
    return b


def archive(name, *, download=False):
    uri, size, digest = SOURCES[name]
    return checked_file(
        DATA / (name + ".zip"), UCI + uri, size, digest, download=download
    )


def data(name):
    with zipfile.ZipFile(io.BytesIO(archive(name))) as z:
        if name == "wine-red":
            df = pd.read_csv(z.open("winequality-red.csv"), sep=";")
        elif name == "concrete":
            df = pd.read_excel(io.BytesIO(z.read("Concrete_Data.xls")))
        elif name == "energy":
            df = pd.read_csv(z.open("energydata_complete.csv"))
            y = df.pop("Appliances")
            df.pop("date")
        else:
            raise ValueError(name)
    if name != "energy":
        y = df.pop(df.columns[-1])
    x = df.to_numpy(dtype=np.float32)
    y = y.to_numpy(dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite UCI data")
    return x, y, SOURCES[name][2]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--download",
        action="store_true",
        help="fetch missing archives and verify their hashes",
    )
    args = cli.parse_args()
    for name in SOURCES:
        archive(name, download=args.download)
        x, y, sha = data(name)
        print(name, x.shape, sha)
