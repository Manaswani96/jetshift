"""Download quark/gluon jets from Zenodo: 2 Pythia files + 2 Herwig files (~400 MB).

File 0 of each simulator is used for training, file 1 for testing.
"""
import hashlib
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

DATA = Path(__file__).parent / "data"
Z = "https://zenodo.org/records/{}/files/{}?download=1"
FILES = {  # local name: (Zenodo record, file name there, md5)
    "pythia_0.npz": (3164691, "QG_jets.npz", "f5d052f10a79c6e8b9382637aca0ef52"),
    "pythia_1.npz": (3164691, "QG_jets_1.npz", "f6a1081c76a47386bc11abcf0e499552"),
    "herwig_0.npz": (3066475, "QG_jets_herwig_0.npz", "a9de310c35c5a83ea592ef93070ff2f3"),
    "herwig_1.npz": (3066475, "QG_jets_herwig_1.npz", "d6ff8cc5c6192309fba915114fdc8358"),
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    for name, (record, remote, want) in FILES.items():
        path = DATA / name
        if not (path.exists() and md5(path) == want):
            part = path.with_suffix(".part")
            with requests.get(Z.format(record, remote), stream=True, timeout=60) as r:
                r.raise_for_status()
                size = int(r.headers.get("content-length", 0))
                with open(part, "wb") as f, tqdm(total=size, unit="B", unit_scale=True, desc=name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            if md5(part) != want:
                part.unlink()
                raise SystemExit(f"{name}: download was corrupted. Run this script again.")
            part.replace(path)
        with np.load(path) as d:
            X, y = d["X"], d["y"]
        print(f"OK {name}: jets {X.shape}, quarks {int((y == 1).sum())}, gluons {int((y == 0).sum())}")


if __name__ == "__main__":
    main()
