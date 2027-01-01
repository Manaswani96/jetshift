"""Turn raw particles into physics features, grouped in three information levels.

Each particle is (pT, rapidity, phi, particle id). Jets are padded with zeros.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
R = 0.4  # jet radius


def features(X):
    pt, y, phi, pid = (X[..., i] for i in range(4))
    real = pt > 0
    pid = np.abs(np.rint(pid)).astype(int)
    jet_pt = pt.sum(1)
    z = pt / jet_pt[:, None]  # share of the jet's momentum
    dy = (y - (z * y).sum(1, keepdims=True)) * real
    dphi = (phi - (z * phi).sum(1, keepdims=True)) * real
    r = np.hypot(dy, dphi) / R  # distance from the jet axis

    # mass, treating particles as massless
    E, pz = pt * np.cosh(y), pt * np.sinh(y)
    px, py = pt * np.cos(phi), pt * np.sin(phi)
    m2 = E.sum(1) ** 2 - px.sum(1) ** 2 - py.sum(1) ** 2 - pz.sum(1) ** 2

    f = {
        # Level A: broad shape (barely changed by soft particles)
        "A_mass": np.sqrt(np.clip(m2, 0, None)),
        "A_lha": (z * np.sqrt(r)).sum(1),
        "A_width": (z * r).sum(1),
        "A_thrust": (z * r**2).sum(1),
        "A_core_0.1": (z * (r < 0.25)).sum(1),
        "A_core_0.2": (z * (r < 0.5)).sum(1),
        # Level B: counting and momentum sharing (sensitive to soft particles)
        "B_n_particles": real.sum(1),
        "B_n_soft_1GeV": (real & (pt < 1)).sum(1),
        "B_ptd": np.sqrt((z**2).sum(1)),
        "B_lead_z": z.max(1),
    }
    # Level C: which particles are in the jet
    species = {"pion": [211], "photon": [22], "kaon_ch": [321], "kaon_0": [130, 310],
               "proton": [2212], "neutron": [2112], "lepton": [11, 13]}
    for name, ids in species.items():
        hit = np.isin(pid, ids) & real
        f[f"C_n_{name}"] = hit.sum(1)
        f[f"C_z_{name}"] = (z * hit).sum(1)
    return pd.DataFrame(f).astype("float32")


def main():
    for sim in ("pythia", "herwig"):
        for i in (0, 1):
            with np.load(DATA / f"{sim}_{i}.npz") as d:
                X, y = d["X"], d["y"]
            # small batches keep memory use low
            df = pd.concat([features(X[k:k + 10_000]) for k in range(0, len(X), 10_000)], ignore_index=True)
            df["label"] = y.astype(int)  # quark = 1, gluon = 0
            df.to_csv(DATA / f"{sim}_{i}_features.csv", index=False)
            print(f"{sim}_{i}: {df.shape[0]} jets, {df.shape[1] - 1} features")


if __name__ == "__main__":
    main()
