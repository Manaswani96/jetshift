"""Confirm the kaon result on jets that were not used to find it.

04_explain.py suggested that kaons cause much of the simulator dependence. Here we drop
them from level C and test on a third, unseen file from each simulator (~200 MB download).
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

dl = importlib.import_module("01_download")
ft = importlib.import_module("02_features")
ex = importlib.import_module("04_explain")

FRESH = {
    "pythia_2.npz": (3164691, "QG_jets_2.npz", "2628367c57ba598f4473c870d1381041"),
    "herwig_2.npz": (3066475, "QG_jets_herwig_2.npz", "625bc4a0619b5b2551e273be493c6092"),
}


def fresh(sim):
    with np.load(ft.DATA / f"{sim}_2.npz") as d:
        X, y = d["X"], d["y"]
    df = pd.concat([ft.features(X[k:k + 10_000]) for k in range(0, len(X), 10_000)], ignore_index=True)
    df["label"] = y.astype(int)
    return df


def main():
    dl.FILES = FRESH
    dl.main()
    ex.OUT.mkdir(exist_ok=True)
    sims = {"P": "pythia", "H": "herwig"}
    train = {k: pd.read_csv(ft.DATA / f"{s}_0_features.csv") for k, s in sims.items()}
    test = {k: fresh(s) for k, s in sims.items()}

    C = [c for c in train["P"].columns if c != "label"]
    B = [c for c in C if not c.startswith("C_")]
    sets = {"B": B, "C": C,
            "C without charged kaons": [c for c in C if "kaon_ch" not in c],
            "C without any kaons": [c for c in C if "kaon" not in c]}
    models = {(s, k): ex.train(train[s], cols) for k, cols in sets.items() for s in "PH"}

    tables = []
    for t, other in (("H", "P"), ("P", "H")):
        d = test[t]
        scores = {s + k: models[s, k].predict_proba(d[c])[:, 1] for k, c in sets.items() for s in "PH"}
        stats = {}
        for k in sets:
            stats[f"AUC, trained on {sims[t]}: {k}"] = lambda a, k=k: a[t + k]
            stats[f"AUC, trained on {sims[other]}: {k}"] = lambda a, k=k: a[other + k]
            stats[f"habits: {k}"] = lambda a, k=k: a[t + k] - a[other + k]
        for k in list(sets)[2:]:
            stats[f"change from C, trained on {sims[t]}: {k}"] = lambda a, k=k: a[t + k] - a[t + "C"]
            stats[f"change from C, trained on {sims[other]}: {k}"] = lambda a, k=k: a[other + k] - a[other + "C"]
        res = ex.boot(d["label"], scores, stats)
        print(f"\nFresh {sims[t]} jets\n", res.round(4).to_string())
        tables.append(res.assign(test=sims[t]))
    pd.concat(tables).to_csv(ex.OUT / "confirm_kaons.csv")

    # Do quarks and gluons differ in kaons the same way in both simulators?
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col, label, bins in (
            (axes[0], "C_n_kaon_ch", "Charged kaons per jet", np.arange(-0.5, 9.5)),
            (axes[1], "C_z_kaon_ch", "Share of jet momentum carried by charged kaons", np.linspace(0, 1, 26))):
        mid = (bins[1:] + bins[:-1]) / 2
        for s, colour in (("P", "#d9822b"), ("H", "#3b6fb6")):
            d = test[s]
            q, g = (np.histogram(d.loc[d["label"] == v, col], bins)[0] for v in (1, 0))
            ok = (q >= 50) & (g >= 50)
            q, g = q[ok], g[ok]
            ax.errorbar(mid[ok], q / g, yerr=q / g * np.sqrt(1 / q + 1 / g),
                        marker="o", ms=4, capsize=2, color=colour, label=sims[s].capitalize())
        ax.axhline(1, color="grey", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Quark jets / gluon jets")
        ax.legend()
    fig.suptitle("What a kaon says about the jet, in each simulator")
    fig.tight_layout()
    fig.savefig(ex.OUT / "kaons.png", dpi=200)


if __name__ == "__main__":
    main()
