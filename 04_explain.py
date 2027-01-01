"""Check the main result and explain it.

1. Error bars that include the choice of test jets (paired bootstrap).
2. Which particle type causes the simulator dependence? Add one type at a time to level B.
3. SHAP: what does each simulator's model rely on?
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
OUT = ROOT / "results"
SPECIES = ["pion", "photon", "kaon_ch", "kaon_0", "proton", "neutron", "lepton"]
N_BOOT = 200


def train(d, cols):
    model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", random_state=0)
    return model.fit(d[cols], d["label"])


def boot(y, scores, stats):
    """Bootstrap test jets. Every score sees the same resampled jets, so differences are paired."""
    y, rng, draws = np.asarray(y), np.random.default_rng(0), []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        auc = {k: roc_auc_score(y[i], s[i]) for k, s in scores.items()}
        draws.append({name: f(auc) for name, f in stats.items()})
    auc = {k: roc_auc_score(y, s) for k, s in scores.items()}
    lo, hi = pd.DataFrame(draws).quantile([0.025, 0.975]).to_numpy()
    return pd.DataFrame({"value": [f(auc) for f in stats.values()], "low95": lo, "high95": hi}, index=list(stats))


def main():
    OUT.mkdir(exist_ok=True)
    data = {(s[0].upper(), i): pd.read_csv(ROOT / "data" / f"{s}_{i}_features.csv")
            for s in ("pythia", "herwig") for i in (0, 1)}
    names = data["P", 0].columns
    A = [c for c in names if c.startswith("A_")]
    B = A + [c for c in names if c.startswith("B_")]
    C = B + [c for c in names if c.startswith("C_")]
    sets = {"A": A, "B": B, "C": C, **{f"B+{s}": B + [f"C_n_{s}", f"C_z_{s}"] for s in SPECIES}}

    models = {}
    for k, cols in sets.items():
        print("training", k)
        for sim in "PH":
            models[sim, k] = train(data[sim, 0], cols)

    for test, other in (("H", "P"), ("P", "H")):
        t = data[test, 1]
        s = {sim + k: models[sim, k].predict_proba(t[c])[:, 1] for k, c in sets.items() for sim in "PH"}
        stats = {f"habits {k}": (lambda a, k=k: a[test + k] - a[other + k]) for k in sets}
        for k in list(sets)[2:]:
            stats[f"gain over B, same simulator: {k}"] = lambda a, k=k: a[test + k] - a[test + "B"]
            stats[f"gain over B, other simulator: {k}"] = lambda a, k=k: a[other + k] - a[other + "B"]
        res = boot(t["label"], s, stats)
        name = {"H": "herwig", "P": "pythia"}[test]
        res.to_csv(OUT / f"checks_test_on_{name}.csv")
        print(f"\nTested on {name}\n", res.round(4).to_string())
        if test == "H":
            main_res = res

    # one particle type at a time
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pos = np.arange(len(SPECIES))
    for off, where, colour in ((-0.18, "same", "#3b6fb6"), (0.18, "other", "#d9822b")):
        r = main_res.loc[[f"gain over B, {where} simulator: B+{s}" for s in SPECIES]]
        err = np.clip([r["value"] - r["low95"], r["high95"] - r["value"]], 0, None)
        ax.bar(pos + off, r["value"], 0.36, yerr=err, capsize=3, color=colour,
               label="trained on Herwig" if where == "same" else "trained on Pythia")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(pos, [s.replace("_ch", " ±").replace("_0", " 0") for s in SPECIES])
    ax.set_ylabel("AUC gained over level B")
    ax.set_title("Which particle types help on Herwig jets?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "particle_types.png", dpi=200)

    # SHAP on the same Herwig jets for both level C models (XGBoost's built-in TreeSHAP)
    t = data["H", 1].sample(20_000, random_state=0)[C]
    shap = pd.DataFrame({n: np.abs(models[sim, "C"].get_booster().predict(
        xgb.DMatrix(t), pred_contribs=True)[:, :-1]).mean(0)
        for sim, n in (("P", "trained on Pythia"), ("H", "trained on Herwig"))}, index=C)
    shap.to_csv(OUT / "shap.csv")
    top = shap.loc[shap.max(axis=1).nlargest(12).index[::-1]]
    ax = top.plot.barh(figsize=(7.5, 5.5), color=["#d9822b", "#3b6fb6"])
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title("What each model relies on, for the same Herwig jets")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "shap.png", dpi=200)
    print("\nSHAP, top features\n", top[::-1].round(3).to_string())

    means = pd.concat({f"{s} {q}": data[s, 1][data[s, 1]["label"] == v][[f"C_n_{x}" for x in SPECIES]].mean()
                       for s in "PH" for q, v in (("quark", 1), ("gluon", 0))}, axis=1)
    means.to_csv(OUT / "particle_counts.csv")
    print("\nAverage particles per jet\n", means.round(2).to_string())


if __name__ == "__main__":
    main()
