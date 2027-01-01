"""Train and test on each simulator, at each information level, and split the accuracy drop.

total drop (PP - PH) = harder jets (PP - HH) + simulator habits (HH - PH)
"PH" means trained on Pythia, tested on Herwig.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
OUT = ROOT / "results"
LEVELS = {"A: shape": ("A_",), "B: + counting": ("A_", "B_"), "C: + particle type": ("A_", "B_", "C_")}
SEEDS = range(5)


def main():
    OUT.mkdir(exist_ok=True)
    data = {(s[0].upper(), i): pd.read_csv(ROOT / "data" / f"{s}_{i}_features.csv")
            for s in ("pythia", "herwig") for i in (0, 1)}
    rows = []
    for level, prefixes in LEVELS.items():
        cols = [c for c in data["P", 0].columns if c.startswith(prefixes)]
        for seed in SEEDS:
            auc = {}
            for train in "PH":
                # a different random 80% of the training file for each seed
                d = data[train, 0].sample(frac=0.8, random_state=seed)
                model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, tree_method="hist", random_state=seed)
                model.fit(d[cols], d["label"])
                for test in "PH":
                    t = data[test, 1]
                    auc[train + test] = roc_auc_score(t["label"], model.predict_proba(t[cols])[:, 1])
            rows.append({"level": level, "seed": seed, **auc,
                         "total_drop": auc["PP"] - auc["PH"],
                         "harder_jets": auc["PP"] - auc["HH"],
                         "simulator_habits": auc["HH"] - auc["PH"]})
            print(level, "seed", seed, {k: round(v, 4) for k, v in auc.items()})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "four_way.csv", index=False)
    summary = df.drop(columns="seed").groupby("level").agg(["mean", "std"]).round(4)
    summary.to_csv(OUT / "summary.csv")
    print("\n", summary.T.to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    for level, g in df.groupby("level"):
        ax.errorbar(g["simulator_habits"].mean(), g["PP"].mean(), xerr=g["simulator_habits"].std(),
                    yerr=g["PP"].std(), fmt="o", ms=9, capsize=3, label=level)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_xlabel("Simulator habits: AUC(H→H) − AUC(P→H)")
    ax.set_ylabel("Accuracy: AUC(P→P)")
    ax.set_title("What does extra information cost?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.png", dpi=200)


if __name__ == "__main__":
    main()
