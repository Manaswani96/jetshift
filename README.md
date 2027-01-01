# JetShift

**Does a jet tagger learn physics, or its simulator's habits?**

Quark/gluon taggers are trained on simulated jets, and simulators disagree about soft particles and hadronization. JetShift trains and tests the same model on Pythia and Herwig jets in all four combinations, at three levels of input information, to separate two effects:

```
total drop (PP - PH) = harder jets (PP - HH) + simulator habits (HH - PH)
```

Each term is an AUC. `PH` means trained on Pythia, tested on Herwig.

| Level | Information given to the model |
| --- | --- |
| A | Jet shape: mass, width, angularities, core momentum |
| B | A + particle counts and momentum sharing |
| C | B + particle types |

## Results

Mean over 5 training seeds, 100,000 test jets per simulator (AUC).

| Level | PP | PH | HP | HH | Total drop | Harder jets | Simulator habits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: shape | 0.7939 | 0.7477 | 0.7844 | 0.7516 | 0.0462 | 0.0423 | 0.0039 |
| B: + counting | 0.8699 | 0.8015 | 0.8606 | 0.8087 | 0.0683 | 0.0611 | 0.0072 |
| C: + particle type | 0.8833 | 0.8012 | 0.8657 | 0.8179 | 0.0821 | 0.0654 | 0.0167 |

- Most of the Pythia-to-Herwig drop (80-92%) is there because Herwig jets are harder to separate, not because of the training simulator.
- The part caused by the training simulator grows with more detailed information, from 0.004 to 0.017.
- Particle types add 0.013 AUC within Pythia, but a Pythia-trained model gains nothing from them on Herwig jets (0.8015 to 0.8012).

![Accuracy against simulator habits](results/tradeoff.png)

### Which particle types cause it?

Adding one particle type at a time to level B, tested on Herwig jets (change in AUC, 95% bootstrap interval):

| Added | Trained on Herwig | Trained on Pythia |
| --- | --- | --- |
| Charged kaons | +0.0007 [0.0003, 0.0010] | **-0.0039 [-0.0044, -0.0033]** |
| Neutral kaons | +0.0005 [0.0002, 0.0008] | -0.0016 [-0.0020, -0.0012] |
| Leptons | +0.0004 [0.0001, 0.0007] | -0.0011 [-0.0017, -0.0005] |
| Pions | +0.0017 [0.0013, 0.0023] | +0.0007 [0.0001, 0.0013] |
| Neutrons | +0.0028 [0.0023, 0.0032] | +0.0021 [0.0016, 0.0026] |
| Protons | +0.0031 [0.0026, 0.0036] | +0.0027 [0.0022, 0.0032] |
| Photons | +0.0046 [0.0039, 0.0052] | +0.0030 [0.0022, 0.0038] |

Kaons help when the simulators match and hurt when they do not. The same happens from Herwig to Pythia. Photons, protons and neutrons mostly transfer.

![AUC gained from each particle type](results/particle_types.png)

### Confirmed on unseen jets

The kaon pattern was found on the test jets above, so it was checked on a third file from each simulator (100,000 new jets each). Change in AUC when all kaon features are removed from level C:

| Tested on | Matching simulator | Other simulator | Simulator habits, before and after |
| --- | --- | --- | --- |
| Herwig | -0.0009 [-0.0012, -0.0005] | **+0.0026 [0.0022, 0.0029]** | 0.0175 to 0.0140 |
| Pythia | -0.0003 [-0.0006, -0.0000] | **+0.0013 [0.0010, 0.0017]** | 0.0177 to 0.0161 |

Removing kaons costs under 0.001 AUC on the matching simulator and improves transfer in both directions. Kaons are only part of the cause: removing them undoes about a third (Herwig jets) or a fifth (Pythia jets) of the extra simulator dependence that particle types add over level B.

![Quark-to-gluon ratio against charged kaon content](results/kaons.png)

## Run it

```
python -m pip install -r requirements.txt
python 01_download.py    # about 400 MB from Zenodo
python 02_features.py
python 03_four_way.py    # writes tables and the plot to results/
python 04_explain.py     # error bars, particle types and SHAP
python 05_confirm_kaons.py  # check the kaon result on unseen jets
```

## Limits

- Neither simulator is nature, so a small gap means less dependence on one simulator, not correct physics.
- The jets have no detector simulation.
- Error bars in `03_four_way.py` cover retraining only. `04_explain.py` covers the choice of test jets.
- Level C uses exact particle types from the simulation. Real detectors often cannot separate kaons from other charged hadrons.
- One model type (XGBoost) with fixed settings.

## Related work

Simulator dependence in quark/gluon tagging is well known. This project looks at which input information carries it.

- [Performance versus resilience in modern quark-gluon tagging](https://arxiv.org/abs/2212.10493): cross-training on Pythia and Herwig, and training on a mix of the two.
- [The physics behind ML-based quark-gluon taggers](https://arxiv.org/abs/2507.21214): what taggers learn, with a Herwig comparison.
- [The Pareto frontier of resilient jet tagging](https://arxiv.org/abs/2509.19431): accuracy against simulator dependence across architectures.
- [Bridging the generator gap](https://arxiv.org/abs/2612.00181): repairing a trained tagger for the other simulator.

## Data

P. T. Komiske, E. M. Metodiev and J. Thaler, *Energy Flow Networks: Deep Sets for Particle Jets*, JHEP 01 (2019) 121, [arXiv:1810.05165](https://arxiv.org/abs/1810.05165).
Pythia jets: [10.5281/zenodo.3164691](https://doi.org/10.5281/zenodo.3164691). Herwig jets: [10.5281/zenodo.3066475](https://doi.org/10.5281/zenodo.3066475).
## Status

🚧 In progress. The first experiment is complete. Next question: does the kaon effect survive with the particle labels a real detector can give?

---

Made by **Mahi** (https://github.com/Manaswani96)

Collaborations are open! Got an idea, a question or a third simulator? [Open an issue](../../issues) and let's collide 💥