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

_In progress._

## Run it

```
python -m pip install -r requirements.txt
python 01_download.py    # about 400 MB from Zenodo
python 02_features.py
python 03_four_way.py    # writes tables and the plot to results/
```

## Limits

- Neither simulator is nature, so a small gap means less dependence on one simulator, not correct physics.
- The jets have no detector simulation.
- Error bars cover retraining on different subsets, not the choice of test jets.

## Data

P. T. Komiske, E. M. Metodiev and J. Thaler, *Energy Flow Networks: Deep Sets for Particle Jets*, JHEP 01 (2019) 121, [arXiv:1810.05165](https://arxiv.org/abs/1810.05165).
Pythia jets: [10.5281/zenodo.3164691](https://doi.org/10.5281/zenodo.3164691). Herwig jets: [10.5281/zenodo.3066475](https://doi.org/10.5281/zenodo.3066475).
