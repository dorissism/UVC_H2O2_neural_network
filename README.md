# UVC/H2O2 multi-output surrogate model

Computational companion to Michaelsen et al., “Multi-output surrogate modeling of coupled technical and climate-change responses in UVC/H2O2 treatment”.

## Contents and provenance

- `Modelo_Final_TCC_UVC_H2O2_correcao_finalv5.ipynb`: unchanged executed audit notebook, including archived training and evaluation outputs. Original Portuguese code/comments are retained for provenance.
- `factorial_data.csv`: 11 experimental conditions and kinetic responses extracted from the notebook (eight factorial runs and three center-point replicates).
- `monte_carlo.csv`: 97,940 regenerated model scenarios, not independent experimental observations. Column names retain the notebook's Portuguese labels and units.
- `modelo_rede_final_128_64_lr1e-4.keras`: archived trained model (Keras 3.13.2); `scalers.json`: reconstructed training-only means and scales, with input order.
- `regenerate_data.py`: numerical cells extracted from v5, with imports and explicit NumPy seed initialization; regenerates the data and split/scalers without TensorFlow.
- `verify_saved_model.py`: NumPy inference using the archived dense-layer weights; evaluates hold-out and factorial comparisons.
- `rerun_grid_search.py`: optional grid-search procedure extracted from the executed v4 notebook, applied to regenerated v5 data. This script has not been rerun in the packaging environment.
- `Figure_5_data.csv`, `Figure_5_corrected.svg`, `Figure_5_corrected.png`: approved factorial comparison data and graphics. `plot_figure5.py` independently recreates the two scatter panels from the CSV; its styling is not identical to the archived graphic.

## Verification without retraining

From this directory, create a Python virtual environment and install `pip install -r requirements-verification.txt`. Run:

```sh
python verify_saved_model.py
python plot_figure5.py
```

The first command regenerates the numerical population and writes `monte_carlo_regenerated.csv` and `metrics_reproduced.csv`. Expected counts: 100,000 initial draws, 15 nonpositive kinetic realizations excluded, 2,045 additional scenarios excluded by the 8.53 h limit, 97,940 retained. Expected split: 62,681 training, 15,671 validation, 19,588 test. Expected hold-out R2: 0.9220 (k), 0.8161 (GWP); MAPE: 11.52%, 11.64%. Factorial comparison R2: 0.9977, 0.9168; MAPE: 4.59%, 5.16%.

## Training and tuning

Install the packages in `requirements-training.txt` in a separate compatible environment. The exact original training dependency versions were not recorded in the notebook; the list is not an original environment lockfile. The optional `python rerun_grid_search.py` runs the 27 combinations with explicit validation, up to 50 epochs and patience 10. The archived v5 notebook uses the selected 128/64 architecture and learning rate 0.0001, trains for up to 300 epochs with batch size 128 and validation-loss early stopping (patience 20). Run the notebook in a separate working copy: it writes a model file with the same name as the archived weights. Training and tuning have not been rerun during packaging. Seeds and deterministic operations do not guarantee bitwise identical results across software/hardware environments.

## Interpretation boundaries

The modeled functional unit is a 150 mL batch treated to nominal 99% EE2 removal. GWP is calculated, not measured. The model-generated hold-out scenarios evaluate surrogate fidelity; comparison with original factorial runs is a consistency assessment, not independent external validation. The synthetic matrix and laboratory-scale inventory bound transferability. The dataset contains modeled scenarios and factorial kinetic responses, not raw analytical time series or a full LCA database export.

## Release status

Prepared for author review and replacement of the outdated repository files. No license is assigned here; the authors should determine the appropriate license and confirm permissions before publication. No GitHub upload has been performed. SHA256SUMS records the packaged files.
