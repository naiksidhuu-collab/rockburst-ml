# Rockburst risk prediction from microseismic indicators

A reproducible machine-learning pipeline that classifies rockburst risk in tunnels (none / slight / moderate / intense) from seven microseismic monitoring indicators, and asks which indicators drive the prediction.

**Author:** Siddu Boda (individual project, December 2026). The study design, analysis and interpretation are my own; parts of the code were written with the help of an AI coding assistant, and I ran, checked and interpreted all results.

## Quick start
```bash
pip install scikit-learn pandas matplotlib openpyxl
python src/run_experiment.py data/rockburst_liang2020.csv
```
Outputs go to `results/`: `metrics.csv`, one confusion matrix per model, `importance.png`, `run_log.txt`. A Google Colab version is in `notebooks/`.

## Repository layout
| Path | Contents |
|---|---|
| `src/run_experiment.py` | Full pipeline: models, repeated stratified CV, metrics, confusion matrices, permutation importance |
| `src/config.py` | Column names and settings |
| `src/smoke_test.py` | Quick check that the data loads and the pipeline runs |
| `data/rockburst_liang2020.csv` | Liang et al. (2020) dataset, transcribed to CSV (CC BY 4.0, see below) |
| `results/` | Outputs of the run reported below (11 Dec 2026) |

## Plain-language summary
Using 91 tunnel sections whose microseismic activity was recorded before a rockburst (or no rockburst), five machine-learning models were trained to predict the risk level: none, slight, moderate or intense. The best model got the level right about two times in three (macro-F1 0.67), against roughly one in four by guessing. Most mistakes were "one step off" (for example slight vs moderate). Of the 11 intense bursts, 8 were predicted as intense, 2 as moderate and 1 as none. That one missed intense case is the error that would matter most in a real mine. The amount of microseismic activity that had built up (number of events, energy released, deformed rock volume) mattered most. How long the activity had been building up (incubation time) added almost nothing on its own.

## Data
Liang, W., Sari, Y. A., Zhao, G., McKinnon, S., Wu, H. (2020). *Rockburst dataset in tunnels*. Mendeley Data, V1. doi:10.17632/t9m76twr72.1 (CC BY 4.0). 91 cases from tunnel excavation; 7 microseismic indicators (D1–D7); classes: none 34, slight 21, moderate 25, intense 11. Transcribed from the dataset PDF to CSV; row count and class counts match the published description.

## Method
Five classifiers (logistic regression, SVM-RBF, gradient boosting, k-NN, random forest). Repeated stratified 5-fold cross-validation (10 repeats, 50 test folds); scaling fitted inside each fold; balanced class weights where supported. Metrics: macro-F1 and balanced accuracy (because of class imbalance), plus accuracy. Confusion matrices from 5-fold out-of-fold predictions. Permutation importance (50 repeats) on the best model.

## Results (mean ± std over 50 folds)
| Model | Macro-F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| Logistic regression | **0.67 ± 0.11** | **0.68 ± 0.11** | 0.67 ± 0.10 |
| SVM (RBF) | 0.67 ± 0.11 | 0.66 ± 0.11 | 0.66 ± 0.10 |
| Gradient boosting | 0.65 ± 0.13 | 0.66 ± 0.13 | 0.69 ± 0.10 |
| k-NN | 0.64 ± 0.13 | 0.64 ± 0.12 | 0.67 ± 0.10 |
| Random forest | 0.63 ± 0.12 | 0.63 ± 0.11 | 0.67 ± 0.09 |

Logistic regression, out-of-fold: intense 8/11 correct (2 → moderate, 1 → none); moderate 17/25; slight 12/21; none 26/34. No none/slight case was predicted as intense.

Permutation importance (drop in macro-F1): cumulative events 0.14, log cumulative apparent volume 0.13, log cumulative energy 0.13, log energy rate 0.09, log apparent-volume rate 0.07, event rate 0.02, incubation time ≈ 0.

![Permutation importance](results/importance.png)

## Interpretation
- **The models perform about the same.** Differences of 0.01–0.04 macro-F1 are much smaller than the fold-to-fold spread (±0.11). The honest conclusion is that a simple linear model is as good as complex ones on 91 cases, not that logistic regression "wins".
- **Signal is real but limited.** All models are well above chance, so microseismic build-up carries information about burst severity. With about 1 error in 3 it is a screening aid, not a decision tool.
- **Physically sensible drivers.** Accumulated events, energy and apparent volume reflect stored and released strain energy and rock damage, consistent with energy-based rockburst theory.
- **Caveats on importance.** Importance was computed on the model fitted to all 91 cases, and the cumulative indicators are correlated with each other, so their importance is shared and individual rankings are not reliable.

## Limitations
Small sample from tunnel projects (not mines); class labels come from field judgement; each case is a static summary, not a time series; no external test set; no tuning of model settings (deliberate, to avoid overfitting a small dataset).

## Next steps
1. Cost-sensitive evaluation that penalises missing an intense burst more than a one-level error.
2. Combine microseismic indicators with rock-mass classification and in-situ stress data (other public rockburst databases) — the bridge to AI-assisted ground control design.
3. Time-series early warning from raw microseismic event catalogues.
4. Uncertainty-aware predictions (calibrated probabilities) for support-design decisions.


## Data licence and citation
Liang, W., Sari, Y. A., Zhao, G., McKinnon, S., Wu, H. (2020). *Rockburst dataset in tunnels*. Mendeley Data, V1. https://doi.org/10.17632/t9m76twr72.1. Licensed under CC BY 4.0; the CSV here is a transcription of that dataset. Please cite the original authors if you use it.

## Licence
Code: MIT (see `LICENSE`). Data: CC BY 4.0 (original authors).
