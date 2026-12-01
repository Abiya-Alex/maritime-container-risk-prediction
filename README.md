# Maritime container risk prediction

A comparative ML project on classifying maritime containers into low, medium and high risk. The idea was to investigate how inspection prioritisation might work when labelled customs data is unavailable, and whether predictions could be explained using SHAP.

This was a three-member MSc Artificial Intelligence project at De Montfort University, Dubai. The dataset is synthetic; the results are not evidence of performance on real customs inspections.

## Dataset

25,000 simulated records, with 12 input attributes covering cargo, shipment context, compliance and operational indicators. The target is generated from a noisy latent risk score. `risk_probability` is excluded from training because it directly determines the target label.

| Class | Records |
| --- | ---: |
| Low | 12,748 |
| Medium | 11,932 |
| High | 320 |

![Class distribution](reports/figures/class_distribution.webp)

## Approach

```mermaid
flowchart TD
    A[Synthetic maritime dataset] --> B[Data cleaning and feature preparation]
    B --> C[Exclude target and latent risk score]
    C --> D[Stratified train-test split]
    D --> E[Logistic Regression]
    D --> F[Random Forest]
    D --> G[XGBoost]
    E --> H[Model evaluation]
    F --> H
    G --> H
    H --> I[SHAP analysis]
    I --> J[Global feature importance]
    I --> K[Local prediction explanations]
    J --> L[Risk-based decision support]
    K --> L
```

The original experiments used an 80/20 stratified split, one-hot encoding, scaling for Logistic Regression, class weighting and five-fold grid search with weighted F1 as the selection metric. The local training script uses the recorded best parameters and fits preprocessing on the training partition only.

## Original results

| Model | Accuracy | Weighted F1 | High-risk recall | High-risk precision | High-risk ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 68.50% | 69.03% | 95.31% | 18.15% | 0.986 |
| Random Forest | 72.46% | 72.04% | 12.50% | 61.54% | 0.980 |
| XGBoost | 71.90% | 71.81% | 51.56% | 39.29% | 0.974 |

These are archived experiment results, not metrics from the revised training script. Random Forest performed best on weighted F1, but Logistic Regression detected 61 of the 64 high-risk test cases, compared with 8 for Random Forest and 33 for XGBoost. The trade-off is a higher false-positive workload. Accuracy alone is not sufficient for this task.

![Logistic Regression confusion matrix](reports/figures/lr_confusion_matrix.webp)
![Random Forest confusion matrix](reports/figures/rf_confusion_matrix.webp)
![XGBoost confusion matrix](reports/figures/xgb_confusion_matrix.webp)

## Explainability

The archived SHAP analysis includes global feature importance, summary plots and local waterfall explanations. Seal integrity, weight anomalies, documentation issues, route deviation and congestion were prominent in the simulated experiments. The labels themselves were generated partly from these features, so this is not independent evidence of real-world risk factors.

![Random Forest SHAP summary](reports/figures/random_forest_shap_summary_high.png)

SHAP magnitudes from different models may use different output units. The new explanation script instead explains high-class probability consistently across models, on a small held-out sample.

## Run locally

Use Python 3.13 (tested); Python 3.12 may also work.

```bash
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`  
macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.train --model all
python -m src.explain --model lr
```

Generated pipelines, metrics and new explanations are written to `runs/`. Use `--model rf` or `--model xgb` to train or explain those models individually. The original generator can be run using `python src/generate_data.py`; it writes a CSV to the current directory. The supplied workbook is used by default.

## Files

- `src/`: original data generator and new local training/explanation scripts.
- `data/`: supplied synthetic workbook.
- `notebooks/`: archived original experiments, with outputs and Colab mount calls removed. They retain the original grid search and are provided for reference, not as the supported execution path. Some expect files in the working directory and older package APIs.
- `reports/`: original figures, result CSVs and [technical report](reports/technical_report.pdf) (original six-page report, anonymised).
- `models/`: original XGBoost JSON model for reference. Use newly trained pipelines for inference; the archive model alone does not include preprocessing.
- `tests/`: dataset, split and pipeline checks.

## Limitations

Only 1.28% of records belong to the high-risk class. Class weighting does not eliminate the need for minority-class evaluation. The synthetic labels reflect a designed risk function, not actual inspection outcomes. Country and company names are simulated categories, not findings about real entities. Any operational use would require authorised real-world data, independent validation, calibration and human oversight.

## Credits

Collaborative academic work by a three-member MSc AI team. This portfolio edition reorganises the original materials and adds local execution and tests. Contributor contact details are withheld. The original report has not been represented as a peer-reviewed publication. Rights to shared academic material remain with its respective contributors; obtain their permission before redistribution.

## Local verification

The revised training command was executed against the supplied workbook using Python 3.13 and the core package versions in `requirements.txt`. Both tests passed. The new results are saved separately in `reports/reproduction/`:

| Model | Accuracy | High-risk recall |
| --- | ---: | ---: |
| Logistic Regression | 68.50% | 95.31% |
| Random Forest | 72.42% | 10.94% |
| XGBoost | 71.90% | 51.56% |

Random Forest differs slightly from the original experiment. The original grid search was not repeated. The new SHAP script was smoke-tested on three held-out Logistic Regression samples; the other two explanation runs were not tested.
