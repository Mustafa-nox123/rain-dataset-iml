# Rain Tomorrow: an explainable ML application

Course project (Introduction to Machine Learning, Project 2). Predicts whether it
will rain tomorrow at an Australian weather station and explains each prediction
with LIME and SHAP.

## Dataset

Rain in Australia (`weatherAUS.csv`), daily observations from the Australian
Bureau of Meteorology, 2007-11-01 to 2017-06-25, 49 stations.

- 142,193 rows, binary target `RainTomorrow` (22.4% "Yes")
- 22 input features: `Location`, 20 weather measurements, and `Month` derived from `Date`
- `RISK_MM` is the amount of rain recorded the next day, so it leaks the target and is dropped

Fetch and verify the data:

    python src/download_data.py

## Reproduce

Python 3.13. Install the pinned packages, fetch the data, then train:

    pip install -r requirements.txt
    python src/download_data.py
    python src/train.py

`src/train.py` tunes four models on the validation year, refits each best setting on
train + validation, scores once on the test year, and writes:

- `experiments/tuning_results.csv`: every hyperparameter trial with its validation metrics
- `experiments/final_results.json`: best settings, thresholds and test metrics
- `experiments/test_predictions.csv`: test-set probabilities from each model
- `artifacts/model.joblib`: the selected model (LightGBM pipeline)
- `artifacts/baseline_logreg.joblib`: the logistic regression baseline

The notebooks need the extra packages in `requirements-dev.txt`.

## Split

| Split | Dates | Rows |
|---|---|---|
| Train | Nov 2007 to Jun 2015 | 107,502 |
| Validation | Jul 2015 to Jun 2016 | 17,405 |
| Test | Jul 2016 to Jun 2017 | 17,286 |

## Test results

| Model | ROC AUC | PR AUC | Log loss | F1 at tuned threshold |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.864 | 0.701 | 0.366 | 0.643 |
| Random Forest | 0.875 | 0.722 | 0.355 | 0.649 |
| MLP | 0.888 | 0.750 | 0.336 | 0.671 |
| **LightGBM (selected)** | **0.893** | **0.760** | **0.328** | **0.679** |

Details and discussion are in `notebooks/02_modelling.ipynb`.

## Explanations

Both methods explain the same model output, the log-odds of rain, with one value per original input feature.

    python src/build_explainers.py         # save the LIME and SHAP explainers and meta.json
    python src/evaluate_explanations.py    # evaluate on 50 random test observations

| Measure (50 test observations) | Mean | Median |
|---|---|---|
| LIME local fidelity (weighted R2) | 0.226 | 0.209 |
| SHAP absolute reconstruction error | < 1e-13 | < 1e-13 |
| Top-3 feature agreement | 0.720 | 0.667 |
| Directional agreement on shared top-3 features | 1.000 | 1.000 |

LIME's settings were chosen on validation-year rows (`src/tune_lime.py`, `src/compare_lime_variants.py`).
Case studies and the seed-stability check are in `notebooks/03_explanations.ipynb`.

## Layout

    data/raw/      raw dataset
    src/           data loading, preprocessing, training and explanation code
    notebooks/     01 EDA, 02 model experiments, 03 explanation evaluation
    experiments/   tuning records, test results, explanation evaluation records
    artifacts/     saved model, explainers and input metadata
    app/           Streamlit application

**Live app:** https://rain-dataset-iml.streamlit.app

## Run the app

The app loads the saved model and explainers from `artifacts/` and never retrains.

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

Deployed on Streamlit Community Cloud from `app/streamlit_app.py` (Python 3.13).
