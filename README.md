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

## Layout

    data/raw/      raw dataset
    src/           data, training and explanation code
    notebooks/     EDA
    experiments/   hyperparameter search records
    artifacts/     saved model and explainers
    app/           Streamlit application

Setup, reproduction steps and the deployed app link will be added as the project progresses.
