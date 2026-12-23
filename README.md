# Diabetes Risk Classification — CDC Health Indicators

Binary classification of prediabetes or diabetes from 21 survey answers (BRFSS 2015) with logistic regression and
SGD in scikit-learn, served in a Streamlit app.

## Data

- [CDC Diabetes Health Indicators](https://doi.org/10.24432/C53919) (UCI, CC BY 4.0): 253,680 survey responses,
  21 features (health conditions, habits, BMI, age band, education, income). About 14% are positive. The data is
  saved in `data/cdc_diabetes.csv.gz`.

## Method

- **Target:** `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes).
- **Preprocessing:** `StandardScaler` inside a `Pipeline`, fitted within each fold.
- **Validation:** stratified 80/20 split (`random_state=42`), then `StratifiedKFold(5)` with `GridSearchCV` scored by ROC-AUC.
- **Models:** `DummyClassifier` (baseline), `SGDClassifier` (log loss) and `LogisticRegression`. The selected model
  is logistic regression with `C=0.01`.
- **Test (threshold 0.5):** accuracy 0.862, precision 0.519, recall 0.158, F1 0.242, ROC-AUC 0.819.

The app's **Technical report** tab covers results, threshold analysis and limitations, and `ARCHITECTURE.md`
describes the code structure. The app opens in English. Switch to Spanish with the sidebar selector or `?lang=es` in the URL.

The app is an educational demonstration, not a medical diagnosis.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The `.joblib` artifact requires scikit-learn 1.7.2 (pinned). To regenerate it:

1. `pip install ucimlrepo`
2. `python prepare_data.py` (needs internet)
3. `python train_model.py` (a few seconds)
