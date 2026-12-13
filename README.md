# Earthquake Damage Prediction — 2015 Gorkha (Nepal) Earthquake

This project predicts the damage grade of buildings hit by the 2015 Gorkha earthquake, from
their location and how they were built. It uses DrivenData's practice competition
*Richter's Predictor: Modeling Earthquake Damage*. The data covers **260,601 buildings**
surveyed by Kathmandu Living Labs and Nepal's Central Bureau of Statistics.

`damage_grade`: **1** = low damage, **2** = medium damage, **3** = almost complete destruction.

## Deliverables

| Task | Deliverable |
|---|---|
| 1. Data analysis report | [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb) · [HTML report](reports/01_EDA.html) |
| 2. Predictive model | [`notebooks/02_Modeling.ipynb`](notebooks/02_Modeling.ipynb) · [HTML report](reports/02_Modeling.html) · [`src/predict.py`](src/predict.py) |
| 3. Recommendations to seismologists | [`03_Recommendations.md`](03_Recommendations.md) |

The notebooks render directly on GitHub. The HTML reports are code-free versions; download
them and open them in a browser, because GitHub shows `.html` files as source code. Figures
are saved in [`figures/`](figures). The notebook sources (jupytext percent format)
are in [`src/`](src).

## Key results

**Data analysis**
- **Damage was widespread.** 57% of buildings had medium damage and 33% were nearly
  destroyed; only 10% had low damage.
- **Location is the strongest factor.** The share of nearly destroyed buildings ranges from
  8.6% to 81% across top-level regions.
- **Construction matters a great deal.**
  - Mud-mortar stone (76% of buildings): 38% nearly destroyed. Engineered RC: 1.8%.
  - Swapping mud mortar for cement mortar cuts severe damage from 30.6% to 5.6% for brick.
  - Foundation `r`: 37.9% severe damage. Foundation `i`: 2.1%.
  - Three-storey masonry and older buildings are the most vulnerable.

**Model.** Models were compared with 5-fold stratified cross-validation on 80% of the data.
The final model was then tested once on a 20% stratified hold-out set. Geographic IDs are
target-encoded inside each fold, so no labels leak into training.

| Model | CV micro-F1 | CV macro-F1 | Hold-out micro-F1 | Hold-out macro-F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.569 | 0.242 | | |
| Logistic regression | 0.735 | 0.673 | | |
| LightGBM (best of 3 settings) | 0.750 | 0.701 | 0.755 | 0.708 |
| LightGBM ordinal regression with tuned thresholds | 0.749 | 0.698 | | |
| CatBoost | 0.747 | 0.697 | 0.752 | 0.704 |
| **Blend: LightGBM 0.8 + CatBoost 0.2 (final)** | **0.751** | **0.702** | **0.755** | **0.708** |

Micro-F1 is the competition metric, and for this problem it equals accuracy.

All gradient-boosting variants score within about 0.003 of each other. The blend's CV
advantage is smaller than the variation between folds, and on the hold-out set it gives no
net gain (it changes about 1% of predictions). LightGBM alone is an equally good, simpler
option. The model's errors are almost always between adjacent grades: only 174 of 52,121
hold-out buildings were confused between grade 1 and grade 3. Per-class hold-out
recall is 0.56 for grade 1, 0.85 for grade 2 and 0.65 for grade 3.

## Reproduce

1. Download `train_values.csv` and `train_labels.csv` from the
   [DrivenData competition](https://www.drivendata.org/competitions/57/nepal-earthquake/) into
   `Data/`. The data is not included here because of the competition's data terms.
2. Create the environment (Python 3.12):
   ```
   uv venv --python 3.12 .venv
   uv pip install --python .venv pandas numpy scikit-learn lightgbm catboost matplotlib seaborn shap jupyter nbconvert jupytext
   ```
3. Run the notebooks. Modeling takes about 1 hour on 24 cores, mostly CatBoost
   cross-validation.
   ```
   cd notebooks
   ../.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb
   ../.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace 02_Modeling.ipynb
   ```
   Running the modeling notebook saves the trained model to `models/damage_grade_model.joblib`.
4. Predict on new buildings. The output is `building_id,damage_grade`, the competition's
   submission format.
   ```
   .venv/Scripts/python src/predict.py <values.csv> predictions.csv
   ```
