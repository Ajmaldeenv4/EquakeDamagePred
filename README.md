# 🏚️ Earthquake Damage Prediction — 2015 Gorkha (Nepal) Earthquake

Predicting how badly a building was damaged in the 2015 Gorkha earthquake, from **where it
stands and how it was built**. The project also explains which factors drive the damage and
turns them into evidence-based recommendations.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-green)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow)
![Hold-out micro-F1](https://img.shields.io/badge/hold--out%20micro--F1-0.755-brightgreen)

---

## Table of contents
1. [Problem statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project structure](#project-structure)
4. [Task 1 — Data analysis: key findings](#task-1--data-analysis-key-findings)
5. [Task 2 — Predictive model](#task-2--predictive-model)
6. [Task 3 — Recommendations](#task-3--recommendations)
7. [How to reproduce](#how-to-reproduce)
8. [Predicting on new data](#predicting-on-new-data)
9. [Limitations](#limitations)
10. [Acknowledgements](#acknowledgements)

---

## Problem statement

On 25 April 2015 the magnitude-7.8 Gorkha earthquake struck Nepal, killing about 9,000 people
and damaging or destroying hundreds of thousands of buildings. This project is based on
DrivenData's practice competition
[*Richter's Predictor: Modeling Earthquake Damage*](https://www.drivendata.org/competitions/57/nepal-earthquake/).

| Task | Goal |
|---|---|
| **1** | Prepare a complete data analysis report on the data |
| **2** | Build a model that predicts the ordinal target `damage_grade` |
| **3** | Suggest to seismologists how to keep an earthquake from causing significant damage to many buildings |

The target `damage_grade` takes three values:

| Grade | Meaning |
|---|---|
| **1** | Low damage |
| **2** | Medium damage |
| **3** | Almost complete destruction |

## Dataset

The data comes from one of the largest post-disaster surveys ever collected, run by
[Kathmandu Living Labs](https://www.kathmandulivinglabs.org/) and Nepal's Central Bureau of
Statistics.

| File | Rows | Contents |
|---|---|---|
| `train_values.csv` | 260,601 | `building_id` + 38 features |
| `train_labels.csv` | 260,601 | `building_id`, `damage_grade` |

**Feature groups**

| Group | Features |
|---|---|
| Location | `geo_level_1_id` (31 regions), `geo_level_2_id` (1,414), `geo_level_3_id` (11,595) |
| Size and age | `count_floors_pre_eq`, `age`, `area_percentage`, `height_percentage` |
| Construction (categorical) | `foundation_type`, `roof_type`, `ground_floor_type`, `other_floor_type`, `land_surface_condition`, `position`, `plan_configuration` |
| Superstructure material (11 flags) | adobe/mud, mud-mortar stone, stone, cement-mortar stone, mud-mortar brick, cement-mortar brick, timber, bamboo, RC non-engineered, RC engineered, other |
| Use and ownership | `legal_ownership_status`, `count_families`, 11 `has_secondary_use_*` flags |

Categorical values are obfuscated as single letters (e.g. foundation type `r`) by the data
provider.

> The data is **not included** in this repository because of the competition's data terms.
> Download it from DrivenData; see [How to reproduce](#how-to-reproduce).

## Project structure

```
EquakeDamagePred/
├── README.md
├── 03_Recommendations.md        ← Task 3: recommendations to seismologists
├── requirements.txt             ← pinned package versions
├── notebooks/
│   ├── 01_EDA.ipynb             ← Task 1: data analysis report (executed, with outputs)
│   └── 02_Modeling.ipynb        ← Task 2: modeling (executed, with outputs)
├── reports/
│   ├── 01_EDA.html              ← code-free HTML versions of the notebooks
│   ├── 02_Modeling.html
│   ├── cv_model_comparison.csv  ← cross-validation scores for every model
│   └── model_results.csv        ← CV + hold-out scores
├── figures/                     ← all 14 charts used in the reports
├── src/
│   ├── 01_EDA.py                ← notebook sources (jupytext "percent" format)
│   ├── 02_Modeling.py
│   └── predict.py               ← command-line inference with the trained model
├── Data/                        ← (not tracked) competition CSVs go here
└── models/                      ← (not tracked) trained model, created by notebook 02
```

> **Viewing the reports:** the `.ipynb` notebooks render directly on GitHub. The `.html`
> reports are code-free versions; download them and open them in a browser (GitHub shows
> `.html` files as source code).

---

## Task 1 — Data analysis: key findings

Full report: [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb)

**Data quality**
- No missing values and no duplicate IDs.
- `age = 995` appears in 1,390 rows (0.53%). It is a placeholder (the next-highest age is
  200), so it is treated as "unknown".
- `count_floors_pre_eq` and `height_percentage` are strongly correlated (ρ = 0.76). No other
  pair of features exceeds |ρ| = 0.5.

**1. Damage was widespread, and the classes are imbalanced.** 57% of buildings had medium
damage, 33% were nearly destroyed, and only 10% had low damage.

<img src="figures/01_target_distribution.png" width="420">

**2. Location is the strongest factor.** The share of nearly destroyed buildings ranges from
**8.6% (region 26) to 81% (region 17)**, and finer sub-regions add more signal still.

<img src="figures/07_geo1_damage_mix.png" width="800">

**3. Superstructure material matters a great deal, and the mortar matters most.**

| Material | Share of buildings | Nearly destroyed (grade 3) |
|---|---|---|
| Stone (flag) | 3.4% | 47.3% |
| Mud-mortar stone | **76.2%** | 38.2% |
| Mud-mortar brick | 6.8% | 30.6% |
| Cement-mortar stone | 1.8% | 14.2% |
| RC (non-engineered) | 4.3% | 12.7% |
| Cement-mortar brick | 7.5% | 5.6% |
| **RC (engineered)** | 1.6% | **1.8%** |

Swapping **mud mortar for cement mortar** cuts severe damage from 30.6% to 5.6% for brick, and
from 38.2% to 14.2% for stone.

<img src="figures/06_superstructure_grade3.png" width="650">

**4. Foundation, floor and roof types matter strongly.**
- Foundation `r` (84% of buildings): **37.9%** nearly destroyed. Foundation `i`: **2.1%**.
- Roof `x`, ground floor `v` and upper floor `s`: about 5% nearly destroyed, against 34–38%
  for the common types.

**5. Height and age.**
- Severe damage peaks at **3 storeys**: 44% overall, and **48.5% within mud-stone masonry**.
- The share of low-damage buildings falls from 21% for new buildings (0–5 years) to 1.5% for
  buildings aged 51–100.

<img src="figures/04_floors_age_damage_mix.png" width="800">

---

## Task 2 — Predictive model

Full notebook: [`notebooks/02_Modeling.ipynb`](notebooks/02_Modeling.ipynb)

### Evaluation design
- **20% stratified hold-out set** (52,121 buildings), used once and only for the final model.
- **5-fold stratified cross-validation** on the other 80% to compare models.
- **Metrics:**
  - **micro-F1**, the competition metric (for this problem it equals accuracy);
  - **macro-F1** and the **confusion matrix**, so that the small grade-1 class is not ignored.
- **No leakage:** geographic IDs are target-encoded *inside each fold* (with cross-fitting).
  CatBoost uses ordered target statistics. `building_id` is dropped.

### Feature engineering
- `age_unknown` flag, with the 995 placeholder set to missing.
- Number of superstructure materials per building.
- Footprint area per floor and height per floor.
- For each geo level: building count (frequency) and a smoothed share of each damage grade
  (multiclass target encoding).

### Results

| Model | CV micro-F1 | CV macro-F1 | Hold-out micro-F1 | Hold-out macro-F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.569 | 0.242 | – | – |
| Logistic regression | 0.735 | 0.673 | – | – |
| LightGBM (best of 3 settings) | 0.750 | 0.701 | 0.755 | 0.708 |
| LightGBM ordinal regression with tuned thresholds | 0.749 | 0.698 | – | – |
| CatBoost | 0.747 | 0.697 | 0.752 | 0.704 |
| **Blend: LightGBM 0.8 + CatBoost 0.2 (final)** | **0.751** | **0.702** | **0.755** | **0.708** |

- All gradient-boosting variants score within about 0.003 of each other.
- The blend's CV advantage is smaller than the variation between folds. On the hold-out set it
  changes about 1% of predictions with no net gain, so **LightGBM alone is an equally good,
  simpler choice**.
- CV and hold-out scores agree closely, so there is no sign of overfitting.

<img src="figures/11_model_comparison.png" width="700">

### Errors
Per-class hold-out recall is 0.56 for grade 1, 0.85 for grade 2 and 0.65 for grade 3. Errors
are almost always between **adjacent grades**: only 174 of 52,121 buildings were confused
between grade 1 and grade 3. If finding low-damage buildings matters more, up-weighting
grade 1 by 1.3 raises its recall to 0.62 at a cost of only 0.0002 micro-F1.

<img src="figures/12_confusion_matrix.png" width="800">

### What drives the predictions (SHAP)
- **Location comes first**, through the sub-region damage encodings.
- **Then:** age, ground-floor type, foundation type, mud-mortar stone, cement-mortar brick and
  roof type.
- **With location accounted for**, the *protective* construction types have large effects
  pushing away from grade 3: foundation `i` −1.03, ground floor `v` −0.81, roof `x` −0.56,
  cement-mortar brick −0.54, engineered RC −0.36.

<img src="figures/14_shap_grade3_summary.png" width="600">

---

## Task 3 — Recommendations

Full document: [`03_Recommendations.md`](03_Recommendations.md)

An earthquake cannot be prevented, but an earthquake *becoming a disaster* can. Damage
depends on **hazard** (how hard the ground shook) × **vulnerability** (how well a building
resists). Each action below is backed by the data.

| # | Action | Evidence |
|---|---|---|
| 1 | Retrofit and stop building mud-mortar stone/adobe | 76% of buildings; 38–47% nearly destroyed, against 1.8% for engineered RC |
| 2 | Require cement mortar instead of mud mortar | Severe damage 30.6% → 5.6% (brick), 38.2% → 14.2% (stone) |
| 3 | Better foundations (plinth bands) and rigid floors/roofs | Foundation `r` 37.9% vs `i` 2.1%; roof `x` / floors `v`, `s` about 5% |
| 4 | Cap load-bearing masonry at 2 storeys | 3-storey mud-stone masonry: 48.5% nearly destroyed |
| 5 | Seismic microzonation; prioritise the worst regions | Regional severe-damage share from 8.6% to 81% |
| 6 | Inspect and retrofit older buildings first | Low-damage share falls from 21% (new) to 1.5% (51–100 yrs) |
| 7 | Use the model for triage and vulnerability maps | Hold-out micro-F1 0.755 vs 0.569 baseline |
| 8 | Collect better data: ground motion, soil, code compliance | Not in the current survey |

---

## How to reproduce

**1. Get the data.** Download `train_values.csv` and `train_labels.csv` from the
[competition page](https://www.drivendata.org/competitions/57/nepal-earthquake/data/) and put
them in `Data/`.

**2. Create the environment.** Use Python 3.12. CatBoost and LightGBM may not have wheels for
newer Python versions yet.

With [uv](https://docs.astral.sh/uv/):
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
```
Or with plain pip:
```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
# .venv/bin/pip install -r requirements.txt        # macOS / Linux
```

**3. Run the notebooks.** Running them in place updates figures and reports. On a 24-core
CPU the EDA takes about 2 minutes and modeling about 1 hour, mostly CatBoost
cross-validation.
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Modeling.ipynb --ExecutePreprocessor.timeout=-1
```
You can also open them interactively with `jupyter lab`. To edit the code, change
`src/*.py` and regenerate the notebook with `jupytext --to ipynb -o notebooks/02_Modeling.ipynb src/02_Modeling.py`.

For a quick functional test (20k rows and few iterations, a few minutes), set `SMOKE=1`
before running `02_Modeling.ipynb`.

## Predicting on new data

Notebook 02 saves the final model, refit on all 260,601 buildings, to
`models/damage_grade_model.joblib`. To score new buildings:

```bash
python src/predict.py path/to/values.csv predictions.csv
```

The input needs the same columns as `train_values.csv`. The output is
`building_id,damage_grade`, the DrivenData submission format.

## Limitations

- **Observational data.** The findings are associations, not proven causes. Construction type
  is partly confounded with location (urban vs rural).
- **No direct measure of shaking.** There is no ground acceleration or distance to the
  rupture, so location IDs stand in for shaking intensity. The model therefore works best for
  buildings in regions already present in the training data.
- **Obfuscated categories.** Codes such as foundation `r` cannot be mapped to real
  construction types without the provider's key; the engineering interpretations in Task 3
  are inferred from the damage patterns.
- **One event.** Patterns learned from Gorkha may not carry over directly to other
  earthquakes or regions.

## Acknowledgements

- Data: [Kathmandu Living Labs](https://www.kathmandulivinglabs.org/) and the
  [Central Bureau of Statistics, Nepal](https://cbs.gov.np/), via the
  [2015 Nepal Earthquake Open Data Portal](http://eq2015.npc.gov.np/).
- Competition: [DrivenData — Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/).
