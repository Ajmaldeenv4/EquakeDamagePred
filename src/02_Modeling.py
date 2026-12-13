# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Task 2 — Predicting `damage_grade` (1 = low, 2 = medium, 3 = near-complete destruction)
#
# **Evaluation design.** The data has no separate test set, so:
# - **20% stratified hold-out** (52,121 buildings) is locked away and used once, for the final
#   model only.
# - **5-fold stratified cross-validation** on the remaining 80% is used to compare models.
# - **Primary metric: micro-averaged F1** (the DrivenData competition metric; for single-label
#   multiclass it equals accuracy). **Macro-F1** and the **confusion matrix** are also reported,
#   because grade 1 is only ≈10% of buildings and is easy to ignore.
#
# **Leakage control.** Geographic IDs (up to 11,595 regions) are the strongest signal. They are
# target-encoded **inside each fold only** (sklearn `TargetEncoder`, whose `fit_transform`
# itself cross-fits), or handled by CatBoost's ordered target statistics. `building_id` is a
# random identifier and is dropped.
#
# **Models compared:** majority-class baseline → multinomial logistic regression → LightGBM
# (classifier) → LightGBM ordinal regression with tuned thresholds → CatBoost → LightGBM +
# CatBoost probability blend.

# %%
import warnings
warnings.filterwarnings("ignore")
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from IPython.display import display

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import TargetEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import lightgbm as lgb
from catboost import CatBoostClassifier
import shap

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA, FIG, MODELS, REPORTS = (ROOT / d for d in ("Data", "figures", "models", "reports"))
for d in (FIG, MODELS, REPORTS):
    d.mkdir(exist_ok=True)
SEED = 42
N_JOBS = -1
sns.set_theme(style="whitegrid")

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 1. Data & feature preparation

# %%
df = pd.read_csv(DATA / "train_values.csv").merge(pd.read_csv(DATA / "train_labels.csv"),
                                                  on="building_id", validate="one_to_one")
import os
SMOKE = os.environ.get("SMOKE") == "1"   # quick functional test on a small sample
if SMOKE:
    df = df.sample(20000, random_state=SEED).reset_index(drop=True)
GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
CAT = ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
       "other_floor_type", "position", "plan_configuration", "legal_ownership_status"]

def base_features(frame):
    """Row-wise feature engineering only (no target information, so no leakage)."""
    X = frame.drop(columns=["building_id", "damage_grade"], errors="ignore").copy()
    X["age_unknown"] = (X["age"] == 995).astype(int)            # sentinel found in Task 1
    X["age"] = X["age"].where(X["age"] != 995, np.nan)
    sup = [c for c in X.columns if c.startswith("has_superstructure_")]
    X["n_superstructure"] = X[sup].sum(axis=1)
    X["area_per_floor"] = X["area_percentage"] / X["count_floors_pre_eq"]
    X["height_per_floor"] = X["height_percentage"] / X["count_floors_pre_eq"]
    for c in CAT:
        X[c] = X[c].astype("category")
    return X

X_all = base_features(df)
y_all = df["damage_grade"].to_numpy()
X_tr, X_ho, y_tr, y_ho = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all,
                                          random_state=SEED)
X_tr, X_ho = X_tr.reset_index(drop=True), X_ho.reset_index(drop=True)
print("train (for CV):", X_tr.shape, " hold-out:", X_ho.shape)
print("class share train:", np.round(np.bincount(y_tr)[1:] / len(y_tr), 3),
      " hold-out:", np.round(np.bincount(y_ho)[1:] / len(y_ho), 3))

# %% [markdown]
# ### Fold-safe geographic encoding
# For each geo level we add (a) a **frequency** feature (how many buildings are in the region —
# unsupervised, no leakage) and (b) a **multiclass target encoding** (smoothed share of each
# damage grade in the region). Encoders are fit on the training part of each split only;
# `TargetEncoder.fit_transform` additionally cross-fits within that training part, so a
# building's own label never leaks into its own encoding.

# %%
def add_geo_encodings(X_fit, y_fit, X_apply_list):
    """Return (X_fit_enc, [X_apply_enc, ...]) with frequency + target encodings for geo levels."""
    te = TargetEncoder(target_type="multiclass", smooth="auto", cv=5, random_state=SEED)
    geo_fit = X_fit[GEO].astype(str)
    te_fit = te.fit_transform(geo_fit, y_fit)
    names = te.get_feature_names_out()
    out_fit = X_fit.copy()
    out_fit[names] = te_fit
    out_apply = []
    for Xa in X_apply_list:
        Xa = Xa.copy()
        Xa[names] = te.transform(Xa[GEO].astype(str))
        out_apply.append(Xa)
    for g in GEO:  # frequency encodings learned from the fitting data
        counts = X_fit[g].value_counts()
        out_fit[f"{g}_count"] = X_fit[g].map(counts).astype(float)
        for Xa in out_apply:
            Xa[f"{g}_count"] = Xa[g].map(counts).fillna(0).astype(float)
    return out_fit, out_apply

# %% [markdown]
# ### Cross-validation harness

# %%
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(X_tr, y_tr))
results = {}
oof_store = {}

def score(y_true, y_pred):
    return {"micro_f1": f1_score(y_true, y_pred, average="micro"),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}

def run_cv(name, fit_predict_proba, needs_geo_enc=True):
    """fit_predict_proba(X_fit, y_fit, X_val) -> class probabilities (n, 3) for grades 1..3."""
    t0 = time.time()
    oof = np.zeros((len(X_tr), 3))
    fold_scores = []
    for k, (i_fit, i_val) in enumerate(FOLDS):
        Xf, Xv = X_tr.iloc[i_fit], X_tr.iloc[i_val]
        if needs_geo_enc:
            Xf, (Xv,) = add_geo_encodings(Xf, y_tr[i_fit], [Xv])
        oof[i_val] = fit_predict_proba(Xf, y_tr[i_fit], Xv)
        fold_scores.append(score(y_tr[i_val], oof[i_val].argmax(1) + 1))
    fs = pd.DataFrame(fold_scores)
    results[name] = {"cv_micro_f1": fs.micro_f1.mean(), "cv_micro_f1_std": fs.micro_f1.std(),
                     "cv_macro_f1": fs.macro_f1.mean(), "minutes": (time.time() - t0) / 60}
    oof_store[name] = oof
    print(f"{name:32s} micro-F1 {fs.micro_f1.mean():.4f} ± {fs.micro_f1.std():.4f} | "
          f"macro-F1 {fs.macro_f1.mean():.4f} | {(time.time() - t0) / 60:.1f} min")
    return oof

# %% [markdown]
# ## 2. Baseline — always predict the majority class (grade 2)

# %%
def majority(Xf, yf, Xv):
    p = np.zeros((len(Xv), 3))
    p[:, np.bincount(yf).argmax() - 1] = 1
    return p
_ = run_cv("Baseline (majority class)", majority, needs_geo_enc=False)

# %% [markdown]
# ## 3. Multinomial logistic regression
# One-hot encoded categoricals + geo level 1, standardised numerics (log-transformed where
# skewed), and the fold-safe geo target/frequency encodings.

# %%
def logreg(Xf, yf, Xv):
    num = [c for c in Xf.columns if c not in CAT + GEO]
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    sc = StandardScaler()
    def prep(X, fit):
        Xn = X[num].copy()
        Xn["age"] = Xn["age"].fillna(Xn["age"].median() if fit else med_age)
        for c in ["area_percentage", "height_percentage", "area_per_floor"] + \
                 [f"{g}_count" for g in GEO]:
            Xn[c] = np.log1p(Xn[c])
        Xc = X[CAT + ["geo_level_1_id"]].astype(str)
        if fit:
            return np.hstack([sc.fit_transform(Xn), ohe.fit_transform(Xc)])
        return np.hstack([sc.transform(Xn), ohe.transform(Xc)])
    med_age = Xf["age"].median()
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(prep(Xf, True), yf)
    return model.predict_proba(prep(Xv, False))
_ = run_cv("Logistic regression", logreg)

# %% [markdown]
# ## 4. LightGBM classifier
# Native categorical handling for the 8 construction categoricals; geo levels as raw IDs plus
# the fold-safe encodings. A small comparison of three settings is run first (light tuning).

# %%
LGB_BASE = dict(objective="multiclass", num_class=3, n_jobs=N_JOBS, random_state=SEED,
                verbose=-1, subsample_freq=1)
LGB_GRID_FULL = {
    "LightGBM (shallow)": dict(n_estimators=800, learning_rate=0.05, num_leaves=31,
                               min_child_samples=40, subsample=0.8, colsample_bytree=0.7),
    "LightGBM (medium)":  dict(n_estimators=1200, learning_rate=0.03, num_leaves=127,
                               min_child_samples=30, subsample=0.8, colsample_bytree=0.5,
                               reg_lambda=1.0),
    "LightGBM (deep)":    dict(n_estimators=1500, learning_rate=0.02, num_leaves=255,
                               min_child_samples=20, subsample=0.8, colsample_bytree=0.4,
                               reg_lambda=3.0),
}

def make_lgb_fn(params):
    def fn(Xf, yf, Xv):
        m = lgb.LGBMClassifier(**LGB_BASE, **params)
        m.fit(Xf, yf - 1)
        return m.predict_proba(Xv)
    return fn

LGB_GRID = ({k: {**v, "n_estimators": 60} for k, v in LGB_GRID_FULL.items()} if SMOKE
            else LGB_GRID_FULL)
for name, params in LGB_GRID.items():
    _ = run_cv(name, make_lgb_fn(params))
best_lgb_name = max(LGB_GRID, key=lambda n: results[n]["cv_micro_f1"])
BEST_LGB = LGB_GRID[best_lgb_name]
print("Best LightGBM setting:", best_lgb_name)

# %% [markdown]
# ## 5. Ordinal approach — LightGBM regression + tuned thresholds
# Damage grade is ordered, so we also regress the grade as a number and cut it at two
# thresholds. The thresholds are tuned on the out-of-fold predictions only.

# %%
oof_reg = np.zeros(len(X_tr))
t0 = time.time()
for i_fit, i_val in FOLDS:
    Xf, (Xv,) = add_geo_encodings(X_tr.iloc[i_fit], y_tr[i_fit], [X_tr.iloc[i_val]])
    params = {k: v for k, v in BEST_LGB.items()}
    m = lgb.LGBMRegressor(objective="regression", n_jobs=N_JOBS, random_state=SEED, verbose=-1,
                          subsample_freq=1, **params)
    m.fit(Xf, y_tr[i_fit])
    oof_reg[i_val] = m.predict(Xv)

def cut(pred, t1, t2):
    return np.where(pred < t1, 1, np.where(pred < t2, 2, 3))

grid = np.arange(1.2, 2.9, 0.02)
best = max(((t1, t2) for t1 in grid for t2 in grid if t2 > t1 + 0.05),
           key=lambda t: (cut(oof_reg, *t) == y_tr).mean())
ORD_T = best
fold_sc = [score(y_tr[i_val], cut(oof_reg[i_val], *ORD_T)) for _, i_val in FOLDS]
fs = pd.DataFrame(fold_sc)
results["LightGBM ordinal regression"] = {"cv_micro_f1": fs.micro_f1.mean(),
                                          "cv_micro_f1_std": fs.micro_f1.std(),
                                          "cv_macro_f1": fs.macro_f1.mean(),
                                          "minutes": (time.time() - t0) / 60}
print(f"Thresholds: {ORD_T[0]:.2f}, {ORD_T[1]:.2f}  micro-F1 {fs.micro_f1.mean():.4f} "
      f"macro-F1 {fs.macro_f1.mean():.4f}  (thresholds tuned on OOF, so slightly optimistic)")

# %% [markdown]
# ## 6. CatBoost classifier
# CatBoost handles all categoricals, including the three geo IDs, with *ordered* target
# statistics, which avoid target leakage by construction — so no external encoding is needed.

# %%
CB_CATS = CAT + GEO
CB_PARAMS = dict(loss_function="MultiClass", iterations=1500, learning_rate=0.08, depth=8,
                 l2_leaf_reg=3, random_seed=SEED, thread_count=N_JOBS, verbose=0,
                 one_hot_max_size=10)
if SMOKE:
    CB_PARAMS["iterations"] = 50

def cb_prep(X):
    X = X.copy()
    for c in CB_CATS:
        X[c] = X[c].astype(str)
    return X

def catboost_fn(Xf, yf, Xv):
    m = CatBoostClassifier(**CB_PARAMS, cat_features=CB_CATS)
    m.fit(cb_prep(Xf), yf)
    return m.predict_proba(cb_prep(Xv))
_ = run_cv("CatBoost", catboost_fn, needs_geo_enc=False)

# %% [markdown]
# ## 7. Blend — average of LightGBM and CatBoost probabilities
# The two models encode geography differently, so their errors are partly independent. The
# blend weight is chosen on out-of-fold probabilities.

# %%
oof_l, oof_c = oof_store[best_lgb_name], oof_store["CatBoost"]
weights = np.round(np.arange(0, 1.01, 0.1), 1)
w_scores = {w: accuracy_score(y_tr, (w * oof_l + (1 - w) * oof_c).argmax(1) + 1) for w in weights}
W_LGB = max(w_scores, key=w_scores.get)
print("OOF micro-F1 by LightGBM weight:", {k: round(v, 4) for k, v in w_scores.items()})
blend = W_LGB * oof_l + (1 - W_LGB) * oof_c
fs = pd.DataFrame([score(y_tr[i], blend[i].argmax(1) + 1) for _, i in FOLDS])
results[f"Blend (LGB {W_LGB:.1f} / CatBoost {1 - W_LGB:.1f})"] = {
    "cv_micro_f1": fs.micro_f1.mean(), "cv_micro_f1_std": fs.micro_f1.std(),
    "cv_macro_f1": fs.macro_f1.mean(), "minutes": np.nan}

# %% [markdown]
# ## 8. Model comparison (5-fold CV on the 80% training part)

# %%
res = pd.DataFrame(results).T.sort_values("cv_micro_f1", ascending=False)
display(res.round(4))
res.round(4).to_csv(REPORTS / "cv_model_comparison.csv")

fig, ax = plt.subplots(figsize=(10, 4.5))
r = res.sort_values("cv_micro_f1")
ax.barh(r.index, r.cv_micro_f1, xerr=r.cv_micro_f1_std, color="#3B6EA8", label="micro-F1")
ax.scatter(r.cv_macro_f1, r.index, color="#C8553D", zorder=3, label="macro-F1")
ax.set(xlim=(0.2, 0.8), xlabel="5-fold CV score", title="Model comparison")
ax.legend(loc="lower right")
savefig("11_model_comparison")

# %% [markdown]
# ## 9. Final model — fit on the full 80% and evaluate once on the 20% hold-out
# The final model is the best CV approach (selected automatically from the table above;
# the blend if it wins).

# %%
best_name = res.index[0]
print("Selected:", best_name)

Xf_enc, (Xh_enc,) = add_geo_encodings(X_tr, y_tr, [X_ho])
lgb_final = lgb.LGBMClassifier(**LGB_BASE, **BEST_LGB).fit(Xf_enc, y_tr - 1)
p_lgb = lgb_final.predict_proba(Xh_enc)
cb_final = CatBoostClassifier(**CB_PARAMS, cat_features=CB_CATS).fit(cb_prep(X_tr), y_tr)
p_cb = cb_final.predict_proba(cb_prep(X_ho))

ho_preds = {
    best_lgb_name: p_lgb.argmax(1) + 1,
    "CatBoost": p_cb.argmax(1) + 1,
    f"Blend (LGB {W_LGB:.1f} / CatBoost {1 - W_LGB:.1f})":
        (W_LGB * p_lgb + (1 - W_LGB) * p_cb).argmax(1) + 1,
}
ho = pd.DataFrame({k: score(y_ho, v) for k, v in ho_preds.items()}).T
display(ho.round(4).rename(columns=lambda c: "holdout_" + c))
blend_name = [k for k in ho_preds if k.startswith("Blend")][0]
if best_name not in ho_preds:          # e.g. ordinal/logreg won CV: fall back to the blend
    print(f"{best_name} is not a probability model here; reporting the blend instead.")
    best_name = blend_name
final_pred = ho_preds[best_name]
print("Final model:", best_name)

# %%
print(classification_report(y_ho, final_pred, digits=3,
                            target_names=["grade 1 (low)", "grade 2 (medium)", "grade 3 (severe)"]))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, norm, title in [(axes[0], None, "counts"), (axes[1], "true", "row-normalised (recall)")]:
    ConfusionMatrixDisplay.from_predictions(y_ho, final_pred, normalize=norm, ax=ax, cmap="Blues",
                                            values_format=".2f" if norm else "d", colorbar=False)
    ax.set_title(f"Hold-out confusion matrix — {title}")
savefig("12_confusion_matrix")
pd.concat([res.round(4), ho.round(4).rename(columns=lambda c: "holdout_" + c)], axis=1) \
  .to_csv(REPORTS / "model_results.csv")

# %% [markdown]
# **Reading the confusion matrix.** Most errors are between *adjacent* grades (1↔2, 2↔3).
# Confusing grade 1 with grade 3 is rare: 65 grade-1 buildings (1.3%) were predicted as
# grade 3, and 109 grade-3 buildings (0.6%) as grade 1, together ≈1.4% of all errors. The model
# therefore respects the ordering of damage. Grade 2
# is predicted best; grade 1 has the lowest recall because it is the minority class and many
# low-damage buildings look like medium-damage ones on paper.

# %% [markdown]
# ### Optional: trading accuracy for better grade-1 detection
# If the goal is to *find* the least- or most-damaged buildings (e.g. for triage), class
# probabilities can be re-weighted. Below, the grade-1 and grade-3 probabilities are scaled
# up; this raises macro-F1 and grade-1 recall at a small cost in micro-F1.

# %%
p_final = (W_LGB * p_lgb + (1 - W_LGB) * p_cb) if best_name.startswith("Blend") else \
          (p_cb if best_name == "CatBoost" else p_lgb)
rows = []
for w1 in [1.0, 1.3, 1.6, 2.0]:
    pred = (p_final * np.array([w1, 1.0, 1.1 if w1 > 1 else 1.0])).argmax(1) + 1
    rows.append({"grade-1 weight": w1, **score(y_ho, pred),
                 "grade-1 recall": (pred[y_ho == 1] == 1).mean(),
                 "grade-3 recall": (pred[y_ho == 3] == 3).mean()})
display(pd.DataFrame(rows).round(4))

# %% [markdown]
# ## 10. What drives the predictions? Feature importance & SHAP (LightGBM)

# %%
imp = pd.Series(lgb_final.booster_.feature_importance("gain"), index=Xf_enc.columns)
imp = (imp / imp.sum()).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 8))
imp.head(25)[::-1].plot(kind="barh", ax=ax, color="#3B6EA8")
ax.set(xlabel="share of total gain", title="LightGBM feature importance (gain) — top 25")
savefig("13_feature_importance_gain")

# %%
sample = Xh_enc.sample(4000, random_state=SEED)
explainer = shap.TreeExplainer(lgb_final)
sv = explainer.shap_values(sample)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv     # (n, features, classes)
sv_g3 = sv[:, :, 2]                                             # contribution to grade 3
mean_abs = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=sample.columns).sort_values(ascending=False)
display(mean_abs.head(20).round(4).to_frame("mean |SHAP| (all classes)"))

plt.figure()
shap.summary_plot(sv_g3, sample, max_display=20, show=False)
plt.title("SHAP — push towards grade 3 (near-complete destruction)")
savefig("14_shap_grade3_summary")

# %% [markdown]
# **Interpretation (grade-3 SHAP).** Red points to the right mean "high feature value pushes
# the building towards destruction". The sub-region damage encodings (`geo_level_3/2`) dominate.
# Next come:
# - **ground floor type** and **foundation type**: the uncommon codes (grey, far left) pull
#   strongly away from grade 3;
# - **age**: older pushes towards destruction;
# - **mud-mortar stone**: a small push towards destruction;
# - **cement-mortar brick**: a strong push away from destruction;
# - **roof type**, **footprint area** (larger is safer) and **secondary use** (safer).
#
# In mean |SHAP| over all classes, `age` ranks 3rd overall. The key asymmetry is shown in the
# table below: once location is known, the *protective* construction types have large effects
# (foundation `i` −1.03, ground floor `v` −0.81, roof `x` −0.56, cement brick −0.54,
# engineered RC −0.36). The common vulnerable defaults add only a little (mud-mortar stone
# +0.06, foundation `r` +0.07), because they are the norm almost everywhere. This matches the
# Task 1 findings.

# %%
def shap_effect(col, value):
    mask = sample[col] == value
    return pd.Series({"n": int(mask.sum()),
                      "mean SHAP → grade 3 (when present)": sv_g3[mask.values, sample.columns.get_loc(col)].mean(),
                      "mean SHAP → grade 1 (when present)": sv[mask.values, sample.columns.get_loc(col), 0].mean()})

effects = pd.DataFrame({
    "mud_mortar_stone = 1": shap_effect("has_superstructure_mud_mortar_stone", 1),
    "cement_mortar_brick = 1": shap_effect("has_superstructure_cement_mortar_brick", 1),
    "rc_engineered = 1": shap_effect("has_superstructure_rc_engineered", 1),
    "rc_non_engineered = 1": shap_effect("has_superstructure_rc_non_engineered", 1),
    "foundation_type = r": shap_effect("foundation_type", "r"),
    "foundation_type = i": shap_effect("foundation_type", "i"),
    "roof_type = x": shap_effect("roof_type", "x"),
    "ground_floor_type = v": shap_effect("ground_floor_type", "v"),
}).T
display(effects.round(3))

# %% [markdown]
# ## 11. Save the deployable model
# The final pipeline is refit on **all 260,601 labelled buildings** (the hold-out has done its
# job) and saved together with everything needed to predict on new data.

# %%
X_full_enc, _ = add_geo_encodings(X_all, y_all, [])
# The final geo encoder must be fit on all data for inference on new buildings:
te_full = TargetEncoder(target_type="multiclass", smooth="auto", cv=5, random_state=SEED) \
    .fit(X_all[GEO].astype(str), y_all)
geo_counts = {g: X_all[g].value_counts() for g in GEO}
lgb_full = lgb.LGBMClassifier(**LGB_BASE, **BEST_LGB).fit(X_full_enc, y_all - 1)
cb_full = CatBoostClassifier(**CB_PARAMS, cat_features=CB_CATS).fit(cb_prep(X_all), y_all)

bundle = {"lgb": lgb_full, "catboost": cb_full, "w_lgb": W_LGB, "selected": best_name,
          "geo_target_encoder": te_full, "geo_counts": geo_counts,
          "lgb_feature_order": list(X_full_enc.columns), "cat_levels": {c: list(X_all[c].cat.categories) for c in CAT},
          "geo_cols": GEO, "cat_cols": CAT, "cb_cat_features": CB_CATS}
joblib.dump(bundle, MODELS / "damage_grade_model.joblib", compress=3)
print("Saved:", MODELS / "damage_grade_model.joblib")

# %% [markdown]
# **Using the saved model** (see `src/predict.py`):
# ```
# .venv\Scripts\python src\predict.py Data\train_values.csv predictions.csv
# ```
# The script applies the same row-wise features, the stored geo encoder/counts and the selected
# model, and writes `building_id,damage_grade` — the DrivenData submission format.

# %% [markdown]
# ## 12. Summary
#
# | Model | CV micro-F1 | CV macro-F1 | Hold-out micro-F1 | Hold-out macro-F1 |
# |---|---|---|---|---|
# | Majority-class baseline | 0.569 | 0.242 | | |
# | Logistic regression | 0.735 | 0.673 | | |
# | LightGBM (deep — best of 3) | 0.750 | 0.701 | 0.755 | 0.708 |
# | LightGBM ordinal + thresholds | 0.749 | 0.698 | | |
# | CatBoost | 0.747 | 0.697 | 0.752 | 0.704 |
# | **Blend LGB 0.8 / CatBoost 0.2 (final)** | **0.751** | **0.702** | **0.755** | **0.708** |
#
# - All gradient-boosting variants are within ≈0.003 of each other. The blend wins in CV by a
#   margin smaller than one fold standard deviation. On the hold-out set it changes ≈1% of
#   LightGBM's predictions with no net gain, so **LightGBM alone is an equally good, simpler
#   choice**.
# - The model scores **micro-F1 0.755 against 0.569 for the baseline**. CV and hold-out agree
#   closely, which indicates no overfitting or leakage.
# - Per-class hold-out recall: grade 1 = 0.56, grade 2 = 0.85, grade 3 = 0.65. Errors are almost
#   always between adjacent grades. Up-weighting grade 1 by 1.3 raises its recall to 0.62 at a
#   cost of 0.0002 micro-F1.
# - **Main drivers (SHAP).** First, geography (sub-region damage encodings). Then age,
#   mud-mortar stone, foundation type, ground and upper floor types, roof type and footprint
#   area. Cement-mortar brick, engineered RC, foundation `i`, roof `x` and ground floor `v` all
#   push predictions strongly away from grade 3 and towards grade 1.
