"""Predict damage_grade for buildings with the saved model.

Usage:  python src/predict.py <values.csv> <output.csv>
<values.csv> has the same columns as Data/train_values.csv. Output: building_id,damage_grade
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def prepare(frame, b):
    X = frame.drop(columns=["building_id", "damage_grade"], errors="ignore").copy()
    X["age_unknown"] = (X["age"] == 995).astype(int)
    X["age"] = X["age"].where(X["age"] != 995, np.nan)
    sup = [c for c in X.columns if c.startswith("has_superstructure_")]
    X["n_superstructure"] = X[sup].sum(axis=1)
    X["area_per_floor"] = X["area_percentage"] / X["count_floors_pre_eq"]
    X["height_per_floor"] = X["height_percentage"] / X["count_floors_pre_eq"]
    for c in b["cat_cols"]:
        X[c] = pd.Categorical(X[c], categories=b["cat_levels"][c])
    return X


def predict(values: pd.DataFrame) -> np.ndarray:
    b = joblib.load(ROOT / "models" / "damage_grade_model.joblib")
    X = prepare(values, b)
    # LightGBM view: add geo encodings learned from the full training data
    Xl = X.copy()
    te = b["geo_target_encoder"]
    Xl[list(te.get_feature_names_out())] = te.transform(X[b["geo_cols"]].astype(str))
    for g in b["geo_cols"]:
        Xl[f"{g}_count"] = X[g].map(b["geo_counts"][g]).fillna(0).astype(float)
    p_lgb = b["lgb"].predict_proba(Xl[b["lgb_feature_order"]])
    # CatBoost view: categoricals as strings
    Xc = X.copy()
    for c in b["cb_cat_features"]:
        Xc[c] = Xc[c].astype(str)
    p_cb = b["catboost"].predict_proba(Xc)
    sel = b["selected"]
    if sel.startswith("Blend"):
        p = b["w_lgb"] * p_lgb + (1 - b["w_lgb"]) * p_cb
    elif sel == "CatBoost":
        p = p_cb
    else:
        p = p_lgb
    return p.argmax(1) + 1


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    vals = pd.read_csv(src)
    out = pd.DataFrame({"building_id": vals["building_id"], "damage_grade": predict(vals)})
    out.to_csv(dst, index=False)
    print(f"Wrote {len(out)} predictions to {dst}")
    print(out["damage_grade"].value_counts(normalize=True).sort_index().round(3))
