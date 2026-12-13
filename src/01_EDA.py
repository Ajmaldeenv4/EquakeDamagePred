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
# # Task 1 — Data Analysis Report: 2015 Gorkha (Nepal) Earthquake Building Damage
#
# **Goal.** Understand which building characteristics and locations are associated with the
# level of damage (`damage_grade`: 1 = low, 2 = medium, 3 = near-complete destruction).
#
# **Data.** `train_values.csv` (260,601 buildings × 39 columns) and `train_labels.csv`
# (`building_id`, `damage_grade`), collected by Kathmandu Living Labs and the Central Bureau of
# Statistics of Nepal. Categorical values are obfuscated letters (e.g. foundation type `r`),
# so the analysis describes them by code.
#
# **Contents**
# 1. Data loading & quality checks
# 2. Target distribution
# 3. Numeric features
# 4. Categorical features vs. damage
# 5. Superstructure materials vs. damage
# 6. Secondary use & ownership
# 7. Geography
# 8. Correlation & feature association ranking
# 9. Key findings

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA = ROOT / "Data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
GRADE_COLORS = {1: "#4C9F70", 2: "#E3A33B", 3: "#C8553D"}
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 1. Data loading & quality checks

# %%
values = pd.read_csv(DATA / "train_values.csv")
labels = pd.read_csv(DATA / "train_labels.csv")
df = values.merge(labels, on="building_id", validate="one_to_one")
print("values:", values.shape, " labels:", labels.shape, " merged:", df.shape)
df.head()

# %%
geo_cols = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
num_cols = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families"]
cat_cols = ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
            "other_floor_type", "position", "plan_configuration", "legal_ownership_status"]
super_cols = [c for c in df.columns if c.startswith("has_superstructure_")]
use_cols = [c for c in df.columns if c.startswith("has_secondary_use")]
assert len(geo_cols + num_cols + cat_cols + super_cols + use_cols) == df.shape[1] - 2

quality = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_missing": df.isna().sum(),
    "n_unique": df.nunique(),
})
print("Total missing values:", int(df.isna().sum().sum()))
print("Duplicate building_id:", int(df.building_id.duplicated().sum()))
print("Fully duplicated feature rows (excluding id):",
      int(df.drop(columns=["building_id"]).duplicated().sum()))
quality.T

# %% [markdown]
# **Observations.** No missing values and no duplicated building IDs. Some buildings share an
# identical feature profile (expected for 38 mostly coarse features over 260k rows). All
# categoricals are stored as single-letter codes.

# %% [markdown]
# ### Data anomaly: the `age = 995` placeholder

# %%
age_counts = df["age"].value_counts().sort_index()
print("Largest age values:\n", age_counts.tail(6))
n995 = int((df.age == 995).sum())
print(f"\nBuildings with age = 995: {n995} ({n995 / len(df):.2%}); next highest real age = "
      f"{df.loc[df.age < 995, 'age'].max()}")
print("Damage mix for age = 995:\n", df.loc[df.age == 995, "damage_grade"].value_counts(normalize=True).sort_index().round(3))

# %% [markdown]
# 995 years is implausible next to a maximum real age of 200 and a gap of 795 years: it is
# almost certainly a sentinel for "very old / unknown" (likely heritage buildings). It is
# treated as a separate group in the analysis and flagged in modeling (`age_unknown`).

# %%
df["age_clean"] = df["age"].where(df["age"] != 995)

# %% [markdown]
# ## 2. Target distribution

# %%
tgt = df["damage_grade"].value_counts().sort_index()
tgt_pct = (tgt / tgt.sum() * 100).round(1)
display(pd.DataFrame({"count": tgt, "percent": tgt_pct}))

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(tgt.index.astype(str), tgt.values, color=[GRADE_COLORS[g] for g in tgt.index])
for b, p in zip(bars, tgt_pct):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{p}%", ha="center", va="bottom")
ax.set(xlabel="damage_grade", ylabel="buildings", title="Damage grade distribution")
savefig("01_target_distribution")

# %% [markdown]
# **Observation.** The target is imbalanced: grade 2 dominates (≈57%), grade 3 is ≈33% and
# grade 1 only ≈10%. **≈90% of surveyed buildings suffered medium or severe damage.** For
# modeling this means accuracy alone hides poor performance on grade 1, so macro-F1 and a
# confusion matrix are reported as well.

# %% [markdown]
# ## 3. Numeric features

# %%
display(df[num_cols + ["age_clean"]].describe(percentiles=[.01, .25, .5, .75, .99]).T.round(2))

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
plot_specs = [("count_floors_pre_eq", 1), ("age_clean", 5), ("area_percentage", 1),
              ("height_percentage", 1), ("count_families", 1)]
for ax, (col, bw) in zip(axes.flat, plot_specs):
    s = df[col].dropna()
    upper = s.quantile(0.995)
    sns.histplot(s[s <= upper], binwidth=bw, ax=ax, color="#3B6EA8")
    ax.set_title(f"{col} (≤ 99.5th pct = {upper:g})")
axes.flat[-1].axis("off")
savefig("02_numeric_distributions")

# %% [markdown]
# **Observations.**
# - Most buildings are **2–3 storeys** (median 2) and **young** (median ≈15 years; real ages
#   come in 5-year steps, suggesting surveyors rounded).
# - `area_percentage` and `height_percentage` are normalised and strongly right-skewed with
#   long tails (max 100 and 32) — a few unusually large buildings.
# - Most buildings house **one family**; a minority (≈8%) report zero families.

# %% [markdown]
# ### Numeric features vs. damage

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, col in zip(axes, ["count_floors_pre_eq", "age_clean", "area_percentage", "height_percentage"]):
    s = df[[col, "damage_grade"]].dropna()
    s = s[s[col] <= s[col].quantile(0.99)]
    s["damage_grade"] = s["damage_grade"].astype(str)
    sns.boxplot(data=s, x="damage_grade", y=col, hue="damage_grade", legend=False, ax=ax,
                palette={str(k): v for k, v in GRADE_COLORS.items()}, showfliers=False,
                order=["1", "2", "3"])
    ax.set_title(col)
savefig("03_numeric_vs_damage_box")

# %%
def grade_profile(frame, col, min_n=200):
    """Share of each damage grade, mean grade and count per level of `col`."""
    ct = pd.crosstab(frame[col], frame["damage_grade"], normalize="index").mul(100)
    ct.columns = [f"% grade {c}" for c in ct.columns]
    ct["mean grade"] = frame.groupby(col)["damage_grade"].mean()
    ct["n"] = frame[col].value_counts()
    return ct[ct["n"] >= min_n].round(2)

df["age_band"] = pd.cut(df["age_clean"], [-1, 5, 10, 20, 30, 50, 100, 200],
                         labels=["0-5", "6-10", "11-20", "21-30", "31-50", "51-100", "101-200"])
df["age_band"] = df["age_band"].cat.add_categories("995 (unknown)")
df.loc[df.age == 995, "age_band"] = "995 (unknown)"

print("Damage by number of floors")
display(grade_profile(df, "count_floors_pre_eq", min_n=100))
print("Damage by age band")
display(grade_profile(df, "age_band", min_n=1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, col in zip(axes, ["count_floors_pre_eq", "age_band"]):
    ct = pd.crosstab(df[col], df["damage_grade"], normalize="index")
    ct = ct[df[col].value_counts().reindex(ct.index) >= 100]
    ct.plot(kind="bar", stacked=True, ax=ax, color=[GRADE_COLORS[g] for g in ct.columns], width=0.8)
    ax.set(ylabel="share of buildings", title=f"Damage mix by {col}")
    ax.legend(title="grade", bbox_to_anchor=(1, 1))
    ax.tick_params(axis="x", rotation=0)
savefig("04_floors_age_damage_mix")

# %% [markdown]
# **Observations.**
# - **Damage rises from 1 to 3 floors, then falls**: grade-3 share is 26% for 1 floor, 32% for
#   2 and peaks at **44% for 3-storey buildings**; 1-storey buildings have the most grade 1
#   (22%). Buildings with 4+ floors are *less* damaged (≈23–25% grade 3) because they are much
#   more often cement-brick/RC (38% vs 11% for ≤3 floors). Within pure mud-mortar stone masonry
#   the 3-storey peak remains (48.5% grade 3, against 35% at 2 storeys and 40% at 1).
#   **Three-storey load-bearing masonry is the riskiest height.**
# - **Damage rises with age**: grade-1 share falls steadily from 21% (0–5 yrs) to 1.5%
#   (51–100 yrs), and grade-3 share rises from 25% to ≈38–39% after 30 years — older stock
#   reflects older practices and deterioration. `age = 995` buildings behave like ~10-year-old
#   stock, not like heritage buildings, which supports treating it as "unknown".
# - **Larger footprint is mildly protective**: mean `area_percentage` is 9.7 for grade 1 vs 7.5
#   for grade 3 (larger buildings are more often engineered).

# %% [markdown]
# ## 4. Categorical (construction) features vs. damage

# %%
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, col in zip(axes.flat, cat_cols):
    prof = grade_profile(df, col, min_n=1)
    ct = pd.crosstab(df[col], df["damage_grade"], normalize="index").loc[prof.index]
    ct.plot(kind="bar", stacked=True, ax=ax, color=[GRADE_COLORS[g] for g in ct.columns],
            legend=False, width=0.8)
    for i, n in enumerate(prof["n"]):
        ax.text(i, 1.01, f"{n/1000:.0f}k" if n >= 1000 else str(int(n)), ha="center", fontsize=8)
    ax.set_title(col, pad=14)
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=GRADE_COLORS[g]) for g in (1, 2, 3)]
fig.legend(handles, ["grade 1", "grade 2", "grade 3"], loc="upper center", ncol=3)
plt.subplots_adjust(top=0.9)
savefig("05_categorical_damage_mix")

# %%
for col in cat_cols:
    print(f"\n=== {col} ===")
    display(grade_profile(df, col, min_n=1).sort_values("mean grade"))

# %% [markdown]
# **Observations** (codes are obfuscated, so they are named by letter):
# - **`foundation_type`** is the most discriminating construction feature: type `r` (≈84% of
#   buildings) has 37.9% grade 3 and only 4.9% grade 1, whereas type `i` has just 2.1% grade 3
#   and 56.8% grade 1; `w` and `u` are also far safer (10–14% grade 3). This pattern is
#   consistent with `r` being a weak (mud/stone) foundation and `i` a reinforced/engineered one.
# - **`roof_type` `x`** (4.5% grade 3), **`ground_floor_type` `v`** (5.3%) and
#   **`other_floor_type` `s`** (5.8%) are the low-damage codes — these co-occur with RC /
#   engineered construction (likely rigid concrete slabs). The common codes (`roof n/q`,
#   `ground f`, `other q/x`) all sit around 34–38% grade 3.
# - `land_surface_condition` shows almost no difference (mean grade 2.23–2.29). `position` `t`
#   (likely attached on several sides) is somewhat worse (39% grade 3 vs 33% for `s`).
# - `plan_configuration` is ≈96% code `d`; the rare configurations are mostly less damaged,
#   except `q` (41% grade 3).
# - `legal_ownership_status` `a` is less damaged (17% grade 3) and `w` more (46%), but both are
#   small groups (≈2% each); `v` covers 96% of buildings.

# %% [markdown]
# ## 5. Superstructure materials vs. damage

# %%
rows = []
for col in super_cols:
    m = df[col] == 1
    rows.append({
        "material": col.replace("has_superstructure_", ""),
        "share of buildings %": m.mean() * 100,
        "mean grade (with)": df.loc[m, "damage_grade"].mean(),
        "mean grade (without)": df.loc[~m, "damage_grade"].mean(),
        "% grade 3 (with)": (df.loc[m, "damage_grade"] == 3).mean() * 100,
        "% grade 1 (with)": (df.loc[m, "damage_grade"] == 1).mean() * 100,
    })
mat = pd.DataFrame(rows).set_index("material").sort_values("mean grade (with)", ascending=False).round(2)
display(mat)

fig, ax = plt.subplots(figsize=(10, 5))
mat["% grade 3 (with)"].plot(kind="barh", ax=ax, color="#C8553D", label="% grade 3")
ax.axvline((df.damage_grade == 3).mean() * 100, ls="--", color="k", label="overall % grade 3")
ax.invert_yaxis()
ax.set(xlabel="% of buildings with near-complete destruction (grade 3)",
       title="Severe damage rate by superstructure material")
ax.legend()
savefig("06_superstructure_grade3")

# %%
n_mat = df[super_cols].sum(axis=1)
print("Number of superstructure materials per building:")
display(grade_profile(df.assign(n_materials=n_mat), "n_materials", min_n=100))

# %% [markdown]
# **Observations.**
# - **Mud-mortar stone is used by ≈76% of buildings** and is the dominant vulnerable
#   typology (38.2% grade 3, only 4.4% grade 1). Stone (flag) is the worst material
#   (47.3% grade 3); adobe/mud (37.3%) is also above the 33.5% average.
# - **Engineered reinforced concrete** is by far the safest: 1.8% grade 3 and 64% grade 1.
#   **Cement-mortar brick** (5.6% grade 3), **non-engineered RC** (12.7%) and
#   **cement-mortar stone** (14.2%) are also much better than mud-based masonry.
# - **The binder matters as much as the unit**: brick goes from 30.6% grade 3 with mud mortar
#   to 5.6% with cement mortar; stone from 38.2% to 14.2%.
# - Timber and bamboo (often light secondary elements) are moderately better than average.

# %% [markdown]
# ## 6. Secondary use, families & ownership

# %%
rows = []
for col in use_cols:
    m = df[col] == 1
    rows.append({"use": col.replace("has_secondary_use_", "").replace("has_secondary_use", "any"),
                 "n buildings": int(m.sum()),
                 "mean grade (with)": df.loc[m, "damage_grade"].mean(),
                 "% grade 3 (with)": (df.loc[m, "damage_grade"] == 3).mean() * 100})
display(pd.DataFrame(rows).set_index("use").sort_values("n buildings", ascending=False).round(2))
display(grade_profile(df, "count_families", min_n=100))

# %% [markdown]
# **Observations.** ≈11% of buildings have a secondary use, mostly agriculture (6.4%) and
# hotel (3.4%). Buildings used as rentals (8.7% grade 3), institutions (6.9%) or hotels
# (17.0%) are much less damaged — these are often better-built, commercial/urban structures —
# while agricultural use tracks the overall average. Buildings with zero families (≈8%,
# likely non-residential) are slightly less damaged; otherwise family count has little
# relationship with damage. These features are weak predictors on their own.

# %% [markdown]
# ## 7. Geography

# %%
print("Distinct regions:", {c: df[c].nunique() for c in geo_cols})
geo1 = grade_profile(df, "geo_level_1_id", min_n=1).sort_values("mean grade", ascending=False)
display(geo1)

# %%
fig, ax = plt.subplots(figsize=(14, 5))
ct = pd.crosstab(df["geo_level_1_id"], df["damage_grade"], normalize="index").loc[geo1.index]
ct.plot(kind="bar", stacked=True, ax=ax, color=[GRADE_COLORS[g] for g in ct.columns], width=0.85)
ax.set(xlabel="geo_level_1_id (sorted by mean damage)", ylabel="share",
       title="Damage mix by top-level region")
ax.legend(title="grade", bbox_to_anchor=(1, 1))
ax.tick_params(axis="x", rotation=0)
savefig("07_geo1_damage_mix")

# %%
g2 = df.groupby("geo_level_2_id")["damage_grade"].agg(["mean", "size"])
g3 = df.groupby("geo_level_3_id")["damage_grade"].agg(["mean", "size"])
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(g2.loc[g2["size"] >= 30, "mean"], bins=40, ax=axes[0], color="#3B6EA8")
axes[0].set_title("Mean damage of geo_level_2 regions (n ≥ 30)")
sns.histplot(g3.loc[g3["size"] >= 30, "mean"], bins=40, ax=axes[1], color="#3B6EA8")
axes[1].set_title("Mean damage of geo_level_3 regions (n ≥ 30)")
savefig("08_geo_region_mean_spread")
print("geo_level_3: regions with < 10 buildings:", int((g3["size"] < 10).sum()), "of", len(g3))

# %% [markdown]
# **Observations.**
# - Location is a very strong signal: top-level region 17 had **81% of buildings nearly
#   destroyed** (and 18: 73%, 21: 59%, 8: 52%), while region 26 had only 8.6% grade 3 and
#   35.5% grade 1. Regions 17, 8, 21 and 27 alone hold ≈26% of all buildings. This reflects **distance to the epicentre / ground-shaking
#   intensity and local soil**, combined with regional building practices.
# - Finer regions (levels 2 and 3) spread mean damage across the whole 1–3 range, so they
#   carry information beyond level 1. However, level 3 has ~11k regions, many with very few
#   buildings — they need careful (leak-free, smoothed) encoding in the model.

# %% [markdown]
# ## 8. Correlation & association with damage

# %%
num_for_corr = ["count_floors_pre_eq", "age_clean", "area_percentage", "height_percentage",
                "count_families"] + super_cols + ["has_secondary_use", "damage_grade"]
corr = df[num_for_corr].corr(method="spearman")
corr.index = corr.columns = [c.replace("has_superstructure_", "ss_") for c in corr.columns]
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Spearman correlation (numeric & binary features, incl. damage_grade)")
savefig("09_correlation_heatmap")

# %%
print("Highly correlated feature pairs (|rho| > 0.5):")
c = corr.drop(index="damage_grade", columns="damage_grade")
pairs = c.where(np.triu(np.ones(c.shape, bool), 1)).stack()
display(pairs[pairs.abs() > 0.5].sort_values(key=abs, ascending=False).round(3).to_frame("rho"))

# %%
from scipy.stats import chi2_contingency

def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

assoc_cols = geo_cols + cat_cols + super_cols + use_cols + ["count_floors_pre_eq", "age_band",
                                                          "count_families"]
assoc = pd.Series({c: cramers_v(df[c], df["damage_grade"]) for c in assoc_cols})
assoc = assoc.sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 10))
assoc.plot(kind="barh", ax=ax, color="#3B6EA8")
ax.invert_yaxis()
ax.set(xlabel="Cramér's V with damage_grade", title="Association of each feature with damage")
savefig("10_cramers_v_ranking")
display(assoc.head(15).round(3).to_frame("Cramér's V"))

# %% [markdown]
# **Note on geo levels.** Cramér's V is inflated for features with thousands of levels
# (geo_level_2/3), so their values are upper bounds; the model in Task 2 tests their real
# predictive value with leak-free cross-validation.
#
# **Observations.**
# - Only one feature pair exceeds |ρ| = 0.5: `height_percentage` and `count_floors_pre_eq`
#   (ρ = 0.76) — they describe the same thing. Mud-mortar stone is moderately negatively
#   correlated with cement-mortar brick (ρ ≈ −0.47) and RC (≈ −0.22), since they substitute
#   for each other. Multicollinearity is therefore low.
# - Beyond geography, the strongest construction-related associations with damage are
#   **foundation type, mud-mortar stone superstructure, ground/other floor type, roof type,
#   cement-mortar brick and RC (engineered/non-engineered)**.

# %% [markdown]
# ## 9. Key findings (input to Tasks 2 & 3)
#
# 1. **Damage was widespread**: ~90% of surveyed buildings had medium (57%) or severe (33%)
#    damage; only ~10% escaped with low damage. Classes are imbalanced.
# 2. **Location dominates**: grade-3 share ranges from 8.6% (region 26) to 81% (region 17),
#    and finer regions add further signal — ground shaking and local site conditions matter.
# 3. **Material is the key controllable factor**: mud-mortar stone (76% of stock, 38% grade 3)
#    and stone/adobe suffer most; engineered RC (1.8% grade 3) and cement-mortar brick (5.6%)
#    least. Mortar type (mud vs cement) cuts severe damage by 2.7–5.5×.
# 4. **Foundation, floor and roof types** matter strongly: foundation `r` (84% of stock) is the
#    most vulnerable; foundation `i`/`w`, ground floor `v`, other floor `s` and roof `x` are
#    associated with low damage.
# 5. **Older buildings and 3-storey masonry are most vulnerable**; 4+ storey buildings are
#    safer only because they are mostly RC/cement-brick; larger footprints are mildly protective.
# 6. **Data quality**: no missing values or duplicate IDs; 12,319 rows share an identical
#    feature profile with another; `age = 995` is a sentinel (0.53% of rows) handled as
#    "unknown"; floors and height are redundant; geo_level_3 has 11,595 regions, 4,525 of
#    them with fewer than 10 buildings.
