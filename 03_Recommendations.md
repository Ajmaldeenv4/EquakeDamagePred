# Task 3 — Recommendations to Seismologists: Reducing Building Damage from Earthquakes

*Evidence base: 260,601 buildings surveyed after the 2015 Gorkha (Nepal) earthquake —
see the data analysis report (`reports/01_EDA.html`) and the predictive model
(`reports/02_Modeling.html`).*

## Framing

An earthquake itself cannot be prevented: the fault ruptures whatever we do. What *can* be
prevented is an earthquake **turning into a disaster** in which most buildings are badly damaged.
In Gorkha, **90% of surveyed buildings suffered medium (57%) or near-complete (33%) damage.**
That damage depends on two things:

1. **Hazard** — how strongly the ground shook at a site. Seismologists own this side.
2. **Vulnerability** — how well a building resists that shaking. The data shows this is
   largely controllable through materials, foundations, floors/roofs and height.

The recommendations below are aimed at seismologists and the engineers, planners and
authorities they advise. Each one is tied to a specific finding in the data.

> **Caveat.** The data is observational, so these are associations rather than proven
> causes. Building type is partly confounded with location (for example, urban areas have
> more concrete buildings). The model's SHAP analysis estimates each feature's effect
> *with location held in the model*. Every construction effect keeps the same direction, but
> the sizes differ. The *protective* features stay strongly protective even after location
> is accounted for. Their SHAP pushes away from grade 3 are:
>
> - foundation `i`: −1.03
> - ground floor `v`: −0.81
> - roof `x`: −0.56
> - cement-mortar brick: −0.54
> - engineered RC: −0.36
>
> The *vulnerable* defaults (mud-mortar stone +0.06, foundation `r` +0.07) add only a little
> extra risk once location is known, because they are the norm almost everywhere. The safest
> reading is therefore: **upgrading to the better construction types is what lowers
> damage.** Categorical codes in the data are obfuscated, so the
> recommendations name them by code (e.g. foundation `r`).

---

## 1. Map hazard at a finer scale and prioritise by region

**Finding.** Location was the strongest predictor of damage in both the analysis and the
model. The share of near-destroyed buildings ranged from **8.6% (region 26) to 81% (region 17)**;
regions 18 (73%), 21 (59%), 8 (52%) and 27 (48%) were also severely hit. Sub-regions
(`geo_level_2`/`geo_level_3`) add a lot of further signal: the regional damage encodings are
the model's top features.

**Recommendations**
- **Produce seismic microzonation maps** (site amplification, soil type, slope, liquefaction
  potential) for the worst-hit districts. Local site effects explain why neighbouring
  sub-regions with similar buildings fared very differently.
- **Calibrate ground-motion and hazard models against these observations.** Damage per
  sub-region is a dense, region-wide "intensity map" that can be used to validate shake maps
  and fragility curves for Nepali building types.
- **Target retrofit and enforcement in high-intensity zones first.** Combine the hazard map
  with the model's per-building risk score to choose where scarce resources go.

## 2. Phase out mud-bonded masonry; mortar is the cheapest lever

**Finding.** **Mud-mortar stone is used in 76% of buildings**, and 38% of them were nearly
destroyed. Plain stone (47%) and adobe/mud (37%) were also worse than average. Engineered RC
had only **1.8%** near-destruction, and cement-mortar brick 5.6%. For the *same* unit
material, switching mud mortar for cement mortar cut severe damage from **30.6% → 5.6%
(brick)** and **38.2% → 14.2% (stone)**. In the model, mud-mortar stone is the top
superstructure material by SHAP importance, ranking just behind location and age.
Cement-mortar brick and engineered RC push predictions strongly away from grade 3, even
with location held in the model.

**Recommendations**
- In building codes for seismic zones, **stop permitting load-bearing mud-mortar masonry for
  new buildings** and require cement (or cement-lime) mortar.
- **Retrofit the existing mud-mortar stone stock**, which is the bulk of the risk. Proven
  low-cost measures are horizontal seismic bands (plinth, lintel and roof level),
  through-stones and corner stitching, and splint-and-bandage or ferrocement jacketing.
- Encourage **engineered RC or confined masonry** for public and multi-family buildings.
  Non-engineered RC (12.7% severe) is much better than mud masonry but clearly worse than
  engineered RC, so **engineering supervision matters**.

## 3. Strengthen foundations and floor/roof diaphragms

**Finding.** Foundation type `r` (84% of buildings) had **37.9% near-destruction**, compared
with **2.1% for foundation `i`** and about 10–14% for `w`/`u`. Roof `x`, ground floor `v` and
upper floor `s` each had only about 5% severe damage, against 34–38% for the common types.
These are typical of rigid concrete slabs that tie walls together. They are also among the
model's most important construction features.

**Recommendations**
- Require **proper foundations with a reinforced plinth band** instead of the weak, most
  common foundation type (`r`).
- Promote **rigid, well-connected floors and roofs** (slabs, or timber floors properly
  anchored to the walls) so that walls act together rather than falling outwards. Heavy,
  poorly tied roofs on masonry should be lightened or tied in.

## 4. Limit the height of load-bearing masonry

**Finding.** Severe damage rose from **26% (1 storey) to 32% (2) to 44% (3 storeys)**.
The peak at 3 storeys is not just a materials mix-up: it holds *within* pure mud-mortar stone
masonry, where severe damage is **48.5% at 3 storeys**, against 35% at 2 and 40% at 1.
Buildings with 4 or more storeys were *less* damaged overall (about 23–25%), largely because
38% of them are cement-brick or RC, against 11% of shorter buildings. The few 4+ storey
masonry buildings were still at about 36%.

**Recommendations**
- In high-hazard zones, **cap unreinforced or mud masonry at 1–2 storeys**. Allow 3 or more
  storeys only for engineered (RC or confined-masonry) designs.
- Discourage adding upper storeys to existing masonry buildings without a structural
  assessment.

## 5. Inspect and retrofit older buildings first

**Finding.** The share of low-damage buildings fell from **21% for buildings aged 0–5 years
to 1.5% for those aged 51–100**. Severe damage climbed to about 38–39% after 30 years. Age is
one of the model's top non-geographic features.

**Recommendations**
- Run **periodic structural inspection programmes, prioritising buildings over 20–30 years
  old**, especially those combining old age with mud masonry and foundation `r`.

## 6. Use the predictive model as a triage and planning tool

**Finding.** The final model (Task 2) predicts the damage grade with a hold-out micro-F1 of
**0.755** (macro-F1 **0.708**), against 0.569 for always predicting
"medium". Its errors are almost all between *adjacent* grades. On the hold-out set, only 1.3%
of low-damage buildings were predicted as destroyed, and 0.6% the other way round.

**Recommendations**
- **Before an earthquake:** score every building in a region to create a **vulnerability
  map** that ranks buildings for retrofit, and combine it with hazard maps for scenario
  planning ("how many buildings would collapse if region X shook like Gorkha?").
- **After an earthquake:** run the model on the building inventory to estimate **where severe
  damage is most likely** before field surveys finish, and direct search-and-rescue and
  assessment teams there first.
- If the goal is to find the safest or the most damaged buildings, give more weight to the
  extreme grades. The notebook shows that this raises grade-1 recall substantially at almost
  no cost in overall accuracy.

## 7. Improve the data for the next event

**Finding.** The dataset has no direct measure of shaking at each building, such as peak
ground acceleration or distance to the rupture. It also has no soil class, no record of
whether building-code rules were followed, and obfuscated category codes. In addition, 1,390
records have a placeholder age of 995.

**Recommendations**
- Link building surveys to **instrumental ground-motion data** (a denser strong-motion
  network) and to **site geology**, so that hazard and vulnerability can be separated
  properly.
- **Record building-code compliance and retrofit history**, and fix data-entry placeholders
  at collection time.
- Keep the survey running: a **national building-exposure database** is the foundation of
  every recommendation above.

---

## Summary

| Priority | Action | Evidence from the data |
|---|---|---|
| 1 | Retrofit and stop building mud-mortar stone/adobe | 76% of stock; 38–47% nearly destroyed vs 1.8% for engineered RC |
| 2 | Use cement mortar instead of mud mortar | Severe damage 30.6% → 5.6% (brick), 38.2% → 14.2% (stone) |
| 3 | Better foundations and rigid floors/roofs | Foundation `r` 37.9% vs `i` 2.1%; roof `x` / floor `v`/`s` about 5% |
| 4 | Cap masonry height at 2 storeys | 3-storey masonry worst (48.5% severe within mud-stone masonry) |
| 5 | Microzonation and regional prioritisation | Regional severe-damage share from 8.6% to 81% |
| 6 | Inspect old buildings | Low-damage share falls from 21% (new) to 1.5% (51–100 yrs) |
| 7 | Model-based triage and vulnerability maps | Hold-out micro-F1 0.755 vs 0.569 baseline |
| 8 | Better data: ground motion, soil, code compliance | Missing from today's survey |
