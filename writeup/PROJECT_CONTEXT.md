# Project context for the write-up

This is a briefing for an assistant helping write and edit the research write-up (LaTeX, in Overleaf) for this project. The code lives in the GitHub repo `annahauk/adoptionML`, and this file summarizes it. **Every number below comes from code that was actually run.** If a number isn't here or in a synced repo file, it doesn't exist yet: do not invent it.

Last updated: 2026-11-24. If the repo files disagree with this document, trust the repo.

**Newer and more complete:** `writeup/PROJECT_HANDBOOK.md` (2026-12-06) covers everything here plus the later work: PCA notebooks 02–05, image notebooks 04–08, the poster, the bug log, and a glossary. `PCA/FINDINGS.md` and `image_model/FINDINGS.md` give per-area detail. Where this file is silent or out of date, use the handbook.

---

## 1. Writing rules (read first)

1. **Never invent numbers, citations, or results.** If a sentence needs a value that isn't in this file, write `\todo{value from X}` (or `[TODO: ...]`) and keep going.
2. **Associations, not causes.** Feature importance, outcome-rate differences and cluster differences are associations. Use "is associated with" and "predicts", never "causes" or "leads to".
3. **Euthanasia framing.** Euthanasia is mostly a medical or behavioral shelter decision, not a verdict on an animal's adoptability. In prose and figures, present that class as **"at-risk / needs attention"**.
4. **Metric names stay fixed:** accuracy, macro-F1, quadratic weighted kappa (QWK), precision, recall, MAE, RMSE. Always say which split a number is on (val = 2022; test = 2023-01 to 2025-02, see 6h).
5. **Always give the baseline** next to any accuracy. Accuracy is misleading here because the classes are imbalanced.
6. **LaTeX:** produce compilable LaTeX. Use `booktabs` for tables (`\toprule`, `\midrule`, `\bottomrule`), `\cref`/`\ref` for cross-references, and `\cite{key}` with a BibTeX entry for any citation. Don't change the document class or preamble unless asked.
7. **Tone:** a course research project (AI 595, Applied Machine Learning) headed for a research/AI symposium. Clear and concise, honest about limits. Limitations are part of the contribution, not something to hide.

---

## 2. Project in one paragraph

A decision-support tool for animal shelters. From an animal's details at intake, it predicts (a) the likely outcome (adoption, transfer, return to owner, euthanasia), (b) the expected length of stay, and later (c) shelter-level forecasts and (d) whether photo quality relates to adoption speed. It is presented through a Streamlit dashboard.

**Research question:** *What factors predict adoption speed, and can we quantify the effect of photo quality and count on adoption speed?*

## 3. Data

| Dataset | Use | Notes |
|---|---|---|
| Austin Animal Center Intakes + Outcomes (City of Austin open data, Oct 2013 – May 2025) | Outcome prediction, length of stay, (planned) forecasting and segmentation | No images. ~173.8k intake rows and ~173.8k outcome rows in total, all species. |
| PetFinder.my Adoption Prediction (Kaggle, Malaysia, ~2018) | (Planned) photo-quality and adoption-speed analysis | Has images and `AdoptionSpeed` (0–4 ordinal). **Not linked to Austin; the two are never merged.** |

Scope for all Austin modeling: **dogs and cats only.**

## 4. Data preparation (Austin)

Code: `utils.py` (`build_austin_episodes`). Notebook: `eda/austindataprocessing.ipynb`.

- **Unit of analysis = intake episode** (one stay of one animal): **163,901 episodes**. Animals can have many stays; one dog has dozens.
- **Joining:** a naive merge on Animal ID is many-to-many and created **47,346 spurious rows**. Instead, each outcome is matched to the **most recent intake at or before it** for the same animal (`merge_asof`). That matches **99.4%** of dog/cat outcomes (162,437 directly, plus 524 where the intake was logged up to 1 day after the outcome). If one intake has several outcomes, the first one counts.
- **Timestamps:** outcome times carry inconsistent UTC offsets. They are normalized to local wall-clock time to match the intakes.
- **Outcome labels:** Adoption, Transfer, Return to Owner (includes "Rto-Adopt"), Euthanasia; plus "Other" (died, disposal, missing, stolen, lost, relocate; ~1%), which is excluded from the 4-class model.
- **Leakage rule:** only **intake-time** information is used as features. Never used: Sex upon Outcome, Age upon Outcome, Outcome Subtype, outcome date. Evidence for the rule: 73% of adopted animals were spayed or neutered *during* their stay, so sex-upon-outcome partly encodes the outcome.
- **Features (26):**
  - age in days (and its log), age group;
  - species, intake type, intake condition;
  - sterilization status at intake, sex;
  - primary breed and mixed-breed flag; primary color, color pattern, multicolor flag, black-coat flag;
  - owner-given name flag (`has_name`);
  - number of prior intakes, return flag, days since last outcome;
  - found city, found inside Austin, found address given;
  - intake year, month, day of week, hour, season.

  Rare breed, color and city levels are grouped into "Other" using **training data only**.
- **Censoring:** 1,019 intakes have no outcome (740 of them from the last 90 days). Intakes within 90 days of the end of the data are excluded from supervised train/eval, so the most recent data isn't biased toward short stays. Stays over 365 days (568; almost always a missing record) are excluded.
- **Split: by time and grouped by animal.** Train: intake < 2022-01-01. Val: 2022. Test: 2023-01-01 to 2025-02-03, scored once (6h). Each animal belongs to the split of its first intake, so no animal appears in two splits; about 0.8% of rows are dropped as a result. A random row-wise split would leak repeat animals and hide drift.

| Split | Outcome task rows | Length-of-stay task rows |
|---|---|---|
| Train | 125,490 | 126,758 |
| Val | 10,430 | 10,544 |
| Test (held out) | 21,463 | 21,835 |

## 5. EDA findings (dogs + cats, associations)

- **Outcome mix:** Adoption 51%, Transfer 29%, Return to Owner 16%, Euthanasia 3%, Other 1%.
- **Species differ sharply:** dogs return to owner 25% vs cats 4.5%; cats transfer 39% vs dogs 22%.
- **Intake condition:** Injured / Sick / Aged → 15–18% euthanasia, vs 1.5% for Normal. Nursing / Neonatal → 65–71% transfer, mostly to foster.
- **Euthanasia subtypes:** Suffering 68%, Aggressive + Behavior ~16%, Rabies risk ~5%. **None are space-related.**
- **Sterilized at intake** → return to owner 34% vs 11% for intact. "Unknown" sex is mostly animals under 8 weeks and community cats (trap-neuter-return programs) → 87% transfer.
- **Repeat visitors** (`is_return`) → return to owner 30% vs 15%.
- **Length of stay:** median 6.2 days, 75th percentile 21 days, 95th percentile 87 days. Median stay for adopted animals: cats 25 days, dogs 9 days. The age effect is **U-shaped**: neonates wait in foster until old enough for sterilization and adoption (cats under 8 weeks: median 42 days to adoption), and seniors wait longest among adults (cats 8+ years: 27 days).
- **Black coat:** black cats are adopted slightly less (50.8% vs 52.8%) and stay about 1 day longer; black dogs are adopted slightly *more* (52.6% vs 49.7%). The effect is small and mixed.
- **Seasonality:** cat intakes peak in May–June at about 1.5× the monthly average (kitten season). Dog intakes are flat across the year. Intakes dropped sharply in 2020 (COVID).
- **Drift:** adoption share rose from about 42% (2013–15) to 65% (2024); return to owner fell from about 20% to 9%; euthanasia fell from 6.7% (2013) to about 2%.

## 6. Results so far (val = 2022 except 6h, the final test results; default hyperparameters unless noted)

### 6a. Outcome prediction (4 classes), `eda/` baselines and quick checks

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class baseline | 0.604 | 0.188 |
| Logistic regression (class-balanced) | 0.609 | 0.468 |
| Gradient boosting (HistGradientBoosting) | 0.686 | 0.490 |
| Gradient boosting **without** `has_name` | 0.670 | 0.454 |

These early checks are superseded by the full comparison in 6a-ii.

### 6a-ii. Outcome prediction: full model comparison (`outcome_pred/` notebooks 01–13, val 2022)

Same split, features and tuning procedure as for length of stay (§6d). Tuning: randomized search fit on intakes before 2021, scored by macro-F1 on 2021, refit on all training years, scored on 2022.

| Model | Untuned acc / macro-F1 | Tuned acc / macro-F1 | Tuned at-risk (euthanasia) recall / precision | Tuned train acc |
|---|---|---|---|---|
| **Random forest** | 0.661 / 0.475 | 0.646 / **0.518** | 0.37 / 0.26 | 0.794 |
| Extra trees | 0.653 / 0.476 | 0.628 / 0.507 | 0.43 / 0.22 | 0.798 |
| Gradient boosting | **0.686** / 0.490 | 0.678 / 0.482 | 0.12 / 0.44 | 0.771 |
| Neural network (MLP) | 0.668 / 0.472 | 0.673 / 0.480 | 0.16 / 0.53 | 0.707 |
| Logistic regression | 0.651 / 0.411 | 0.610 / 0.468 | 0.43 / 0.19 | 0.564 |
| Linear SVM | 0.656 / 0.395 | 0.627 / 0.465 | 0.36 / 0.16 | 0.608 |
| Decision tree | 0.575 / 0.406 | 0.586 / 0.463 | 0.53 / 0.14 | 0.599 |
| AdaBoost | 0.567 / 0.371 | 0.633 / 0.455 | 0.11 / 0.41 | 0.639 |
| k-nearest neighbors | 0.611 / 0.395 | 0.611 / 0.395 | 0.07 / 0.24 | 0.736 |
| Gaussian naive Bayes | 0.107 / 0.132 | 0.433 / 0.379 | 0.63 / 0.10 | 0.492 |
| *Majority baseline* | *0.604 / 0.188* | — | — | — |

- **Best model: the tuned random forest.** Settings: `class_weight="balanced"`, 300 trees, `max_depth=30`, `min_samples_leaf=5`, `max_features=0.3`. Per-class recall: Adoption 0.76, Transfer 0.36, Return to Owner 0.77, at-risk 0.37.
- **Outcome is much more predictable than length of stay** (macro-F1 0.52 vs 0.41).
- **Two model profiles:**
  - Class-balanced models (random forest, extra trees, logistic regression) find more at-risk animals at lower precision.
  - Unweighted models (gradient boosting, MLP, AdaBoost) are more accurate overall and more precise on the at-risk class, but flag few at-risk animals.
- Gradient boosting got slightly worse after tuning (0.490 → 0.482), because settings chosen on 2021 didn't carry over to 2022.
- **Transfer is the hardest class** (recall 0.23–0.37). It depends on partner and foster capacity, which isn't in the data.

**Analysis of the tuned random forest and gradient boosting** (`outcome_pred/13_analysis.ipynb`):
- **Grouped permutation importance** (drop in val macro-F1, random forest / gradient boosting):
  - age 0.103 / 0.073
  - intake condition 0.074 / 0.046
  - intake type 0.067 / 0.054
  - owner-given name 0.060 / 0.047
  - species 0.037 / 0.024
  - sex & sterilization 0.018 / 0.037
  - breed −0.000 / 0.021; location, date, history and color ≤ 0.003
- **Per-class importance** (random forest, drop in that class's F1):
  - at-risk ← intake condition 0.22, age 0.11, species 0.08;
  - return to owner ← owner-given name 0.21, intake type 0.18, age 0.10;
  - transfer ← age 0.13;
  - adoption ← age 0.08, intake type 0.04.
- **PR-AUC (random forest / gradient boosting; base rate):** Adoption 0.82 / 0.82 (0.60); Transfer 0.54 / 0.57 (0.27); Return to Owner 0.53 / 0.53 (0.10); at-risk 0.24 / 0.22 (0.02, i.e. 11× the base rate).
- **The at-risk flag as a screen** (random forest; precision / recall of at-risk animals):

  | Share of intakes flagged | Precision | Recall |
  |---|---|---|
  | Top 1% | 0.39 | 0.18 |
  | Top 2% | 0.31 | 0.29 |
  | Top 5% | 0.20 | 0.46 |
  | Top 10% | 0.13 | 0.61 |
  | Top 20% | 0.08 | 0.79 |

- **Species gap in the at-risk flag** (key limitation and fairness finding):
  - At-risk recall: random forest cats 0.57 vs dogs 0.05; gradient boosting cats 0.17 vs dogs 0.02.
  - Macro-F1: random forest cats 0.547, dogs 0.421.
  - Reason: in training years, cat euthanasia is 85% "Suffering" and only 32% of those cats arrive in Normal condition. Dog euthanasia is 30% Aggressive + 8% Behavior (48% Suffering), and 57% of those dogs arrive in Normal condition, so behavioral risk isn't visible at intake.
- **`has_name` ablation:**

  | Model | Macro-F1 with → without | Return to Owner recall | At-risk recall |
  |---|---|---|---|
  | Random forest | 0.518 → 0.493 | 0.77 → 0.55 | 0.37 → 0.40 |
  | Gradient boosting | 0.482 → 0.454 | — | — |

### 6b. Length of stay as 4 ordinal bins (<1 week, 1–4 weeks, 1–3 months, 3+ months), `length_of_stay/`

Bin shares: train 56 / 26 / 14 / 4%; val 43 / 32 / 19 / 5% (stays got longer after 2021).

| Model | Accuracy | Macro-F1 | QWK | Train acc. |
|---|---|---|---|---|
| Gradient boosting | **0.528** | 0.360 | 0.301 | 0.638 |
| Random forest | 0.496 | 0.337 | 0.249 | 0.994 |
| Neural network (MLP, 1×100) | 0.486 | **0.375** | **0.310** | 0.674 |
| Extra trees | 0.484 | 0.328 | 0.234 | 0.994 |
| Logistic regression | 0.462 | 0.297 | 0.179 | 0.574 |
| Linear SVM | 0.459 | 0.273 | 0.135 | 0.573 |
| k-nearest neighbors (k=5) | 0.435 | 0.331 | 0.207 | 0.707 |
| *Majority class baseline* | *0.432* | *0.151* | *0.000* | *0.559* |
| AdaBoost (50 stumps) | 0.425 | 0.228 | 0.048 | 0.548 |
| Decision tree | 0.416 | 0.321 | 0.172 | 0.994 |
| Gaussian naive Bayes | 0.158 | 0.154 | 0.080 | 0.177 |

Recall for "3+ months" is ≤ 9% for every real model. Without `has_name`, gradient boosting gets accuracy 0.507 and macro-F1 0.339.

### 6c. Why length of stay is hard: diagnostics (gradient boosting)

| Experiment | Accuracy | Macro-F1 | QWK | "3+ months" recall |
|---|---|---|---|---|
| Reference: train < 2022 → val 2022 | 0.528 | 0.360 | 0.301 | 0.01 |
| Same-era random holdout (2013–21, no drift); its baseline is 0.555 | 0.619 | 0.391 | 0.350 | 0.02 |
| Train only on 2019–2021 | 0.525 | 0.366 | 0.322 | 0.01 |
| `class_weight="balanced"` | 0.448 | 0.403 | 0.312 | 0.44 |
| Oracle: true outcome given as a feature (leaky, diagnostic only) | 0.598 | 0.435 | 0.532 | 0.02 |

- Even knowing the eventual outcome only lifts accuracy to about 0.60, so most of the variation in stay length isn't knowable at intake (medical holds, foster availability, adopter demand).
- 21.5% of val stays fall within ±2 days of a bin edge (7 / 30 / 90 days), which makes the labels noisy.
- Animals that look identical have very different stays. Adult, healthy stray cats in 2022 spread 47 / 34 / 16 / 3% across the four bins.
- Drift lowers raw accuracy but not the improvement over the baseline: +9.6 points on val vs +6.4 points on the same-era holdout.

**Interpretation for the paper:** length of stay is only weakly predictable from intake data. That's a finding, not a failure. Report the improvement over the baseline and QWK. Class weighting trades accuracy for finding long-stay animals, which is the operationally useful direction.

### 6d. Length of stay after hyperparameter tuning (`length_of_stay/` notebooks 02–12)

**Tuning procedure** (`utils.tune_classifier`):
- Randomized search, 10–25 candidates per model.
- A time-ordered inner split inside the training years: candidates fit on intakes before 2021, scored on 2021 intakes (grouped by animal).
- Candidates are ranked by **macro-F1**. Class weighting is part of the search space wherever the model supports it.
- The best setting is refit on all training years (< 2022) and scored on the same 2022 val set as the untuned models. Val and test are never used for selection.

| Model | Untuned acc / macro-F1 / QWK | Tuned acc / macro-F1 / QWK | Tuned "3+ months" recall | Tuned train acc |
|---|---|---|---|---|
| Random forest | 0.496 / 0.337 / 0.249 | 0.483 / **0.405** / **0.342** | 0.16 | 0.798 |
| Extra trees | 0.484 / 0.327 / 0.234 | 0.487 / 0.384 / 0.313 | 0.11 | 0.960 |
| Gradient boosting | **0.528** / 0.360 / 0.301 | 0.517 / 0.383 / 0.314 | 0.07 | 0.690 |
| Decision tree | 0.416 / 0.321 / 0.172 | 0.423 / 0.374 / 0.245 | 0.31 | 0.443 |
| Linear SVM | 0.459 / 0.273 / 0.135 | 0.422 / 0.370 / 0.268 | 0.44 | 0.518 |
| Neural network (MLP) | 0.486 / 0.375 / 0.310 | 0.514 / 0.364 / 0.298 | 0.02 | 0.642 |
| Logistic regression | 0.462 / 0.297 / 0.179 | 0.385 / 0.360 / 0.217 | 0.57 | 0.445 |
| AdaBoost | 0.425 / 0.228 / 0.048 | 0.505 / 0.348 / 0.258 | 0.01 | 0.588 |
| k-nearest neighbors | 0.435 / 0.331 / 0.207 | 0.462 / 0.322 / 0.206 | 0.01 | 0.643 |
| Gaussian naive Bayes | 0.158 / 0.154 / 0.080 | 0.333 / 0.274 / 0.067 | 0.09 | 0.423 |
| *Majority baseline* | *0.432 / 0.151 / 0.000* | — | — | — |

- **Best tuned model: random forest** (macro-F1 0.405, QWK 0.342). Settings: `class_weight="balanced"`, 300 trees, `max_depth=30`, `min_samples_leaf=5`, `max_features=0.3`. Train accuracy fell from 0.994 to 0.798, so it overfits much less.
- The search chose `class_weight="balanced"` for every model that supports it except gradient boosting. This trades accuracy for recall on long stays: for example, logistic regression's accuracy drops to 0.385, but its "3+ months" recall rises from 0.01 to 0.57. Rankings by accuracy and by macro-F1 differ, so always report both.
- MLP and k-NN got slightly worse on macro-F1 after tuning, because settings chosen on 2021 don't fully carry over to 2022 (drift). Report this as is.
- The ceiling is about 0.40 macro-F1 and 0.34 QWK, consistent with §6c.
- Implementation note: `utils.SafeMLPClassifier` works around a scikit-learn 1.7 bug (`MLPClassifier` with `early_stopping=True` fails on string labels). It doesn't change the model.

### 6e. One combined model vs. separate dog and cat models (`length_of_stay/13_dogs_vs_cats.ipynb`)

Same split and tuned settings. "Species-specific" means a dog-only model for dogs and a cat-only model for cats; the dog training set is about 75k rows and the cat set about 51k. Δ = species-specific − combined, macro-F1 on val 2022:

| Model | Δ all | Δ dogs | Δ cats |
|---|---|---|---|
| Random forest | −0.008 | +0.006 | −0.008 |
| Extra trees | −0.004 | −0.002 | −0.002 |
| Gradient boosting | −0.015 | −0.010 | −0.013 |
| Neural network (MLP) | −0.009 | +0.001 | −0.015 |
| Logistic regression | −0.002 | +0.013 | +0.010 |
| Linear SVM | +0.022 | +0.032 | +0.008 |
| Gaussian naive Bayes | +0.044 | +0.014 | +0.060 |

- Gradient boosting **re-tuned separately per species** reaches overall macro-F1 0.363, vs 0.383 for the combined model.
- **Conclusion:** splitting by species does not help the strong models. Changes are within about ±0.015 macro-F1, and gradient boosting and the MLP get worse on cats (gradient boosting's cat accuracy goes 0.506 → 0.479). Only the weak models benefit, because they can't model species interactions themselves.
- **Recommendation:** use one combined model with `animal_type` as a feature, and report per-species metrics as a subgroup check. On val, every non-baseline model has lower accuracy on cats than dogs, but macro-F1 is lower for cats in only 5 of 10. On test (2023-25) the two shortlisted models score higher on cats on accuracy, macro-F1 and QWK, so there is no stable species gap.

### 6f. Feature importance and the predictability ceiling (`length_of_stay/14_feature_importance.ipynb`)

**Grouped permutation importance:** each concept's raw columns are shuffled together on val (5 repeats), and we measure the drop in macro-F1. Groups are defined in `utils.FEATURE_GROUPS`.

| Feature group | Tuned random forest | Tuned gradient boosting |
|---|---|---|
| Age (`age_days`, `log_age_days`, `age_group`) | **0.099** | **0.078** |
| Breed (`breed_primary`, `is_mix`) | 0.034 | 0.035 |
| Species | 0.024 | 0.023 |
| Owner-given name (`has_name`) | 0.021 | 0.023 |
| Intake type | 0.015 | 0.015 |
| Sex & sterilization | 0.012 | 0.013 |
| Intake condition | 0.008 | 0.008 |
| Intake date & time | 0.004 | 0.012 |
| Found location | 0.003 | 0.003 |
| Shelter history | 0.002 | 0.001 |
| Color | 0.001 | 0.005 |

**Direction of effects (training years, descriptive):**
- **Age effect differs by species.**
  - Kittens under 8 weeks: median stay 9.9 days, 36% stay 30+ days. They mostly go to partner or foster transfers (46%) or adoption (51%) once old enough.
  - Senior cats (8+ years): 24% stay 30+ days.
  - Senior dogs (8+ years): median 3.1 days, and 50% are reclaimed by owners (vs 28% for dogs aged 1–3).
- **Intake route:** owner surrenders and abandoned animals have 21–24% 30+ day stays vs 18% for strays. Euthanasia requests and sick or aged animals leave within days (medians 0.1–3 days).
- **Sterilization at intake:** "Unknown" sterilization status (neonates, community cats) gives a median stay of 0.15 days.

**Why the scores are low:**

| Check | Result |
|---|---|
| Learning curve (tuned random forest) | val macro-F1 0.385 with 5% of training data → 0.405 with 100%, flat from 50% on. **Not a data-size problem.** |
| Variance explained | Gradient boosting regression on log(1 + days): **R² = 0.22 on val** (0.30 on train); median absolute error 6.2 days |
| 5-feature profile lookup (species, age group, intake type, condition, sterilization) | macro-F1 0.285, QWK 0.145, vs the random forest's 0.405 / 0.342. The model adds real value. |
| Oracle: random forest + eventual outcome (leaky, diagnostic) | macro-F1 0.487, QWK 0.565, accuracy 0.577 |
| Bin-edge noise | 11.4% of val stays within ±1 day of 7/30/90; 21.5% within ±2; 32.2% within ±3 |
| Same-profile spread | Healthy stray intact dogs aged 1–3 (val): 34 / 38 / 19 / 9% across the four bins |

**Interpretation:** stay length is driven mainly by events during the stay (medical holds, foster placement, adopter timing, owners coming forward), which aren't known at intake. Present length-of-stay predictions as a **risk flag**, not a precise forecast.

### 6g. Dog breed segments: PCA + k-means (`PCA/01_breed_pca.ipynb`)

**Method:**
- 79 dog primary breeds with ≥ 100 stays in the training years (< 2022), covering 95.5% of dog stays.
- 15 breed-level statistics: outcome rates, median stay, 30+ day share, stray and owner-surrender shares, non-normal condition share, median age, puppy share, sterilized-at-intake share, mix share, named share, repeat-visit share.
- Standardized, then PCA. 5 PCs explain 83% of the variance; k-means on those 5 PCs, k = 3 chosen by silhouette among 3–6.
- Silhouette is about 0.30, so the segments are a **gradient, not sharply separated groups**.
- Cats are excluded: only 9 cat breeds have ≥ 100 stays.
- Output: `PCA/results/dog_breed_segments.csv`.

**Principal components:**
- **PC1 (39%):**
  - High: adoption rate, puppy share, mix share, longer stays.
  - Low: return to owner, older age, owner-given name, transfer.
  - Examples: cattle dogs, hounds and pointers sit high; Shih Tzu, Pomeranian, Lhasa Apso and Pekingese sit low.
- **PC2 (18%):**
  - High: median stay, 30+ day share, repeat visits, sterilized at intake, euthanasia, return to owner.
  - Low: strays and puppies.
  - Examples: American Bulldog, Staffordshire, Pit Bull and Akita sit high.

**Segments** (statistics weighted by number of stays):

| Segment | Example breeds | Breeds / stays | Adoption | Return to owner | Median stay | 30+ days | Euthanasia |
|---|---|---|---|---|---|---|---|
| 0: Common mixes, herding & working dogs | Labrador, Chihuahua, German Shepherd, Australian Cattle Dog, Dachshund, Border Collie | 44 / 45,583 | 53% | 23% | 5.7 d | 12% | 2% |
| 1: Bully & large guardian breeds | Pit Bull, Boxer, Staffordshire, Rottweiler, American Bulldog, Chow Chow, Akita | 12 / 17,187 | 43% | 33% | 8.5 d | 23% | 5% |
| 2: Small companion breeds & huskies | Siberian Husky, Miniature Poodle, Yorkshire Terrier, Shih Tzu, Maltese, Pug, Golden Retriever | 23 / 9,791 | 35% | 36% | 3.9 d | 4% | 2% |

- **Segment 1 is the "needs attention" group:** the longest stays, the highest euthanasia rate (5%) and the most repeat visits (22%).
- **Segment 2's low adoption rate reflects owner reclaims, not poor outcomes.** It has the shortest stays; these dogs are older (median 2.5 years) and 72% have an owner-given name.
- **Caveat:** breed labels are shelter-assigned, visually judged and unreliable (especially "Pit Bull"), and mixes are counted under their first-listed breed. Differences reflect who arrives under each label, not causal breed effects.

### 6h. FINAL TEST RESULTS (`final_evaluation/01_test_set_evaluation.ipynb`)

**Headline** (test 2023-01-01 to 2025-02-03; fit on all pre-2023 intakes; 95% bootstrap CIs over test animals)

| Task | Model | Accuracy | Macro-F1 | QWK |
|---|---|---|---|---|
| Outcome | Majority baseline | 0.645 [0.639, 0.652] | 0.196 [0.195, 0.197] | - |
| Outcome | Random forest | 0.675 [0.668, 0.681] | 0.519 [0.509, 0.528] | - |
| Outcome | Gradient boosting | **0.719** [0.713, 0.725] | 0.518 [0.506, 0.530] | - |
| Length of stay | Majority baseline | 0.391 [0.384, 0.398] | 0.141 [0.139, 0.142] | 0.000 |
| Length of stay | Random forest | 0.465 [0.459, 0.472] | **0.413** [0.405, 0.420] | 0.314 [0.300, 0.327] |
| Length of stay | Gradient boosting | **0.494** [0.487, 0.500] | 0.393 [0.385, 0.401] | 0.316 [0.304, 0.328] |

- **Overall scores held.** Random forest macro-F1, val to test: outcome 0.518 to 0.519, length of stay 0.405 to 0.413. Length-of-stay QWK fell (0.342 to 0.314).
- **Outcome:** the models tie on macro-F1; gradient boosting is more accurate. **Length of stay:** random forest leads on macro-F1, gradient boosting on accuracy; QWK ties.
- **The at-risk (euthanasia) class got worse**, hidden by better Transfer recall (random forest 0.36 to 0.53). Random forest at-risk recall 0.37 to 0.27, precision 0.26 to 0.17, PR-AUC 0.24 to 0.16 (base rate 0.021). Gradient boosting test PR-AUC is 0.18.
- **Screen (random forest):** flagging the top 5% catches 38% at 16% precision (val: 46% at 20%); top 10% catches 53% at 11%.
- **Species:** at-risk recall is 43% for cats and 6% for dogs (random forest), so the gap persists.
- **`has_name` (random forest):** removing it changes outcome macro-F1 0.519 to 0.499 and Return to Owner recall 0.77 to 0.59; length of stay is unchanged (0.413 vs 0.414).

**Limits**
- Test was scored once, with models and settings fixed beforehand. It was not fully unseen: the EDA described all years, including 2023-25 outcome trends.
- Test contains animals first seen in 2023 or later, so results do not cover returning animals known from earlier years.
- CIs reflect test-set sampling only, not refitting or drift. Val vs test also differ in training data (pre-2022 vs pre-2023), so the change is not purely drift.
- Stays without an outcome are excluded, which slightly under-represents very long stays near the end of the window.

### 6i. PetFinder photos and adoption speed (`image_model/` notebooks 01-03)

Separate from Austin. 14,993 Malaysian listings, 58,311 photos. `AdoptionSpeed` (0-4) is time from listing to adoption, not Austin stay length. 80/20 dev/holdout (11,804 / 3,189) grouped by rescuer; no dates exist, so no time split. Photo features: technical statistics, Faster R-CNN MobileNet pet/person detection, ResNet-18 embeddings (32 PCA components). `RescuerID` is never a feature.

**Photo features and score**
- 14,652 of 14,993 listings have photos. The detector finds a pet in 96% of dev photos; inspected misses include held puppies, caged pets and newborns. It detects whole animals, not faces.
- 25 identical photos occur in both dev and holdout despite rescuer grouping (effect on the holdout score: none, see notebook 03).
- The quality score orders photos sensibly by eye (12 low and 12 high examples) but is **not validated against human ratings**.
- Unadjusted, listings with more photos are less often left unadopted, while higher cover-photo scores go with *slower* adoption. Notebook 02 tests both with controls.

**Photo effects (research question)**
- **Photo count, not adopted after 100 days:** OR 0.83 per doubling (95% CI 0.78-0.88) adjusted; within rescuer -1.3 points (-2.4, -0.2).
- **Photo count, adopted within 30 days:** no adjusted association (OR 0.99, 0.94-1.05); within rescuer -2.8 points (-4.8, -0.8). More photos go with eventual, not faster, adoption. Photos may have been added while a pet waited.
- **Quality score:** no evidence of benefit. Not adopted: OR 1.08 per SD (1.02-1.15); adopted within 30 days: OR 0.91 (0.86-0.97).
- **Post hoc:** resolution carries most of this (OR 1.15, 1.08-1.23) and may reflect upload date or device. Without it the not-adopted association is OR 1.01 (0.95-1.07), though within rescuer +1.2 points (0.2, 2.2) remains. Do not conclude that better photos hurt or help.
- Person or detected pet in the cover photo: no clear adjusted association.

**Predicting AdoptionSpeed (dev 5-fold CV QWK, gradient boosting + cut-points)**

| Features | QWK |
|---|---|
| Metadata | 0.356 |
| Metadata + photo count | 0.362 |
| + quality / + detection / + both | 0.360 / 0.361 / 0.365 |
| + CNN | 0.390 |
| + all photo features | 0.396 |
| CNN only / quality + detection only / count only | 0.288 / 0.142 / 0.029 |

- **Holdout (scored once):** RF/ET/GB average QWK 0.422 (95% CI 0.377-0.457); tuned GB with all photo features 0.416 (0.371-0.452); majority class 0.
- **Photos add predictive signal:** all photo features vs metadata + count: +0.033 (0.017, 0.050) in dev CV and +0.049 (0.022, 0.075) on holdout.
- **The signal is in CNN embeddings** (+0.028, 0.015-0.042). Handcrafted quality (-0.002), detection (-0.001) and both together (+0.003) have CIs spanning 0. Embeddings likely encode breed, age and appearance as well as photo style, so this is **not** evidence that photo quality matters.
- **Photo count** adds little: +0.007 (-0.002, 0.015) CV; +0.016 (-0.001, 0.029) holdout.
- Regression + cut-points beats plain classifiers on QWK (0.396 vs 0.347 for GB) but has lower accuracy (0.358 vs 0.382): it optimizes the ordinal metric.
- Accuracy is only 0.36 (majority 0.28). Holdout QWK is higher for dogs (0.44) than cats (0.38).
- **Limits:** one rescuer-grouped holdout; CIs exclude retraining variation; tuning was 15 candidates on the same CV used for comparison; not comparable to the Kaggle leaderboard; no dates, so no test of future performance. Dropping 15 holdout listings that share a photo with dev leaves GB QWK unchanged (0.416 vs 0.417).

## 7. Decisions and caveats

- **`has_name` is kept as a feature (team decision).** Evidence that it may leak: the Name field is one current-name value copied onto every record. It is identical across all of an animal's stays and between intake and outcome rows. Among strays, 93.5% of those returned to their owner have a name vs 16% of those transferred. The write-up should state this caveat and report results with and without the feature (numbers in 6a and 6b).
- **The test set has been scored once** (6h), with models and settings fixed beforehand. Do not tune against it. All other numbers are on val. The EDA did describe 2023-25 data, so don't call it completely unseen.
- **Tuning is light to medium** (10–25 random candidates per model, one inner validation year). A larger search or time-series cross-validation over several years could change the rankings slightly. Untuned deep trees overfit (99% train accuracy); tuning reduced that (random forest: 80%).
- **Species:** one combined model is used (see 6e).
- The prior-intake count misses any history before Oct 2013.

## 8. Related work notes

- **Thakur, Chauhan & Pundir, "Machine Learning Model To Predict the Pet Adoption Likelihood", ICACCTech 2024, DOI 10.1109/ICACCTech65084.2024.00125.** Reports AdaBoost at 91.54% (SVM 88%, logistic regression 87%). Not comparable to our results, and methodologically weak:
  - The dataset is a ~2,008-row Kaggle file (cats, dogs, birds, rabbits), likely the "Predict Pet Adoption Status" dataset; check whether it is synthetic before saying so in print.
  - It uses **Time in Shelter as a feature**, which is outcome-time information.
  - The paper is inconsistent about its target (abstract: adoption speed; SVM section: adopted vs not adopted; logistic regression section: five categories).
  - Its own learning curves show validation accuracy of about 0.67 / 0.71 / 0.72, not 88–91%.
  - Random 80/20 split, ordinal label-encoding of nominal categories, no baseline, no macro-F1.

  Use it as a cautionary example of leakage, a random split and no baseline.
- **"Parte's work"** (cited in the paper above): Austin Animal Center outcomes, XGBoost, **65.33%** accuracy. The closest prior result on our data; split not described.
- **Bradley & Rajendran (2021), BMC Veterinary Research:** a two-phase approach to predicting length of stay and shelter allocation. Relevant to our length-of-stay work.
- **IEEE doc 10019608:** "Predicting Animal Shelter Pet Adoption Times and Feature Importance Analysis using CatBoost". Uses Austin data 2013–Jul 2022 with binary adoption time (<15 vs >15 days). Close to our planned binary long-stay model. Check its split method before comparing.
- **PetFinder competition:** top entries are said to reach about 0.45 QWK on 5-class AdoptionSpeed (from memory, NOT verified: check the leaderboard before citing).

Get exact BibTeX from the publisher or Google Scholar; don't reconstruct it from memory.

## 9. Status and planned work

- Done: Austin cleaning and join, EDA, leakage-safe features, time-grouped split, length-of-stay model comparison (untuned and tuned), dogs-vs-cats comparison, outcome baselines, length-of-stay feature importance and predictability diagnostics, dog breed PCA segmentation, outcome-prediction model comparison (untuned and tuned) and analysis, final test-set evaluation, PetFinder photo features, photo-effect analysis and adoption-speed models.
- Next:
  - probability calibration of the at-risk flag before showing percentages in the dashboard;
  - a binary long-stay (≥ 30 days) model, and/or survival analysis.
- Later: visible-face detection for PetFinder photos; human validation of the photo score; breed segment as a model feature; Bayesian intake forecasting (seasonal); Streamlit dashboard; a subgroup check (breed, color).

## 10. Suggested paper outline

1. Introduction (problem, research question, contributions)
2. Related work (incl. the leakage critique in §8)
3. Data (both datasets; why they aren't merged)
4. Methods (episode construction, leakage rule, time-grouped split, censoring, models, metrics)
5. Results (EDA highlights; outcome model; length-of-stay comparison; diagnostics)
6. Discussion and limitations (predictability ceiling, drift, `has_name`, associations not causes, euthanasia framing)
7. Future work




## Why bad inital model performance:
The models aren't badly built. Length of stay simply can't be predicted well from what's known at intake, and that sets a low ceiling. A few other factors pull scores down further.

1. The information isn't in the intake data (the biggest factor). Two checks show this:

Identical-looking animals have very different stays. Take adult, healthy stray cats in 2022: 47% left within a week, 34% in 1–4 weeks, 16% in 1–3 months and 3% after 3+ months. Nothing at intake separates them.
Even knowing the future barely helps. As a diagnostic only, I gave the model each animal's eventual outcome (adopted, returned, etc.), which is information it could never have in practice. Accuracy only rose from 0.528 to 0.598. Most of the variation comes from things that happen during the stay: medical holds, foster availability, how quickly an adopter shows up.
2. The bins add noise. 21.5% of 2022 stays fall within 2 days of a bin edge (7, 30 or 90 days). A 6-day stay and an 8-day stay are almost the same, but they count as different classes, so a near-miss scores the same as a big miss. QWK gives partial credit for near misses, which is why I report it alongside accuracy.

3. Imbalance, and no class weights. "3+ months" is 4% of training data, so models learn to almost never predict it (1% recall). Balancing the class weights moves the trade-off:

Accuracy	Macro-F1	"3+ months" recall
Default	0.528	0.360	0.01
class_weight="balanced"	0.448	0.403	0.44
Accuracy drops, but the model starts flagging long-stay animals, which is what a shelter actually needs.

4. Drift lowers the raw numbers, but not the improvement over the baseline. When I test inside the training years with no time gap, accuracy is 0.619. That holdout's always-"under 1 week" baseline is 0.555, though, so the lift is only 6.4 points. On 2022 the lift is 9.6 points. Stays got longer after 2021, which lowers every score, but the model is no worse relative to the baseline. Training only on 2019–2021 didn't help either (0.525).

5. No tuning yet. The deep trees memorize the training data (99% train accuracy), and the linear models are too simple. Tuning will help, but probably by a few points, not dozens, given point 1.

What I'd do next

For the write-up: treat "length of stay is mostly not predictable at intake" as a finding. Report the improvement over the baseline and QWK, not raw accuracy alone.
Turn on class weights and judge the models on macro-F1 and QWK. The useful question for staff is "is this animal at risk of a long stay?", and that needs the "3+ months" bin to be found.
Consider changing the target:
a binary "long stay (30+ days)?" classifier, which is easier and more useful;
regression on log(days);
survival analysis, which also handles animals still in the shelter.
Tune gradient boosting, the MLP and random forest, as planned.
