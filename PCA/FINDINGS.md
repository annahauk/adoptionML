# PCA / segmentation findings

Builds on `01_breed_pca.ipynb`: 79 dog primary breeds with at least 100 stays in the training years, 15 breed statistics, standardized PCA, and k-means with k = 3. Segments are built from intakes before 2022 only. 2022 is used only for validation, and no 2023+ data is used. Every number below comes from the executed notebooks. Shared helpers are in `pca_helpers.py`, which reproduces notebook 01 exactly (ARI 1.0).

## 1. Stability and method comparison (`02_segment_stability.ipynb`)

**Resampling stays within each breed** (300 repeats):
- Median ARI vs. the original segments: **0.665** (5th–95th percentile 0.413–0.910).
- **48 of 79** breeds keep their segment in at least 90% of repeats.
- Least stable breeds: Rat Terrier 0.32, Vizsla 0.33, Mastiff 0.36, Harrier 0.37, Siberian Husky 0.49, Dalmatian 0.49, Chow Chow 0.54. Per-breed values are in `results/breed_stability.csv`.

**Dropping 20% of breeds:** median ARI 0.923 on the breeds that remain.

**Sensitivity to settings:**

| Minimum stays | Breeds | ARI vs. original |
|---|---|---|
| 100 | 79 | 1.000 for 4–15 PCs; 0.661 for 2 PCs |
| 200 | — | 0.923–1.000 for 3–15 PCs |
| 50 | 105 | 0.48–0.92 (unstable) |

**Method comparison** (bootstrap ARI / silhouette):

| Method | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| k-means | **0.828** / 0.301 | 0.659 / 0.296 | 0.488 / 0.229 |
| Ward | — | 0.561 / 0.297 | — |
| Gaussian mixture | — | 0.245 / 0.105 | — |

- k-means is the most reproducible method at every k.
- **k = 2 is the most robust split:** the 23 small-companion breeds plus 3 of the 12 bully breeds, vs. everyone else.
- Ward at k = 3 agrees with k-means on 75 of 79 breeds (ARI 0.854). The disagreements: Boxer moves to common mixes; Beagle, Rat Terrier and Bull Terrier move to small companion.
- Gaussian-mixture BIC: 1533.3 at k = 2, 1535.6 at k = 3.

**Shrinking small-breed rates** toward the all-dog value (pseudo-count m), at ≥100 stays:

| Setting | Breeds that move | ARI |
|---|---|---|
| m = 25 | 1 | 0.956 |
| m = 100 | 3 | 0.897 |
| m = 400 | 7 | 0.747 |
| Stay-weighted k-means | 3 | 0.910 |

At ≥50 stays with m = 100, 13 of the 26 extra breeds fall into the bully/long-stay segment.

**Verdict:** the segment cores are reliable, but the borders are not. Report per-breed stability alongside the segments, and treat k = 2 as the most robust split.

## 2. Temporal validation (`03_temporal_and_usefulness.ipynb`)

- **Coverage:** 35 of the 79 breeds have at least 30 stays in 2022 (6,489 dog stays in total).
- **Agreement:** **82.9% of those breeds (90.9% of their 2022 stays) stay in the same segment.**
- **Sampling-noise baseline:** training-year stays resampled at 2022 sample sizes give 88.4% (80.0–97.1%). The observed agreement is consistent with small-sample noise, so there's no evidence that breeds changed segment.
- **Breeds that moved:**
  - Siberian Husky, Doberman and Alaskan Husky: small companion → common mixes;
  - Cairn Terrier and Rat Terrier: common mixes → small companion;
  - Belgian Malinois: common mixes → bully.
- **The whole dog population shifted** (training years → 2022):

  | Statistic | Training years | 2022 |
  |---|---|---|
  | Adoption | 0.482 | 0.550 |
  | Return to owner | 0.275 | 0.167 |
  | 30+ day share | 0.132 | 0.214 |
  | Sterilized at intake | 0.359 | 0.219 |
  | Mixed breed | 0.840 | 0.608 |
  | Median stay | 5.2 days | 8.2 days |

  The mean position moves −3.97 on PC4. Breeds keep their positions *relative* to each other, but absolute coordinates don't carry over between years.

## 3. Are segments useful as model features? (`03_temporal_and_usefulness.ipynb`)

The breed segment, or the breed's PC1–5 scores, were added to the tuned random forest and gradient boosting models. Training rows used out-of-fold breed profiles; those match the full-data segment for 99.4% of rows. Changes on 2022 val, with paired bootstrap 95% CIs:

| Task | Model | + segment | + PC scores |
|---|---|---|---|
| Outcome macro-F1 | Random forest | +0.0023 (−0.0030, +0.0075) | +0.0051 (−0.0014, +0.0114) |
| Outcome macro-F1 | Gradient boosting | +0.0049 (−0.0060, +0.0153) | +0.0036 (−0.0085, +0.0156) |
| Length-of-stay macro-F1 | Random forest | +0.0010 (−0.0055, +0.0075) | +0.0066 (−0.0000, +0.0133) |
| Length-of-stay QWK | Random forest | −0.0025 (−0.0128, +0.0068) | +0.0103 (+0.0001, +0.0216) |
| Length-of-stay macro-F1 | Gradient boosting | −0.0095 (−0.0211, +0.0020) | −0.0051 (−0.0154, +0.0054) |
| Length-of-stay QWK | Gradient boosting | +0.0077 (−0.0091, +0.0238) | +0.0066 (−0.0097, +0.0213) |

**Null result:** 11 of the 12 CIs include 0, and the one exception is borderline after 12 comparisons. Use the segments to describe breeds, not as model features.

## 4. Animal-level dimension reduction (`04_animal_level_dimension_reduction.ipynb`)

- **Data:** 125,490 training stays × 250 encoded intake features.
- **Scaling fix:** only the 8 numeric columns are standardized. The shared preprocessor also standardizes rare 0/1 missing-value indicators, which then dominated PC2.
- **Dimensionality:** 6, 17 and 44 PCs explain 50%, 80% and 95% of the variance.
- **Main components:**
  - PC1 (15.9%): young cats vs. older dogs;
  - PC2 (8.4%): shelter history;
  - PC3 (7.5%): season and year.

**How much outcome information each representation keeps** (val macro-F1, class-balanced logistic regression):

| Representation | Macro-F1 |
|---|---|
| PCA with 2 / 5 / 10 / 20 / 40 / 80 components | 0.320 / 0.325 / 0.350 / 0.402 / 0.445 / 0.459 |
| All 250 features | 0.468 |
| LDA with 2 / 3 components | 0.448 / **0.468** |

LDA, which uses the outcome labels, keeps all of the outcome information in 3 dimensions. PCA needs about 80 dimensions to get close.

**2-D maps** (trustworthiness at 10 neighbors / 5-NN macro-F1):

| Map | Trustworthiness | 5-NN macro-F1 |
|---|---|---|
| PCA 2-D | 0.809 | 0.341 |
| t-SNE, perplexity 30 | 0.968 | 0.369 |
| t-SNE, perplexity 100 | 0.967 | 0.359 |
| Full features (reference) | 1.000 | 0.404 |

t-SNE preserves neighborhoods far better than PCA, and it organizes animals by species and age. No 2-D map cleanly separates the outcomes.

## 5. Cats (`05_cat_segments.ipynb`)

**Is there structure?** Permutation tests (p = 0.0033 for both grouping keys):
- by coat color: 12.6× the null spread;
- by coat pattern × age: 135× the null spread.

**The structure is age, not coat:** with age held fixed, coat pattern adds only **1.9%** of the spread.

**Segmentation:** pattern × age with k = 3 is extremely stable (ARI 0.999–1.000), but the segments are effectively age bands:

| Segment | Stays | Adoption | Return to owner | Euthanasia | Median stay | 30+ day share |
|---|---|---|---|---|---|---|
| Under 8 weeks | 23,030 | 0.508 | 0.003 | 0.028 | 9.8 d | 0.358 |
| 2 months–3 years | 20,863 | 0.475 | 0.058 | 0.037 | 5.4 d | 0.135 |
| 3+ years | 7,098 | 0.413 | 0.176 | 0.095 | 8.1 d | 0.221 |

**Black cats:** compared with other cats of the same age, adoption is **−1.8 points (95% CI −2.9 to −0.8)** and the 30+ day share is **+2.9 points (+2.0 to +3.7)**. The difference is small but consistent. It's an association, not a cause.

## Caveats

- Breed and color labels are assigned by shelter staff, by eye.
- The stay bootstraps treat each stay as independent, ignoring repeat visits by the same animal (about 16% of dog stays).
- 2022 breed samples are small.
- The usefulness test made 12 comparisons, so the single marginal win shouldn't be over-read.
- Distances on a t-SNE map aren't meaningful.

## Rerun

From `PCA/`, run each notebook with:

```
/opt/homebrew/anaconda3/bin/jupyter nbconvert --to notebook --execute --inplace <notebook>
```

Add `--ExecutePreprocessor.timeout=7200` for 03 and 04. Approximate run times: 02 about 1 minute, 03 about 25–30 minutes (12 model fits), 04 about 10–15 minutes, 05 about 3 minutes.
