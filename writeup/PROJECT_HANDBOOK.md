# Project Handbook: Animal Shelter Decision-Support Tool

This handbook covers the whole project for AI 595 (Applied Machine Learning) at Stevens: what we built, why, every result, every decision, the mistakes we fixed, and what the terms mean.

**How to use it**
- **To learn:** read Part A (the ML concepts we used) first.
- **To present:** read Part H (poster talking points and likely questions).
- **To write the paper:** use Parts B–G. Every number has its source file next to it, so you can check it or cite the right notebook.

**Ground rules**
- Every number here comes from code we actually ran.
- If the repo files and this handbook ever disagree, trust the repo.
- Two shorter companion files:
  - `writeup/PROJECT_CONTEXT.md` is the briefing for web Claude when editing LaTeX.
  - `PCA/FINDINGS.md` and `image_model/FINDINGS.md` give per-area detail.

Last updated: 2026-12-06.

---

## Contents

- **Part A** — Glossary: every ML idea used in this project
- **Part B** — The project: question, data, setup
- **Part C** — Area 1: Outcome prediction
- **Part D** — Area 2: Length of stay
- **Part E** — Final test-set evaluation (both Austin tasks)
- **Part F** — Area 3: Breed segments (PCA and clustering)
- **Part G** — Area 4: Photos (PetFinder)
- **Part H** — Poster: story, figures, talking points, likely questions
- **Part I** — Decisions, mistakes and bugs (what we learned)
- **Part J** — Limitations
- **Part K** — Related work
- **Part L** — Repo map and how to rerun everything
- **Part M** — Open items and future work (including the photo-rating study)
- **Part N** — Paper outline: where each section's material lives

---

# Part A — Glossary: every ML idea used in this project

Terms are grouped by topic. Each entry says what the term is, why we used it, and where.

## A1. Data splitting and honesty

**Training / validation / test sets**
- Train: the data the model learns from.
- Validation ("val"): data used to compare models and choose settings.
- Test: data scored once at the very end, to estimate real-world performance.
- If you choose anything using test data, the test score is no longer honest.
- In Austin: train = intakes before 2022, val = 2022, test = 2023-01-01 to 2025-02-03.

**Data leakage**
- When a feature contains information you wouldn't have at prediction time, often the answer itself.
- Leaky models look great in the lab and fail in reality.
- Example: "sex upon outcome" partly reveals the outcome, because 73% of adopted animals were spayed or neutered *during* their stay.
- The 91% accuracy paper we critique used "time in shelter" as a feature, which is classic leakage.

**Time-based split**
- Train on the past, test on the future. This mimics real use and exposes **drift** (the world changing over time).
- A random split mixes years, which hides drift and inflates scores.

**Grouped split**
- All rows belonging to one "unit" go to the same side.
- In Austin the unit is the animal: an animal can have many stays, and if its stays were split, the model would partly recognize it.
- In PetFinder the unit is the rescuer: a rescuer's listings share photo style and wording.

**Holdout**
- PetFinder's version of a test set: 20% of listings, grouped by rescuer, scored once.

**Censoring**
- Some animals hadn't left the shelter when the data ended, so their full stay is unknown.
- Dropping or mislabeling them biases results toward short stays.
- We excluded intakes in the last 90 days of the data.

**Drift**
- The data-generating process changes over time.
- Austin examples: adoption share rose from ~42% (2013–15) to 65% (2024), and stays got longer after 2021.

## A2. Baselines and metrics

**Baseline (majority class)**
- A dummy model that always predicts the most common answer. Every real model must beat it.
- Austin outcome baseline: always "Adoption", 65% accurate on test.

**Class imbalance**
- When classes have very different frequencies. Euthanasia is ~2% of outcomes; "3+ months" is ~4% of stays.
- Models then tend to ignore rare classes.

**Accuracy**
- Share of predictions that are right.
- Misleading under imbalance, because the majority class dominates it.

**Precision**
- Of the animals we flagged as X, the share that really were X.
- Answers "how many false alarms?"

**Recall**
- Of the animals that really were X, the share we flagged.
- Answers "how many did we miss?"

**F1**
- The harmonic mean of precision and recall. It is high only if both are high.

**Macro-F1**
- F1 computed for each class separately, then averaged with equal weight.
- Rare classes count as much as common ones. This is our main metric for Austin.
- Always guessing "adopted" gets a macro-F1 of 0.20 on test, vs. 0.52 for our models.

**Confusion matrix**
- A table of true class vs. predicted class. It shows which classes get mixed up.
- Files: `final_evaluation/results/test_outcome_confusion.png` and `test_los_confusion.png`.

**Quadratic weighted kappa (QWK)**
- Agreement between predictions and the truth for *ordered* classes, adjusted for chance.
- Near-misses (predicting "1–4 weeks" when the truth is "<1 week") are penalized less than big misses (predicting "3+ months").
- 0 means chance level and 1 means perfect.
- Used for length of stay and for PetFinder AdoptionSpeed; QWK is the Kaggle metric.

**PR-AUC (area under the precision-recall curve)**
- How well a model ranks the positives of one class above everything else, across all thresholds.
- Compare it to the class's base rate. For at-risk animals the base rate is 0.02 and our PR-AUC is about 0.16–0.24, roughly 8–11× the base rate.

**Screening / top-k%**
- Flag the k% of animals with the highest risk scores, then report precision and recall.
- This is how a shelter would actually use an at-risk score.

**AUC (ROC)**
- The probability that the model scores a random positive above a random negative. 0.5 is chance.

**Spearman correlation**
- Correlation of ranks, from −1 to 1. Used to compare CNN predictions with AdoptionSpeed.

**R²**
- The share of variance a regression explains.
- Length of stay (log days): R² = 0.22 on val, so intake data explains only about a fifth of the variation.

## A3. Models we used

**Logistic regression**
- A linear model for class probabilities. Simple and interpretable.
- In PetFinder it is also our statistical model for odds ratios.

**Linear SVM**
- A linear classifier that maximizes the margin between classes.

**k-nearest neighbors (k-NN)**
- Predicts by majority vote of the most similar training examples.

**Gaussian naive Bayes**
- Assumes features are independent and normally distributed. Very fast, usually weak.

**Decision tree**
- A sequence of yes/no splits. Interpretable, but overfits when it is deep.

**Random forest**
- Many decision trees on bootstrap samples with random feature subsets, averaged.
- Robust, and our best Austin model on macro-F1.

**Extra trees**
- Like a random forest, but the split points are random too.

**Gradient boosting (HistGradientBoosting)**
- Trees added one after another, each fixing the previous errors.
- Usually the strongest model on tabular data. Our most accurate Austin model.

**AdaBoost**
- An older boosting method that reweights misclassified examples.

**Neural network (MLP)**
- A multilayer perceptron: layers of weighted sums with non-linearities.

**Ridge regression**
- Linear regression with an L2 penalty that shrinks weights to avoid overfitting.

**Ensemble average**
- Averaging several models' predictions. Our best PetFinder holdout model averages random forest, extra trees and gradient boosting.

**Regression + cut-points**
- For an ordinal target (0–4), predict a number, then choose thresholds ("cut-points") that turn it into classes and maximize QWK (`utils.CutpointRegressor`).

## A4. Training practices

**Hyperparameters**
- Settings you choose rather than learn, such as tree depth, number of trees or learning rate.

**Hyperparameter tuning (randomized search)**
- Try N random combinations and keep the best by validation score.
- We used 10–25 candidates per Austin model, an inner time split (fit on intakes before 2021, score on 2021), and macro-F1 to rank them.

**Overfitting**
- Memorizing training data instead of learning patterns: high training score, low validation score.
- Untuned deep trees hit 99% training accuracy. Tuning brought the random forest to about 80%.

**Class weighting (`class_weight="balanced"`)**
- Makes mistakes on rare classes cost more.
- It trades overall accuracy for recall on rare classes. Tuning chose it for almost every model.

**Cross-validation (k-fold CV)**
- Split the data into k folds; train on k−1 folds, test on the remaining one, and rotate.
- Every example is predicted exactly once, by a model that didn't see it. Those are **out-of-fold (OOF)** predictions.

**Grouped CV / StratifiedGroupKFold**
- CV where groups (rescuers) stay together, and the class balance is kept similar across folds.

**Nested cross-validation**
- Tuning inside each training fold (an inner CV), then scoring on the untouched outer fold.
- Gives an honest estimate of a tuned model. Picking the best of 15 settings on the same folds you report is optimistic.
- Notebook `image_model/06`.

**Early stopping**
- Stop training when the validation score stops improving.

**Learning-rate schedule (cosine vs. constant)**
- Cosine slowly lowers the learning rate over training.

**Data augmentation**
- Random crops, flips and color changes to training images, so the CNN generalizes instead of memorizing.

**Seed**
- A fixed random seed (`SEED = 42`) so results reproduce exactly.

## A5. Interpretation and statistics

**Permutation importance (grouped)**
- Shuffle a feature (or a group of related features together) and measure how much the score drops.
- A big drop means the model relies on that feature.
- It shows what the model *uses*, which is an association, not a cause.

**Bootstrap confidence interval (95% CI)**
- Resample the data with replacement 1,000 times and recompute the metric. The middle 95% of the results gives the range.
- We resampled whole animals or rescuers (a **cluster bootstrap**), not rows.

**Paired bootstrap**
- Compute *differences* between two models on the same resamples. Gives a CI for "model A minus model B".
- If the CI includes 0, the difference isn't clearly real.

**Odds ratio (OR)**
- How the odds of an outcome change with an exposure.
- OR 0.83 per doubling of photos means the odds of not being adopted are 17% lower with twice as many photos.
- OR 1 means no association.

**Adjusted vs. unadjusted**
- Adjusted means we controlled for other factors (age, breed, health, …) in a regression, so the comparison is between similar listings.

**Confounding**
- A third factor that drives both the exposure and the outcome. For example, committed rescuers may both take better photos *and* pick adoptable pets.

**Clustered standard errors**
- Uncertainty that accounts for listings from the same rescuer being related.

**Fixed effects / within-rescuer comparison**
- Comparing only listings from the *same* rescuer. This removes everything constant about that rescuer.

**Reverse causation**
- The outcome causes the "exposure". For example, a pet waiting longer may lead the rescuer to add more photos.

**Multiple comparisons**
- With many tests, some will look significant by chance. One p = 0.04 among 12 tests is weak evidence.

**Association vs. causation**
- Everything we report about features and photos is an association.
- Use "is associated with" or "predicts", never "causes".

## A6. Dimension reduction and clustering (breed area)

**PCA (principal component analysis)**
- Finds new axes (principal components, PCs) that capture the most variance.
- It compresses many correlated variables into a few. Unsupervised: it never sees labels.

**Explained variance / scree plot**
- How much information each PC keeps. In the breed analysis, 5 PCs keep 83%.

**Loadings**
- How much each original variable contributes to a PC. They tell you what the PC "means".

**Standardization**
- Rescale each variable to mean 0, SD 1 so that big-number variables don't dominate PCA.

**k-means**
- Splits points into k groups so each point is near its group's center.

**Silhouette score**
- How well separated clusters are, from −1 to 1. Our ~0.30 means the groups form a gradient, not islands.

**Ward / hierarchical clustering; Gaussian mixture (GMM)**
- Alternative clustering methods we compared.

**ARI (adjusted Rand index)**
- How similar two clusterings are: 1 means identical, 0 means chance. We used it to measure stability.

**LDA (linear discriminant analysis)**
- A *supervised* reduction that finds the axes that best separate known labels.

**t-SNE**
- A non-linear 2-D map that preserves neighborhoods. Distances between far-apart groups are not meaningful.

**Trustworthiness**
- How well a 2-D map keeps each point's true neighbors.

**Shrinkage (pseudo-counts)**
- Pull small breeds' rates toward the overall rate, so noisy small samples don't create fake extremes.

**Permutation test**
- Shuffle group labels many times to see how much structure appears by chance.

## A7. Images and deep learning

**CNN (convolutional neural network)**
- A neural network for images.

**ResNet-18**
- A standard 18-layer CNN pretrained on ImageNet (1.2M labeled photos).

**Transfer learning**
- Reusing a network trained on one task (ImageNet) for another (ours).

**Embedding**
- The CNN's internal 512-number summary of an image, taken before its final layer. Similar images get similar embeddings.

**Frozen backbone vs. fine-tuning**
- Frozen: keep the pretrained weights and only train a new "head" on top.
- Fine-tuning: also update some layers (we tried layer 4) or all of them.

**Head**
- The final small layer(s) that map embeddings to our prediction.

**Smooth-L1 loss**
- A regression loss that's robust to outliers.

**AdamW**
- A standard optimizer.

**Object detection (Faster R-CNN MobileNet, COCO classes)**
- Finds and boxes objects in an image: cats, dogs, people.

**Weak supervision / weak labels**
- Using cheap, noisy labels instead of hand labels. Ours were Google Vision tags such as "snout" or "whiskers" standing in for "face visible".

**CAM / Grad-CAM**
- Heatmaps showing which image regions drive a CNN's prediction.

**Stacking**
- Using one model's out-of-fold predictions as a feature in another model.

**Supervised vs. unsupervised reduction**
- PCA ignores the target (unsupervised). Ridge stacking compresses the embedding *toward* the target (supervised).

**Semi-supervised learning**
- Training with a few labeled and many unlabeled examples, for example self-training or label spreading. See the proposed study in Part M.

---

# Part B — The project

## B1. The idea and the question

**Goal:** a decision-support tool for animal shelters. From an animal's details at intake, it predicts:
1. the likely **outcome**: adoption, transfer, return to owner, or euthanasia (presented as "at-risk / needs attention");
2. the expected **length of stay**;
3. groups of breeds with similar shelter experiences (**breed segments**);
4. whether **listing photos** (count and quality) relate to adoption.

**Research question:** *What factors predict adoption speed, and can we quantify the effect of photo quality and count on adoption?*

**Deliverables:**
- the poster (`writeup/poster/`);
- a journal-style paper (Overleaf);
- a Streamlit dashboard (`dashboard/app.py`, to be updated later).

**Dropped:** Bayesian intake/outcome forecasting (it was the README's "reach" tier). We decided not to do it.

## B2. Datasets

| | Austin Animal Center | PetFinder.my (Kaggle) |
|---|---|---|
| What | Official intake and outcome records, City of Austin open data | Malaysian adoption listings, ~2018 |
| Size | ~173.8k intake rows and ~173.8k outcome rows (all species) → 163,901 dog/cat stays | 14,993 listings, 58,311 photos |
| Images | No | Yes |
| Target(s) | Outcome type; length of stay | AdoptionSpeed (0–4) |
| Used for | Areas 1, 2, 3 | Area 4 |

- **The two datasets are never merged.** Austin has no photos, and PetFinder has no Austin outcomes. They are separate branches that meet only in the dashboard.
- **Scope:** dogs and cats only.
- **PetFinder AdoptionSpeed:**

  | Value | Meaning |
  |---|---|
  | 0 | Same day |
  | 1 | 1–7 days |
  | 2 | 8–30 days |
  | 3 | 31–90 days |
  | 4 | Not adopted after 100 days |

## B3. Austin data preparation

Code: `utils.build_austin_episodes`. Notebook: `eda/austindataprocessing.ipynb`.

**Unit of analysis: an intake episode**, meaning one stay of one animal. There are 163,901 episodes; one dog has dozens.

**Joining intakes to outcomes**
- A naive merge on Animal ID is many-to-many and produced **47,346 spurious rows**.
- Instead, each outcome is matched to the **most recent intake at or before it** (`merge_asof`).
- This matches 99.4% of dog/cat outcomes: 162,437 directly, plus 524 where the intake was logged up to 1 day after the outcome (a data-entry tolerance).
- If one intake has several outcomes, the first one counts.

**Timestamps:** outcome times had inconsistent UTC offsets. They were normalized to local wall-clock time.

**Outcome labels**
- Adoption, Transfer, Return to Owner (including "Rto-Adopt") and Euthanasia.
- "Other" (died, disposal, missing, stolen, lost, relocate) is about 1% and is excluded from the 4-class model.

**Leakage rule: only intake-time information is used.**
- Never used: Sex upon Outcome, Age upon Outcome, Outcome Subtype, outcome date.
- Evidence: 73% of adopted animals were sterilized during their stay.

**The 26 features**

| Group | Features |
|---|---|
| Age | age in days, log age, age group |
| Intake | species, intake type, intake condition |
| Sex | sterilization status at intake, sex |
| Breed | primary breed, mixed-breed flag |
| Color | primary color, color pattern, multicolor flag, black-coat flag |
| Name | owner-given name flag (`has_name`) |
| History | number of prior intakes, return flag, days since last outcome |
| Location | found city, found inside Austin, found address given |
| Time | intake year, month, day of week, hour, season |

- Rare breed, color and city levels are grouped into "Other" using training data only (`RareLevelGrouper`).

**Censoring**
- 1,019 intakes have no outcome (740 of them in the last 90 days).
- Intakes within 90 days of the end of the data are excluded from training and evaluation.
- Stays over 365 days (568, almost always a missing record) are excluded (`los_suspect`).

**Split: by time, grouped by animal**
- Each animal belongs to the split of its first intake, so no animal appears in two splits. About 0.8% of rows are dropped as a result.

| Split | Period | Outcome rows | Length-of-stay rows |
|---|---|---|---|
| Train | intake < 2022-01-01 | 125,490 | 126,758 |
| Val | 2022 | 10,430 | 10,544 |
| Test | 2023-01-01 → 2025-02-03 | 21,463 | 21,835 |

**Preprocessing** (`utils.make_preprocessor`): one-hot encoding for categories, imputation for missing values, and scaling for numbers, all fit on train only.

## B4. EDA findings (Austin, dogs and cats; associations)

Notebooks: `eda/EDA.ipynb`, `eda/austindataprocessing.ipynb`. Figures: `eda/figures/`.

**Outcome mix:** Adoption 51%, Transfer 29%, Return to Owner 16%, Euthanasia 3%, Other 1%.

**Species differ sharply**
- Dogs are returned to their owner 25% of the time vs. 4.5% for cats.
- Cats are transferred 39% of the time vs. 22% for dogs.

**Intake condition**
- Injured, sick or aged animals: 15–18% euthanasia, vs. 1.5% for Normal.
- Nursing or neonatal animals: 65–71% transfer, mostly to foster.

**Euthanasia reasons:** Suffering 68%, Aggressive + Behavior ~16%, Rabies risk ~5%. **None are space-related.** That's why the poster calls this class "at-risk / needs attention", not a verdict on adoptability.

**Sterilization and other groups**
- Sterilized at intake → returned to owner 34% vs. 11% for intact animals.
- "Unknown" sex is mostly animals under 8 weeks and community cats (trap-neuter-return) → 87% transfer.
- Repeat visitors → returned to owner 30% vs. 15%.

**Length of stay:** median 6.2 days, 75th percentile 21 days, 95th percentile 87 days.
- Median stay for adopted animals: cats 25 days, dogs 9 days.
- **The age effect is U-shaped:** neonates wait in foster until they're old enough for sterilization (cats under 8 weeks: median 42 days to adoption), and seniors wait longest among adults (cats 8+ years: 27 days).

**Black coat (small, mixed effect)**
- Black cats: adopted 50.8% vs. 52.8%, and stay about 1 day longer.
- Black dogs: adopted slightly *more*, 52.6% vs. 49.7%.

**Seasonality**
- Cat intakes peak in May–June at about 1.5× the monthly average ("kitten season").
- Dog intakes are flat across the year.
- Intakes dropped sharply in 2020 (COVID).

**Drift over time**
- Adoption share: ~42% (2013–15) → 65% (2024).
- Return to owner: ~20% → 9%.
- Euthanasia: 6.7% (2013) → ~2%.

---

# Part C — Area 1: Outcome prediction (4 classes)

Folder: `outcome_pred/`, notebooks 01–13: one per model, plus a comparison and an analysis notebook.

## C1. Early checks (EDA stage, val 2022)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority baseline | 0.604 | 0.188 |
| Logistic regression (class-balanced) | 0.609 | 0.468 |
| Gradient boosting | 0.686 | 0.490 |
| Gradient boosting without `has_name` | 0.670 | 0.454 |

## C2. Full model comparison (val 2022), untuned and tuned

| Model | Untuned acc / macro-F1 | Tuned acc / macro-F1 | Tuned at-risk recall / precision | Tuned train acc |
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

**Best model: the tuned random forest.**
- Settings: `class_weight="balanced"`, 300 trees, `max_depth=30`, `min_samples_leaf=5`, `max_features=0.3`.
- Val recall by class: Adoption 0.76, Transfer 0.36, Return to Owner 0.77, at-risk 0.37.

**Two kinds of models**
- *Class-balanced* models (random forest, extra trees, logistic regression) find more at-risk animals, with more false alarms.
- *Unweighted* models (gradient boosting, MLP, AdaBoost) are more accurate and more precise, but flag few at-risk animals.

**Other observations**
- Gradient boosting got slightly worse after tuning (0.490 → 0.482). Settings chosen on 2021 didn't carry over to 2022 (drift).
- **Transfer is the hardest class** (recall 0.23–0.37). It depends on partner and foster capacity, which isn't in the data.

## C3. What drives outcome predictions (`outcome_pred/13_analysis.ipynb`)

**Grouped permutation importance** (drop in val macro-F1; random forest / gradient boosting)

| Feature group | Random forest | Gradient boosting |
|---|---|---|
| Age | 0.103 | 0.073 |
| Intake condition | 0.074 | 0.046 |
| Intake type | 0.067 | 0.054 |
| Owner-given name | 0.060 | 0.047 |
| Species | 0.037 | 0.024 |
| Sex & sterilization | 0.018 | 0.037 |
| Breed | −0.000 | 0.021 |
| Location, date, history, color | ≤ 0.003 | ≤ 0.003 |

**Per-class importance** (random forest, drop in that class's F1)

| Class | Top drivers |
|---|---|
| At-risk | intake condition 0.22, age 0.11, species 0.08 |
| Return to owner | owner-given name 0.21, intake type 0.18, age 0.10 |
| Transfer | age 0.13 |
| Adoption | age 0.08, intake type 0.04 |

**PR-AUC on val** (random forest / gradient boosting; base rate in brackets)

| Class | PR-AUC | Base rate |
|---|---|---|
| Adoption | 0.82 / 0.82 | 0.60 |
| Transfer | 0.54 / 0.57 | 0.27 |
| Return to Owner | 0.53 / 0.53 | 0.10 |
| At-risk | 0.24 / 0.22 | 0.02 (11× the base rate) |

**At-risk screen** (random forest, val)

| Flag top | Precision | Recall |
|---|---|---|
| 1% | 0.39 | 0.18 |
| 2% | 0.31 | 0.29 |
| 5% | 0.20 | 0.46 |
| 10% | 0.13 | 0.61 |
| 20% | 0.08 | 0.79 |

**Species gap in the at-risk flag (an important fairness finding)**
- At-risk recall: random forest cats 0.57 vs. dogs 0.05; gradient boosting cats 0.17 vs. dogs 0.02.
- Macro-F1: random forest cats 0.547, dogs 0.421.
- **Why:**
  - Cat euthanasia is 85% "Suffering", and only 32% of those cats arrive in Normal condition, so it's visible at intake.
  - Dog euthanasia is 30% Aggressive + 8% Behavior (48% Suffering), and 57% of those dogs arrive in Normal condition. Behavioral risk isn't visible at intake.

**`has_name` ablation (val)**
- Random forest macro-F1: 0.518 → 0.493 without it.
- Return-to-Owner recall: 0.77 → 0.55.
- At-risk recall: 0.37 → 0.40.
- Gradient boosting: 0.482 → 0.454.

---

# Part D — Area 2: Length of stay (4 ordered bins)

Folder: `length_of_stay/`, notebooks 01–14.

**Bins:** <1 week, 1–4 weeks, 1–3 months, 3+ months.

| Split | <1 week | 1–4 weeks | 1–3 months | 3+ months |
|---|---|---|---|---|
| Train | 56% | 26% | 14% | 4% |
| Val | 43% | 32% | 19% | 5% |

Stays got longer after 2021.

## D1. Untuned comparison (val 2022)

| Model | Accuracy | Macro-F1 | QWK | Train acc |
|---|---|---|---|---|
| Gradient boosting | **0.528** | 0.360 | 0.301 | 0.638 |
| Random forest | 0.496 | 0.337 | 0.249 | 0.994 |
| Neural network (MLP, 1×100) | 0.486 | **0.375** | **0.310** | 0.674 |
| Extra trees | 0.484 | 0.328 | 0.234 | 0.994 |
| Logistic regression | 0.462 | 0.297 | 0.179 | 0.574 |
| Linear SVM | 0.459 | 0.273 | 0.135 | 0.573 |
| k-NN (k=5) | 0.435 | 0.331 | 0.207 | 0.707 |
| *Majority baseline* | *0.432* | *0.151* | *0.000* | *0.559* |
| AdaBoost (50 stumps) | 0.425 | 0.228 | 0.048 | 0.548 |
| Decision tree | 0.416 | 0.321 | 0.172 | 0.994 |
| Gaussian naive Bayes | 0.158 | 0.154 | 0.080 | 0.177 |

- Recall for "3+ months" is ≤ 9% for every real model.
- Without `has_name`, gradient boosting gets accuracy 0.507 and macro-F1 0.339.

## D2. Why stay length is hard to predict (diagnostics, gradient boosting)

| Experiment | Accuracy | Macro-F1 | QWK | "3+ months" recall |
|---|---|---|---|---|
| Reference: train < 2022 → val 2022 | 0.528 | 0.360 | 0.301 | 0.01 |
| Same-era random holdout (2013–21, no drift); baseline 0.555 | 0.619 | 0.391 | 0.350 | 0.02 |
| Train only on 2019–2021 | 0.525 | 0.366 | 0.322 | 0.01 |
| `class_weight="balanced"` | 0.448 | 0.403 | 0.312 | 0.44 |
| Oracle: true outcome as a feature (leaky, diagnostic only) | 0.598 | 0.435 | 0.532 | 0.02 |

**Five reasons the scores are low**
1. **The information isn't in the intake data** (the main reason).
   - Identical-looking animals have very different stays. Adult, healthy stray cats in 2022 split 47 / 34 / 16 / 3% across the four bins.
   - Even knowing the eventual outcome only lifts accuracy to ~0.60. Stays depend on events during the stay: medical holds, foster availability, adopter timing.
2. **Bin-edge noise.**
   - 11.4% of val stays fall within ±1 day of 7/30/90 days, 21.5% within ±2 days, and 32.2% within ±3 days.
   - A 6-day stay and an 8-day stay land in different classes. QWK gives partial credit for that.
3. **Imbalance.** "3+ months" is 4% of the training data. Class weighting raises its recall from 0.01 to 0.44.
4. **Drift.** Raw accuracy is lower in 2022, but the lift over the baseline isn't: +9.6 points on val vs. +6.4 on the same-era holdout.
5. **Not a data-size problem.**
   - Learning curve (tuned random forest): val macro-F1 is 0.385 with 5% of the training data and 0.405 with 100%, flat from 50% on.
   - Variance explained: gradient boosting regression on log(1 + days) has R² = 0.22 on val (0.30 on train), with median absolute error 6.2 days.
   - A lookup on a 5-feature profile (species, age group, intake type, condition, sterilization) gets macro-F1 0.285 / QWK 0.145 vs. the random forest's 0.405 / 0.342. The model adds real value.
   - Oracle random forest + outcome: macro-F1 0.487, QWK 0.565, accuracy 0.577.
   - Same profile, different stays: healthy stray intact dogs aged 1–3 (val) split 34 / 38 / 19 / 9%.

**Interpretation:** stay length is only weakly predictable at intake. That's a finding, not a failure. Present it as a **risk flag**, not a precise forecast.

## D3. After tuning (val 2022)

**Procedure** (`utils.tune_classifier`)
- Randomized search with 10–25 candidates.
- Fit on intakes before 2021, scored on 2021 intakes (grouped by animal), ranked by macro-F1, with class weighting in the search space.
- The best setting is refit on all training years and scored on 2022.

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
| k-NN | 0.435 / 0.331 / 0.207 | 0.462 / 0.322 / 0.206 | 0.01 | 0.643 |
| Gaussian naive Bayes | 0.158 / 0.154 / 0.080 | 0.333 / 0.274 / 0.067 | 0.09 | 0.423 |

**Best model: the tuned random forest** (same settings as for outcome).
- Train accuracy fell from 0.994 to 0.798, so it overfits much less.

**Other observations**
- The search chose class weighting for every model that supports it except gradient boosting.
  - Example: logistic regression's accuracy drops to 0.385, but its "3+ months" recall rises from 0.01 to 0.57.
  - Rankings by accuracy and by macro-F1 differ, so report both.
- The MLP and k-NN got slightly worse after tuning (drift between 2021 and 2022).
- The ceiling is about 0.40 macro-F1 and 0.34 QWK.

## D4. One model vs. separate dog and cat models (`length_of_stay/13_dogs_vs_cats.ipynb`)

Δ = species-specific minus combined, macro-F1 on val. The dog model trains on ~75k rows and the cat model on ~51k.

| Model | Δ all | Δ dogs | Δ cats |
|---|---|---|---|
| Random forest | −0.008 | +0.006 | −0.008 |
| Extra trees | −0.004 | −0.002 | −0.002 |
| Gradient boosting | −0.015 | −0.010 | −0.013 |
| MLP | −0.009 | +0.001 | −0.015 |
| Logistic regression | −0.002 | +0.013 | +0.010 |
| Linear SVM | +0.022 | +0.032 | +0.008 |
| Gaussian naive Bayes | +0.044 | +0.014 | +0.060 |

- Gradient boosting re-tuned per species gets 0.363 overall vs. 0.383 for the combined model.
- **Conclusion:** splitting doesn't help strong models; changes are within ±0.015. Only weak models gain, because they can't model species interactions themselves.
- **Decision:** use one combined model with species as a feature, and report per-species metrics.
- On val, every model has lower accuracy on cats, but lower macro-F1 for cats in only 5 of 10. On test, cats score higher. **There is no stable species gap for length of stay.**

## D5. What drives length of stay (`length_of_stay/14_feature_importance.ipynb`)

**Grouped permutation importance** (drop in val macro-F1; tuned random forest / tuned gradient boosting)

| Feature group | Random forest | Gradient boosting |
|---|---|---|
| **Age** | **0.099** | **0.078** |
| Breed | 0.034 | 0.035 |
| Species | 0.024 | 0.023 |
| Owner-given name | 0.021 | 0.023 |
| Intake type | 0.015 | 0.015 |
| Sex & sterilization | 0.012 | 0.013 |
| Intake condition | 0.008 | 0.008 |
| Intake date & time | 0.004 | 0.012 |
| Found location | 0.003 | 0.003 |
| Shelter history | 0.002 | 0.001 |
| Color | 0.001 | 0.005 |

**Directions (training years, descriptive)**
- Kittens under 8 weeks: median stay 9.9 days, 36% stay 30+ days. 46% go to partner or foster transfers and 51% are adopted once old enough.
- Senior cats (8+ years): 24% stay 30+ days.
- Senior dogs (8+ years): median 3.1 days, and 50% are reclaimed by owners (vs. 28% for dogs aged 1–3).
- Intake route: owner surrenders and abandoned animals have 21–24% 30+ day stays vs. 18% for strays. Euthanasia requests and sick or aged animals leave within days (medians 0.1–3 days).
- "Unknown" sterilization status (neonates, community cats): median stay 0.15 days.

---

# Part E — Final test-set evaluation (Austin)

Notebook: `final_evaluation/01_test_set_evaluation.ipynb`. Results: `final_evaluation/results/`.

**Setup**
- Models refit on all pre-2023 intakes, then scored **once** on 2023-01-01 to 2025-02-03.
- 95% CIs come from a bootstrap over test animals.
- Settings were fixed beforehand.

## E1. Headline (test)

| Task | Model | Accuracy | Macro-F1 | QWK |
|---|---|---|---|---|
| Outcome | Majority baseline | 0.645 [0.639, 0.652] | 0.196 [0.195, 0.197] | — |
| Outcome | Random forest | 0.675 [0.668, 0.681] | **0.519** [0.509, 0.528] | — |
| Outcome | Gradient boosting | **0.719** [0.713, 0.725] | 0.518 [0.506, 0.530] | — |
| Length of stay | Majority baseline | 0.391 [0.384, 0.398] | 0.141 [0.139, 0.142] | 0.000 |
| Length of stay | Random forest | 0.465 [0.459, 0.472] | **0.413** [0.405, 0.420] | 0.314 [0.300, 0.327] |
| Length of stay | Gradient boosting | **0.494** [0.487, 0.500] | 0.393 [0.385, 0.401] | 0.316 [0.304, 0.328] |

**Val → test**
- Scores held: random forest macro-F1 went 0.518 → 0.519 for outcome and 0.405 → 0.413 for length of stay.
- Length-of-stay QWK fell from 0.342 to 0.314.

## E2. Per-class outcome results (test)

| Model | Class | Precision | Recall | PR-AUC | Base rate |
|---|---|---|---|---|---|
| Random forest | Adoption | 0.81 | 0.73 | 0.86 | 0.645 |
| Random forest | Transfer | 0.56 | 0.53 | 0.62 | 0.252 |
| Random forest | Return to Owner | 0.43 | **0.77** | 0.51 | 0.082 |
| Random forest | At-risk (euthanasia) | 0.17 | 0.27 | 0.16 | 0.021 |
| Gradient boosting | Adoption | 0.78 | 0.85 | 0.87 | 0.645 |
| Gradient boosting | Transfer | 0.61 | 0.49 | 0.65 | 0.252 |
| Gradient boosting | Return to Owner | 0.52 | 0.57 | 0.54 | 0.082 |
| Gradient boosting | At-risk (euthanasia) | 0.38 | 0.11 | 0.18 | 0.021 |

**The at-risk class got worse on test.** Better Transfer recall (random forest 0.36 → 0.53) hid this in the overall score.
- Random forest at-risk recall 0.37 → 0.27, precision 0.26 → 0.17, PR-AUC 0.24 → 0.16.
- **Screen (random forest, test):**
  - flagging the top 5% catches 38% at 16% precision (val: 46% at 20%);
  - flagging the top 10% catches **53% at 11% precision**.

## E3. Subgroups (test)

| Task | Model | Species | n | Accuracy | Macro-F1 | At-risk recall | QWK |
|---|---|---|---|---|---|---|---|
| Outcome | Random forest | Dog | 9,899 | 0.634 | 0.459 | 0.06 | — |
| Outcome | Random forest | Cat | 11,564 | 0.709 | 0.509 | 0.43 | — |
| Outcome | Gradient boosting | Dog | 9,899 | 0.684 | 0.468 | 0.03 | — |
| Outcome | Gradient boosting | Cat | 11,564 | 0.749 | 0.486 | 0.17 | — |
| Length of stay | Random forest | Dog | 10,022 | 0.428 | 0.369 | — | 0.297 |
| Length of stay | Random forest | Cat | 11,813 | 0.497 | 0.402 | — | 0.336 |
| Length of stay | Gradient boosting | Dog | 10,022 | 0.454 | 0.352 | — | 0.295 |
| Length of stay | Gradient boosting | Cat | 11,813 | 0.527 | 0.401 | — | 0.339 |

## E4. `has_name` on test (random forest)

| Task | With | Without | Notes |
|---|---|---|---|
| Outcome macro-F1 | 0.519 | 0.499 | RTO recall 0.77 → 0.59; at-risk recall 0.27 → 0.30 |
| Length-of-stay macro-F1 | 0.413 | 0.414 | Unchanged |

## E5. Limits of the test

- **Scored once, but not fully unseen.** The EDA described all years, including 2023–25 trends.
- **No returning animals.** Test animals are first seen in 2023 or later, so returning animals known from earlier years aren't covered.
- **What the CIs cover.** They reflect test-set sampling only, not refitting or drift.
- **Not purely drift.** Val and test differ in training data (pre-2022 vs. pre-2023), so the val-to-test change isn't only drift.
- **Very long stays slightly under-represented.** Stays without an outcome are excluded.

---

# Part F — Area 3: Breed segments (PCA and clustering)

Folder: `PCA/`, notebooks 01–05, `pca_helpers.py`, `FINDINGS.md`.

## F1. The main analysis (`PCA/01_breed_pca.ipynb`)

**Method**
- **Breeds:** 79 dog primary breeds with ≥ 100 stays in training years (< 2022), covering 95.5% of dog stays. Cats are excluded: only 9 cat breeds have ≥ 100 stays.
- **15 breed-level statistics:** outcome rates, median stay, 30+ day share, stray and owner-surrender shares, non-normal-condition share, median age, puppy share, sterilized-at-intake share, mix share, named share, repeat-visit share.
- **Steps:**
  1. Standardize, then PCA. 5 PCs explain 83% of the variance.
  2. k-means on those 5 PCs, with k = 3 chosen by silhouette among 3–6.
- **Silhouette** about 0.30, so the groups form a gradient, not sharply separated clusters.
- **Output:** `PCA/results/dog_breed_segments.csv`.

**What the components mean**
- **PC1 (39%):**
  - High end: adoption rate, puppy share, mix share, longer stays. Cattle dogs, hounds and pointers sit here.
  - Low end: returns to owner, older age, owner-given name, transfers. Shih Tzu, Pomeranian, Lhasa Apso and Pekingese sit here.
- **PC2 (18%):**
  - High end: median stay, 30+ day share, repeat visits, sterilized at intake, euthanasia, returns to owner. American Bulldog, Staffordshire, Pit Bull and Akita sit here.
  - Low end: strays and puppies.

**The three segments** (statistics weighted by number of stays)

| Segment | Example breeds | Breeds / stays | Adoption | Return to owner | Median stay | 30+ days | Euthanasia |
|---|---|---|---|---|---|---|---|
| Common mixes, herding & working dogs | Labrador, Chihuahua, German Shepherd, Australian Cattle Dog, Dachshund, Border Collie | 44 / 45,583 | 53% | 23% | 5.7 d | 12% | 2% |
| Bully & large guardian breeds | Pit Bull, Boxer, Staffordshire, Rottweiler, American Bulldog, Chow Chow, Akita | 12 / 17,187 | 43% | 33% | 8.5 d | 23% | 5% |
| Small companion breeds & huskies | Siberian Husky, Miniature Poodle, Yorkshire Terrier, Shih Tzu, Maltese, Pug, Golden Retriever | 23 / 9,791 | 35% | 36% | 3.9 d | 4% | 2% |

- **The bully group is the "needs attention" group:** longest stays, highest euthanasia (5%), and the most repeat visits (22%).
- **The small-companion group's low adoption rate reflects owner reclaims, not poor outcomes.** These dogs have the shortest stays, are older (median 2.5 years), and 72% have an owner-given name.
- **Caveat:** breed labels are assigned by staff by eye and are unreliable, especially "Pit Bull". Mixes are counted under their first-listed breed.

## F2. Are the segments stable? (`02_segment_stability.ipynb`)

- **Resampling stays within each breed (300 repeats):**
  - median ARI 0.665 (5th–95th percentile 0.41–0.91);
  - 48 of 79 breeds keep their segment in ≥ 90% of repeats;
  - least stable: Rat Terrier 0.32, Vizsla 0.33, Mastiff 0.36, Harrier 0.37, Siberian Husky 0.49, Dalmatian 0.49, Chow Chow 0.54.
- **Dropping 20% of breeds:** median ARI 0.923 on the breeds that remain.
- **Settings:**
  - ≥ 100 stays: ARI 1.000 for 4–15 PCs, but 0.661 for only 2 PCs;
  - ≥ 200 stays: 0.923–1.000;
  - ≥ 50 stays (105 breeds): 0.48–0.92, which is unstable.
- **Method comparison** (bootstrap ARI / silhouette):
  - k-means: k=2 0.828 / 0.301; k=3 0.659 / 0.296; k=4 0.488 / 0.229;
  - Ward k=3: 0.561 / 0.297;
  - Gaussian mixture k=3: 0.245 / 0.105.
  - **k-means is the most reproducible; k = 2 is the most robust split** (small companions plus 3 bully breeds vs. everyone else).
- **Ward vs. k-means:** Ward agrees with k-means on 75 of 79 breeds (ARI 0.854). Boxer moves to common mixes; Beagle, Rat Terrier and Bull Terrier move to small companion.
- **Gaussian-mixture BIC:** 1533.3 at k=2 vs. 1535.6 at k=3.
- **Shrinkage:**

  | Setting | Breeds that move | ARI |
  |---|---|---|
  | m = 25 | 1 | 0.956 |
  | m = 100 | 3 | 0.897 |
  | m = 400 | 7 | 0.747 |
  | Stay-weighted k-means | 3 | 0.910 |

  At ≥ 50 stays with m = 100, 13 of the 26 extra breeds fall into the bully group.
- **Verdict:** the segment cores are reliable but the borders are not. Report per-breed stability.

## F3. Do the segments hold in a new year? (`03_temporal_and_usefulness.ipynb`)

- 35 of 79 breeds have ≥ 30 stays in 2022 (6,489 stays in total).
- **82.9% of those breeds (90.9% of their 2022 stays) keep their segment.**
- **Noise baseline:** resampling training years at 2022 sample sizes gives 88.4% (80.0–97.1%). So the observed agreement is consistent with noise, and there's no evidence that breeds changed segment.
- **Breeds that moved:**
  - Siberian Husky, Doberman, Alaskan Husky: small companion → common mixes;
  - Cairn Terrier, Rat Terrier: common mixes → small companion;
  - Belgian Malinois: common mixes → bully.
- **The whole dog population shifted** (training years → 2022): adoption 0.482 → 0.550; return to owner 0.275 → 0.167; 30+ day share 0.132 → 0.214; sterilized at intake 0.359 → 0.219; mixed breed 0.840 → 0.608; median stay 5.2 → 8.2 days.
  - The mean position moves −3.97 on PC4. Breeds keep their *relative* positions, but absolute coordinates don't carry over.

## F4. Are segments useful as model features? (`03_temporal_and_usefulness.ipynb`)

- We added the segment, or the breed's PC1–5 scores, to the tuned random forest and gradient boosting. Training rows used out-of-fold breed profiles, which match the full-data segment for 99.4% of rows.
- **Result: 11 of 12 changes have CIs including 0.**
- The one exception: random forest + PC scores, length-of-stay QWK +0.010 (+0.0001, +0.022). That's borderline after 12 tests.
- **Conclusion:** use segments to *describe* breeds, not as model features.

## F5. Animal-level dimension reduction (`04_animal_level_dimension_reduction.ipynb`)

- **Data:** 125,490 training stays × 250 encoded features.
- **Scaling fix:** standardize only the 8 numeric columns. The shared preprocessor also standardized rare 0/1 missing-value flags, which then dominated PC2.
- **Dimensionality:** 6 / 17 / 44 PCs explain 50 / 80 / 95% of the variance.
- **Components:** PC1 (15.9%) young cats vs. older dogs; PC2 (8.4%) shelter history; PC3 (7.5%) season and year.
- **Outcome information kept** (val macro-F1, balanced logistic regression):

  | Representation | Macro-F1 |
  |---|---|
  | PCA 2 / 5 / 10 / 20 / 40 / 80 components | 0.320 / 0.325 / 0.350 / 0.402 / 0.445 / 0.459 |
  | All 250 features | 0.468 |
  | LDA 2 / 3 components | 0.448 / **0.468** |

  - LDA, which is supervised, keeps all the information in 3 dimensions. PCA needs ~80.
- **2-D maps** (trustworthiness at 10 neighbors / 5-NN macro-F1):

  | Map | Trustworthiness | 5-NN macro-F1 |
  |---|---|---|
  | PCA | 0.809 | 0.341 |
  | t-SNE, perplexity 30 | 0.968 | 0.369 |
  | t-SNE, perplexity 100 | 0.967 | 0.359 |
  | Full features (reference) | 1.000 | 0.404 |

  - t-SNE organizes animals by species and age.
  - No 2-D map separates the outcomes.

## F6. Cats (`05_cat_segments.ipynb`)

- **Structure test (permutation tests, p = 0.0033):** coat color shows 12.6× the null spread, and coat pattern × age shows 135×.
- **The structure is age, not coat.** With age fixed, coat pattern adds only 1.9% of the spread.
- **Segments (pattern × age, k = 3):** extremely stable (ARI 0.999–1.000), but effectively age bands:

  | Segment | Stays | Adoption | Return to owner | Euthanasia | Median stay | 30+ days |
  |---|---|---|---|---|---|---|
  | Under 8 weeks | 23,030 | 0.508 | 0.003 | 0.028 | 9.8 d | 0.358 |
  | 2 months – 3 years | 20,863 | 0.475 | 0.058 | 0.037 | 5.4 d | 0.135 |
  | 3+ years | 7,098 | 0.413 | 0.176 | 0.095 | 8.1 d | 0.221 |

- **Black cats vs. same-age cats:** adoption **−1.8 points (95% CI −2.9 to −0.8)**; 30+ day share **+2.9 points (+2.0 to +3.7)**. Small but consistent, and an association.

**Caveats for the whole area**
- Labels are assigned by eye.
- The stay bootstraps ignore repeat visits (~16% of dog stays).
- 2022 samples are small.
- t-SNE distances aren't meaningful.

---

# Part G — Area 4: Photos (PetFinder)

Folder: `image_model/`. Full detail is in `image_model/FINDINGS.md`. Here is the essential version.

## G1. Setup

**Data and split**
- 14,993 listings and 58,311 photos; 14,652 listings have photos.
- 80/20 dev/holdout split, grouped by rescuer: 11,804 dev and 3,189 holdout listings. There are no dates, so no time split.

**Features per photo**
- **Technical:** resolution, brightness, contrast, sharpness, saturation, colorfulness, dark share, blown-out share.
- **Detection (Faster R-CNN):** number of pets and people, pet found, pet area, pet off-center.
- **CNN:** ResNet-18 embedding (512 numbers → 32 PCA components).

**Our photo-quality score**
- The mean percentile of 7 components: sharpness, resolution, contrast, exposure, no clipping, pet clarity, pet prominence.
- Equal weights, fixed before looking at outcomes. Score range 1–85, mean 50.

**Data checks**
- The detector finds a pet in 96% of photos, and a person appears in 14.6%.
- 25 identical photos appear in both dev and holdout. Removing the affected listings doesn't change results.

## G2. Good vs. bad photos: does quality matter? (`02`; poster section 3)

**Sample:** 11,527 dev listings with photos.

**Raw pattern:** not adopted after 100 days falls from 61% with 0 photos, to 32% with 1, to ~18% with 6+.

**Adjusted results** (controls for age, breed, health and more; rescuer-clustered errors)

| Exposure | Not adopted after 100 days: OR (95% CI) |
|---|---|
| Photo count, 2× | **0.83 (0.78–0.88)** |
| Quality score, +1 SD | 1.08 (1.02–1.15) |
| Quality without resolution | 1.01 (0.95–1.07) |
| Face visible (+1 SD, our classifier) | 0.97 (0.91–1.02) |
| Person in photo | 0.92 (0.77–1.10) |
| Pet detected | 0.92 (0.68–1.25) |

**In plain terms**
- **Photo count:** predicted "not adopted" is 32.3% with 1 photo vs. 25.8% with 4. Within the same rescuer, it's −1.3 points per doubling.
- **Speed:** photo count does **not** relate to adopted within 30 days (OR 0.99). More photos go with *eventual* adoption, not faster adoption.
- **Quality:** the small negative effect is mostly **resolution** (OR 1.15), which likely reflects camera or upload date. Without resolution there's no effect.
- **Conclusion:** post several photos. A "better" photo, as we measured it, didn't help.
- These are associations. Reverse causation is possible: photos may be added while a pet waits.

## G3. Predicting adoption speed (`03`, Kaggle-style)

**Method:** gradient boosting + QWK cut-points, 5-fold rescuer-grouped CV.

**Ablation (dev CV QWK)**

| Features | QWK |
|---|---|
| Metadata | 0.356 |
| + count | 0.362 |
| + quality + detection | 0.365 |
| + CNN | 0.390 |
| + all photo features | 0.396 |

- CNN vs. no CNN: **+0.028 (+0.015, +0.042)**.
- Quality and detection: CIs span 0.

**Models (dev CV QWK):** the average of random forest, extra trees and gradient boosting gets 0.409. Classifiers get lower QWK (0.33–0.35) but higher accuracy.

**Holdout (scored once):** average model **QWK 0.422 (0.377–0.457)**.
- All photo features vs. metadata + count: +0.049.
- Dogs 0.44, cats 0.38. Accuracy 0.36 vs. 0.28 for the majority class.

## G4. Training our own CNN (`04`)

**Ablation on fold 0**
- Frozen + trained head, full fine-tuning, and layer-4 fine-tuning; each with or without augmentation, cosine vs. constant learning rate, and 8 vs. 12 epochs.
- Chosen by inner validation: **frozen backbone + trained head, augmentation, cosine LR, 12 epochs**.
- Full fine-tuning overfit.

**Stacked into gradient boosting**
- Trained head: QWK 0.379 vs. 0.390 for frozen PCA, a difference of −0.012 (−0.024, +0.001): a tie.
- Layer-4 fine-tuned: 0.363.
- Holdout (second look): 0.425 vs. 0.422.

**What the CNN learned:** species (AUC 0.71) and age. Metadata explains 34% of its prediction.

## G5. Face-visibility classifier (`05`)

- **Trained by us:** logistic regression on frozen embeddings, using weak labels from Google Vision tags. AUC 0.891 against those labels.
- **Hand checks:** 90% of the lowest-ranked photos have no clear face. The weak labels miss many faces (11 of 13 weak negatives actually show one).
- **What it measures:** face visibility plus prominence. It correlates 0.40 with pet area.
- **Association with adoption:** none clear (OR 0.97 per SD). One within-rescuer result (p = 0.036) isn't robust among 8 tests.

## G6. Nested tuning (`06`)

- Honest tuned QWK 0.394 vs. 0.391 untuned: +0.002 (−0.009, +0.012).
- Notebook 03's "best of 15" (0.404) was optimistic.
- **Lesson:** tuning on the same folds you report inflates scores.

## G7. Where the CNN looks (`07`, CAM)

| | Predicted fastest fifth | Predicted slowest fifth |
|---|---|---|
| Cats | 63% | 23% |
| Median age | 2 months | 5 months |

- It looks at the animal itself: kittens and puppies are predicted "fast", adult dogs "slow".
- Standard Grad-CAM gave blank maps with a linear head, so we used exact signed CAM.

## G8. Supervised vs. PCA reduction of embeddings (`08`)

- One ridge-stacked feature gets QWK 0.399 vs. 0.390 for PCA 32: +0.008 (−0.003, +0.020), a tie.
- Number of PCA components (8 / 16 / 32 / 64): 0.383 / 0.388 / 0.390 / 0.381. 32 was fine.

## G9. Bottom line for photos

- **What helps:** more photos go with fewer pets left behind.
- **What doesn't:** photo quality, face visibility, people in the shot.
- **Why CNN features predict:** they recognize *what* the animal is (species, age), not how good the photo is.
- **Our own training:** every method (fine-tuning, a trained head, nested tuning, stacking) tied the frozen public model.

---

# Part H — Poster

Files:
- `writeup/poster/POSTER.md` (text)
- `writeup/poster/figures/` (figures)
- `writeup/poster/make_poster_figures.py` (rebuilds the figures)

## H1. Story in one breath

> From intake data we can predict where an animal will end up much better than guessing, and flag at-risk animals early. Stay length is harder because it depends on what happens during the stay. Breeds fall into three groups, with bully breeds staying longest. For listings, more photos go with fewer pets left behind, but a "prettier" photo doesn't help.

## H2. Figures

| File | Section | Shows |
|---|---|---|
| `fig0_overview.png` | Data & approach | Two datasets → 4 areas → tool; time split |
| `fig1_test_results.png` | 1 · Outcome & stay | Accuracy vs. macro-F1; baseline, random forest, gradient boosting (test, 95% CI) |
| `fig2_los_drivers.png` | 1 · Outcome & stay | Grouped permutation importance (age dominates) |
| `fig3_breed_segments.png` | 2 · Breeds | 79 breeds on adoption % vs. 30+ day %, colored by segment |
| `fig7_good_vs_bad_photos.png` | 3 · Photos | Top- and bottom-scored cover photos |
| `fig8_photo_traits.png` | 3 · Photos | Adjusted odds of not being adopted for each photo trait |
| `fig4_photo_ablation.png`, `fig5_cnn_training.png`, `fig6_gradcam.png` | Backup / paper | Adoption-speed prediction, CNN training, CAM |

## H3. Talking points

- **"Why macro-F1 and not accuracy?"**
  - Most animals are adopted, so always guessing "adopted" is already 65% accurate.
  - Macro-F1 scores every outcome equally: guessing gets 0.20, and our models get 0.52.
- **"Which model is best?"**
  - They tie on macro-F1.
  - Gradient boosting is more accurate (72%). The random forest catches more rare outcomes: 77% vs. 57% of owner returns, and 27% vs. 11% of at-risk animals.
- **"How would a shelter use this?"**
  - As an early-warning list. Reviewing the riskiest 10% of intakes would catch about half of at-risk animals.
  - It's a flag for attention, not a decision.
- **"Why is length of stay so hard?"**
  - Even giving the model the eventual outcome barely helps (accuracy 0.53 → 0.60).
  - Stays depend on medical holds, foster availability and adopter timing.
- **"Why does the at-risk flag miss dogs?"** Dog euthanasia is often behavioral, and those dogs look normal at intake.

## H4. Likely questions and honest answers

- **"A paper reports 91% accuracy. Why so much lower?"**
  - It used time in shelter as an input (leakage), a random split, and no baseline or macro-F1.
  - Its own learning curves show about 72% validation accuracy.
- **"Do better photos cause faster adoption?"**
  - We can't say "cause"; these are associations.
  - We found no benefit from quality. Photo count goes with eventual adoption, but rescuers may add photos while a pet waits.
- **"Is the at-risk model fair?"**
  - It flags cats far better than dogs (test recall 43% vs. 6%). We report this as a key limitation.
- **"Did you just use pretrained models?"**
  - We tuned 10 model types, fine-tuned and trained CNN heads, trained our own face classifier with weak supervision, and used nested CV.
  - Honest result: our training tied the frozen public CNN.
- **"Is the photo-quality score valid?"**
  - It's a formula that looks right by eye. Human ratings are being collected to validate it (Part M).
- **"Why not merge the datasets?"**
  - They are different animals in different countries. Austin has no photos, and PetFinder has no Austin outcomes.
- **"Is `has_name` leaky?"**
  - Possibly: the name field is one value copied onto all of an animal's records.
  - We kept it (a team decision) and report results without it: outcome macro-F1 0.519 → 0.499.

---

# Part I — Decisions, mistakes and bugs (what we learned)

## I1. Team decisions

- **`has_name` kept as a feature.**
  - Leakage evidence: the Name field is one current value copied onto every record of an animal, and among strays 93.5% of those returned to owner have a name vs. 16% of those transferred.
  - We report results with and without it.
- **One combined dog + cat model** (Part D4).
- **Bayesian forecasting dropped.**
- **Euthanasia presented as "at-risk / needs attention".**
- **Light-to-medium tuning:** 10–25 candidates and one inner validation year.
- **Poster photo section reframed** from "predicting adoption speed" to "good vs. bad photos".
- **Poster breed figure** redrawn on real percentages instead of abstract PCs.

## I2. Bugs we hit and fixed (useful lessons)

| Problem | Cause | Fix |
|---|---|---|
| Naive join produced 47,346 extra rows | Many-to-many merge on animal ID | `merge_asof` to the most recent intake |
| `SimpleImputer` crashed | pandas string NA type | Cast to object dtype |
| Feature names came out as integers | `RareLevelGrouper.get_feature_names_out` | Use `input_features` |
| `MLPClassifier(early_stopping=True)` crashed on string labels | scikit-learn 1.7 bug | `utils.SafeMLPClassifier` wrapper |
| Notebook rebuild dropped a cell | Off-by-one slice | Fixed the slice |
| Python crashed (segfault) | PyTorch and scikit-learn OpenMP clash | Import torch first; keep CNN and gradient boosting in separate processes |
| Object detections changed with batch size | Faster R-CNN batch padding | Run one image at a time |
| PC2 was dominated by rare 0/1 flags | Shared preprocessor standardized indicator columns | Standardize only the 8 numeric columns |
| Grad-CAM maps blank for "fast" photos | ReLU on a linear head | Exact signed CAM |
| Notebook 08 crashed (`n_components=32 … 1`) | Feature named `emb_ridge` was routed to PCA (prefix `emb_`) | Renamed it `ridge_emb_pred` |

## I3. Claims we corrected

- **"Cats are harder for every model."** Wrong. It was corrected in `length_of_stay/13` and the context file; the species gap isn't stable.
- **"Top Kaggle entries reach about 0.45 QWK."** This came from memory and is not verified. Check the leaderboard before citing it.
- **Mixed-model numbers on the poster.** The poster first mixed gradient-boosting accuracy (72%) with random-forest recalls. It now labels each.

## I4. Methodology lessons

- Always show a baseline, and prefer macro-F1 or QWK under imbalance.
- Choose settings on validation data only. Picking the best of many on the reporting folds inflates scores; nested CV shows by how much.
- Split by time and by animal or rescuer. Random row splits leak.
- Report CIs and paired differences. Many "improvements" were inside the noise.
- Write down the analysis plan before looking at outcomes, and label post-hoc analyses as such (we did this for resolution and the face test).

---

# Part J — Limitations (for the paper)

**Predictability**
- Length of stay is weakly predictable at intake (R² 0.22), so present it as a risk flag.

**At-risk flag**
- Low precision (11–16% in the screen).
- Worse on test than on val.
- Much weaker for dogs (recall 0.06).
- **Not calibrated:** don't show its scores as percentages.

**`has_name`**
- Possible leakage, discussed in I1.

**Test set**
- Scored once, but the EDA saw all years.
- Returning animals aren't covered.

**Tuning**
- Light: one inner year and 10–25 candidates.

**Not done**
- Probability calibration.
- Survival analysis for censored stays.
- A binary 30+ day model.

**Breed labels**
- Staff guesses; "Pit Bull" is especially unreliable.

**Breed segments**
- Borders are unstable.
- Useless as model features.

**PetFinder**
- Malaysia around 2018, so results may not transfer to Austin.
- No dates, so no time split, and resolution can't be separated from upload time.
- A single holdout, looked at twice (the second time labeled).
- The quality score is not human-validated yet.
- The face hand-labels come from a single rater.
- All photo effects are associations; reverse causation is possible.

**Dashboard**
- Currently uses historical baselines, not the trained models (to be updated).

---

# Part K — Related work

**Thakur, Chauhan & Pundir (ICACCTech 2024), "Machine Learning Model To Predict the Pet Adoption Likelihood"** (DOI 10.1109/ICACCTech65084.2024.00125)
- Reports AdaBoost at 91.54%, SVM 88% and logistic regression 87%.
- A cautionary example:
  - a ~2,008-row Kaggle file covering cats, dogs, birds and rabbits (check whether it's synthetic before saying so in print);
  - **"time in shelter" used as a feature** (leakage);
  - an inconsistent target;
  - its own learning curves show about 0.67–0.72 validation accuracy;
  - a random split, label-encoded categories, no baseline.

**"Parte's work"**
- Cited inside Thakur et al.: Austin outcomes, XGBoost, 65.33% accuracy, split not described.
- Find and cite the original, or drop it.

**Bradley & Rajendran (2021), BMC Veterinary Research**
- A two-phase approach to predicting length of stay and shelter allocation.

**IEEE 10019608, "Predicting Animal Shelter Pet Adoption Times and Feature Importance Analysis using CatBoost"**
- Austin 2013 to Jul 2022, binary adoption time (<15 vs. >15 days).
- Check its split before comparing.

**PetFinder.my Adoption Prediction (Kaggle)**
- The competition metric is QWK.
- Our numbers aren't comparable to the leaderboard (different split).

**Methods to cite:**
- ResNet (He et al., CVPR 2016)
- Faster R-CNN (Ren et al., NeurIPS 2015)
- CAM (Zhou et al., CVPR 2016)
- Grad-CAM (Selvaraju et al., ICCV 2017)
- scikit-learn (Pedregosa et al., JMLR 2011)
- t-SNE (van der Maaten & Hinton, JMLR 2008)

Get exact BibTeX from Google Scholar or the publishers; never reconstruct it from memory.

---

# Part L — Repo map and how to rerun

```
adoptionML/
├── README.md                 project plan, conventions, pitfalls
├── utils.py                  ALL shared code: Austin pipeline, splits, preprocessing, metrics,
│                             tuning, permutation importance, PetFinder features, quality score,
│                             CutpointRegressor, petfinder_preprocessor
├── data/                     raw CSVs (intakes.csv, outcomes.csv), petfinder/, processed/ caches
├── eda/                      EDA.ipynb, austindataprocessing.ipynb, imagedata.ipynb, figures/
├── outcome_pred/             01 baseline … 11 MLP, 12 compare, 13 analysis; results/
├── length_of_stay/           01 baseline … 11 MLP, 12 compare, 13 dogs vs cats, 14 importance; results/
├── final_evaluation/         01_test_set_evaluation.ipynb; results/
├── PCA/                      01 breed PCA, 02 stability, 03 temporal & usefulness,
│                             04 animal-level reduction, 05 cats; pca_helpers.py; FINDINGS.md; results/
├── image_model/              01 photo features, 02 photo effects, 03 adoption-speed models,
│                             04 CNN fine-tuning, 05 face classifier, 06 nested tuning, 07 CAM,
│                             08 embedding stacking; extract_features.py; finetune_cnn.py;
│                             rating/ (photo-rating study); FINDINGS.md; results/; runs/
├── dashboard/app.py          Streamlit dashboard (to update)
└── writeup/                  PROJECT_CONTEXT.md (web-Claude briefing), PROJECT_HANDBOOK.md (this),
                              poster/ (POSTER.md, figures/, make_poster_figures.py)
```

**Conventions** (README)
- Shared code lives in `utils.py`.
- Notebooks are named `NN_verb_noun.ipynb`.
- Use relative paths and `SEED = 42`.
- Report macro-F1 plus per-class precision and recall, QWK for ordinal targets, and a baseline first.

**Rerun order**
1. `eda/austindataprocessing.ipynb` builds the Austin episodes cache.
2. `outcome_pred/` and `length_of_stay/` notebooks, in number order.
3. `final_evaluation/01` (do not rerun to "improve" results; the test set is scored once).
4. `PCA/01` → `05`. Notebook 03 takes ~25–30 min and 04 ~10–15 min. Add `--ExecutePreprocessor.timeout=7200` when running from the command line.
5. `python image_model/extract_features.py` (once), then `finetune_cnn.py` (for 04), then `image_model/01` → `08`.
6. `python writeup/poster/make_poster_figures.py` rebuilds all poster figures.

**Gotchas**
- Import torch before scikit-learn in any process that uses both.
- `data/` is in `.gitignore`, but `data/intakes.csv` and `data/outcomes.csv` were committed before that rule. They are open data, just bulky.
- Notebooks 01, 05 and 07 in `image_model/` contain Kaggle photos in their outputs. Clear the outputs if the repo is public.

---

# Part M — Open items and future work

## M1. Before presenting

- Fill in the authors and instructor on the poster.
- Verify reference titles and years.
- Cite or drop "Parte's work".
- Clear notebook photo outputs if the repo is public.

## M2. Before submitting the paper

- Bring `PROJECT_CONTEXT.md` up to date from this handbook (for web Claude).
- Write the limitations section from Part J.
- Get real BibTeX.
- Merge the `image_models` branch into `main`.
- Trim README items we dropped (Bayesian forecasting).

## M3. Photo-rating study (validation, then a learned quality score)

**Why:** the poster's photo claims rest on our formula-based quality score. Human ratings test whether it measures what people mean by a good photo.

**Tool:** `image_model/rating/`
- `make_rating_sheet.py` builds `rate_photos.html`, a local page with photos embedded. Don't commit it.
- `manifest.csv` maps items to photos and holds their hidden scores.

**Sample**
- 200 cover photos, one per listing, exact duplicates removed.
- 20 from each tenth of our quality score, so the whole range is covered, then shuffled.
- Raters never see the scores.

**Rubric:** judge the *photo*, not the pet.
- **Good:** clear, in focus, well lit, pet prominent.
- **Okay:** usable with one flaw.
- **Bad:** dark, blurry, tiny, hidden, or not a pet photo.
- **Can't tell:** excluded.

**Second rater:** someone else rates items 1–50 independently. Agreement is measured with Cohen's kappa.

**Analysis plan** (written before seeing the ratings)
1. **Validation:** Spearman correlation between our score and human ratings, plus mean score by rating. Rater agreement is the ceiling.
2. **Supervised learned score:** logistic regression on frozen ResNet-18 embeddings + handcrafted features, trained on the human labels, evaluated with grouped CV on the labeled photos.
3. **Semi-supervised:** add the ~58k unlabeled photos with self-training (`SelfTrainingClassifier`) and/or label spreading. Compare against (2) on the same labeled CV folds: unlabeled photos are added only to training.
4. **Re-test the photo effects:** rerun the notebook-02 regression using the best learned "human-like quality" score. Does a good photo, as judged by people, relate to adoption?
5. **Report honestly:** semi-supervised learning often helps only a little with good pretrained embeddings. A tie is still a valid result.

**Results (done: `image_model/09_photo_ratings.ipynb`; full tables in `image_model/FINDINGS.md` §9)**
- **Validation:** Spearman 0.34 between the formula score and the human rating.
  - Mean formula score: bad 45, okay 51, good 55.
  - Best component: "pet clearly visible" (0.38). Sharpness: about 0.
- **Supervised:** no learned model beat the formula on ranking.
  - Best learned model: Spearman 0.33 vs. 0.34 for the formula.
  - Macro-F1 was slightly better: 0.38 vs. 0.33.
- **Semi-supervised:** no reliable gain.
  - Self-training changed results by ±0.01 (about 1,760 photos pseudo-labeled).
  - Label spreading hurt ranking.
- **Re-test:** the learned human-like score shows no association with adoption.
  - OR for not adopted: 1.00 [0.94, 1.07]. Within rescuer: +0.6 pp [−0.7, +1.8].
  - Photos: still OR 0.83 per doubling.
- **Still open:** a second rater for items 1–50, to get Cohen's kappa.

## M4. Future work (paper)

- Calibrate the at-risk probabilities.
- A binary 30+ day long-stay model.
- Survival analysis for censored stays.
- Time-series CV across several years for tuning.
- Behavior notes or foster capacity as features, which would help with dog at-risk cases and transfers.
- Connect the trained models to the dashboard.

---

# Part N — Paper outline and where the material lives

| Paper section | Use | Source |
|---|---|---|
| 1. Introduction | B1; poster story H1 | this file |
| 2. Related work | Part K (incl. the leakage critique) | this file; `writeup/PROJECT_CONTEXT.md` §8 |
| 3. Data | B2–B4 | `eda/`, `utils.build_austin_episodes` |
| 4. Methods | B3 (episodes, leakage, split, censoring), A (metrics), C2/D3 (tuning), F1, G1 | notebooks per area |
| 5.1 Outcome | C2, C3, E1–E4 | `outcome_pred/12`, `13`; `final_evaluation/` |
| 5.2 Length of stay | D1–D5, E1, E3 | `length_of_stay/12`, `13`, `14` |
| 5.3 Breed segments | F1–F6 | `PCA/FINDINGS.md` |
| 5.4 Photos | G1–G9 | `image_model/FINDINGS.md` |
| 6. Discussion & limitations | J, I4 | this file |
| 7. Future work | M3, M4 | this file |
