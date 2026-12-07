# Image model findings (PetFinder)

This file collects the results of notebooks 01–08 in `image_model/`. Every number comes from a saved notebook output or from `results/*.csv`.

## About the dataset

PetFinder.my is a Kaggle dataset of Malaysian adoption listings from about 2018. It is separate from Austin, and the two datasets are never merged.

| Property | Value |
|---|---|
| Listings | 14,993 |
| Photos | 58,311 |
| Listings with at least one photo | 14,652 |

**Target: `AdoptionSpeed`**

| Value | Meaning |
|---|---|
| 0 | Adopted the same day |
| 1 | 1–7 days |
| 2 | 8–30 days |
| 3 | 31–90 days |
| 4 | Not adopted after 100 days |

**Split**
- 80% development ("dev", 11,804 listings) and 20% holdout (3,189 listings), with all of a rescuer's listings on the same side.
  - The split uses `StratifiedGroupKFold` grouped by `RescuerID`, so one rescuer's listings never appear on both sides.
  - `RescuerID` is used only for this grouping, never as a feature.
- There are no dates, so a time split isn't possible.
- Dev is used for all modeling choices and the photo-effect analyses.
- The holdout was scored once in notebook 03. Notebook 04 looked at it a second time, which we label as such.

**Running the code**
- Features are extracted once with `extract_features.py` and the CNN is trained with `finetune_cnn.py`.
- Each notebook reads cached files from `data/processed/`.
- PyTorch must be imported before scikit-learn; otherwise an OpenMP clash crashes the process.
- The object detector runs one image at a time, because batching changed its detections.

---

## 1. Photo features and the quality score (`01_photo_features.ipynb`)

**Features per photo**

| Group | Features |
|---|---|
| Technical | megapixels (resolution), aspect ratio, brightness, contrast, sharpness (Laplacian), saturation, colorfulness, share of very dark pixels, share of blown-out pixels |
| Detection (Faster R-CNN MobileNet, COCO classes) | number of pets, number of people, pet found, pet confidence, pet area (share of the frame), how far the pet sits from the center |
| CNN embedding | 512 numbers from an ImageNet ResNet-18, averaged over a listing's photos. The models use 32 PCA components of it. |

**What the detector finds**
- It finds a pet in 96% of dev photos.
- The misses we inspected are pets being held, caged pets and newborns.
- A person appears in 14.6% of dev photos.
- It detects whole animals, not faces.

**Duplicate photos**
- 801 image files are shared by more than one listing, and 111 by more than one rescuer.
- 25 identical photos appear in both dev and holdout despite the rescuer grouping.
- Dropping the 15 affected holdout listings leaves the holdout score unchanged (QWK 0.416 vs. 0.417).

**Photo-quality score**
- The score is the mean percentile (0–100) of seven components with equal weights: sharpness, resolution, contrast, exposure, no clipping, pet clarity and pet prominence.
- The weights were fixed before looking at any adoption outcome.
- The reference percentiles are fit on dev photos only (`results/quality_reference.json`).
- Across 45,455 dev photos the score has mean 50.0, SD 11.1 and range 1.1–84.6.
- Each component correlates 0.24–0.57 (Spearman) with the overall score. Contrast and no-clipping correlate −0.62 with each other.
- By eye, the 12 lowest- and 12 highest-scoring photos look sensible (`quality_low.png`, `quality_high.png`). The score is **not validated against human ratings**.

**Raw (unadjusted) patterns in dev**

| Photos in listing | Listings | Adopted ≤ 30 days | Not adopted |
|---|---|---|---|
| 0 | 277 | 27.1% | 61.4% |
| 1 | 2,370 | 49.2% | 32.3% |
| 2 | 2,008 | 50.1% | 30.3% |
| 3 | 2,024 | 51.8% | 28.9% |
| 4–5 | 3,220 | 53.1% | 26.2% |
| 6–10 | 1,360 | 52.1% | 17.6% |
| 11+ | 545 | 48.4% | 18.5% |

- Cover-photo quality, lowest fifth to highest fifth: adopted ≤ 30 days falls from 55.1% to 45.0%, and not adopted rises from 24.5% to 30.9%.
- These raw patterns are tested with controls in notebook 02.

## 2. Do photo count and quality matter? (`02_photo_effects.ipynb`)

**Sample:** 11,527 dev listings with at least one photo, from 4,300 rescuers.

**Outcomes:** adopted within 30 days (`AdoptionSpeed ≤ 2`) and not adopted after 100 days (`= 4`).

**Methods**
1. **Logistic regression, unadjusted and adjusted.** Standard errors are clustered by rescuer.
   - Controls: species × log age, age², breed (≥ 100 listings, otherwise "other"), purebred, gender, color, size, fur length, vaccinated, dewormed, sterilized, health, log quantity, paid fee, has name, log description length, and state.
2. **Within-rescuer comparison.** A linear model with rescuer fixed effects on 8,623 listings from 1,396 rescuers with 2+ listings. It compares listings by the same person, which removes rescuer-level confounding.

**Exposures:** photo count (per doubling), cover-photo quality (per SD), a person in the cover photo, and a pet detected in the cover photo.

**Adjusted results** (odds ratio with 95% CI; within-rescuer change in percentage points)

| Exposure | Not adopted: OR | Not adopted: within rescuer | Adopted ≤ 30 d: OR | Adopted ≤ 30 d: within rescuer |
|---|---|---|---|---|
| Photo count, 2× | **0.83 (0.78–0.88)** | **−1.3 (−2.4, −0.2)** | 0.99 (0.94–1.05) | −2.8 (−4.8, −0.8) |
| Quality, +1 SD | 1.08 (1.02–1.15) | +2.3 (+1.2, +3.3) | 0.91 (0.86–0.97) | −2.6 (−4.3, −0.8) |
| Person in photo | 0.92 (0.77–1.10) | −2.4 (−5.0, +0.2) | 1.01 (0.88–1.16) | +1.3 (−2.7, +5.4) |
| Pet detected | 0.92 (0.68–1.25) | −3.2 (−8.1, +1.6) | 1.15 (0.88–1.52) | +2.7 (−5.1, +10.5) |

**Adjusted predicted shares**
- Not adopted: 32.3% with 1 photo vs. 25.8% with 4 photos.
- Not adopted: 26.0% with quality −1 SD vs. 28.5% with quality +1 SD.
- Adopted ≤ 30 days: 51.4% vs. 51.2% (1 vs. 4 photos).

**Photo count in bins** (adjusted OR of not adopted vs. 1 photo)

| Photos | OR (95% CI) |
|---|---|
| 2 | 0.86 (0.72–1.02) |
| 3 | 0.86 (0.71–1.04) |
| 4–5 | 0.74 (0.62–0.89) |
| 6–10 | 0.47 (0.37–0.58) |
| 11+ | 0.50 (0.36–0.71) |

**Which quality components drive it** (exploratory; added after seeing the result)
- Resolution has OR 1.15 (1.08–1.23) for not adopted, and it stays that size with all components in the model together.
- Sharpness has OR 1.08 one at a time, but it is not significant alongside the others.
- Pet prominence has OR 0.94 (0.89–1.00), borderline.
- The others are near 1.
- Without resolution, the quality score shows no adjusted association: OR 1.01 (0.95–1.07). The within-rescuer estimate stays +1.2 points (+0.2, +2.2).

**Takeaways**
- More photos go with eventual adoption, but not with faster adoption.
- There is no evidence that a better-quality photo helps.
- The small negative association is mostly resolution, which likely reflects camera, upload date or site resizing. There are no dates to check this.
- These are associations, not causes. `PhotoAmt` is recorded at data collection, so rescuers may have added photos while a pet waited (reverse causation).

## 3. Predicting AdoptionSpeed (`03_adoption_speed_models.ipynb`)

**Setup**
- **Metric:** quadratic weighted kappa (QWK), the Kaggle competition metric. Accuracy and macro-F1 are also reported.
- **Validation:** 5-fold CV on dev, grouped by rescuer and stratified.
- **Method:** a regressor predicts a number from 0 to 4. "Cut-points" learned on inner out-of-fold predictions turn it into classes, which optimizes QWK (`utils.CutpointRegressor`).
- **CIs:** a paired bootstrap over rescuers (1,000 resamples).

**Ablation** (gradient boosting, same folds, dev CV)

| Features | QWK | Accuracy | Macro-F1 |
|---|---|---|---|
| Majority class | 0.000 | 0.281 | 0.088 |
| Photo count only | 0.029 | 0.263 | 0.149 |
| Quality + detection only | 0.142 | 0.281 | 0.234 |
| CNN only | 0.288 | 0.324 | 0.272 |
| Metadata (pet details) | 0.356 | 0.345 | 0.290 |
| Metadata + photo count | 0.362 | 0.353 | 0.296 |
| + quality | 0.360 | 0.353 | 0.291 |
| + detection | 0.361 | 0.350 | 0.291 |
| + quality + detection | 0.365 | 0.357 | 0.298 |
| + CNN | 0.390 | 0.358 | 0.293 |
| + all photo features | 0.396 | 0.358 | 0.297 |

**Changes in QWK vs. metadata + count**

| Added | ΔQWK (95% CI) |
|---|---|
| Quality | −0.002 (−0.017, +0.012) |
| Detection | −0.001 (−0.011, +0.008) |
| Quality + detection | +0.003 (−0.012, +0.017) |
| CNN | **+0.028 (+0.015, +0.042)** |
| All photo features | **+0.033 (+0.017, +0.050)** |
| Photo count (vs. metadata) | +0.007 (−0.002, +0.015) |

**Model comparison** (all features, dev CV QWK)

| Model | QWK |
|---|---|
| Average of random forest, extra trees and gradient boosting | **0.409** |
| Gradient boosting + cut-points | 0.396 |
| Random forest + cut-points | 0.388 |
| Ridge + cut-points | 0.373 |
| Extra trees + cut-points | 0.368 |
| Gradient-boosting classifier | 0.347 |
| Logistic-regression classifier | 0.331 |

The classifiers have higher accuracy (0.38) but lower QWK. Cut-points trade accuracy for the ordinal metric.

**Tuning:** 15 random candidates on the same CV. The best has QWK 0.404, which is optimistic because it is the maximum of 15. Settings: learning rate 0.035, 250 iterations, 31 leaves, min leaf 80, L2 10.

**Holdout** (scored once; models fixed beforehand)

| Model | QWK (95% CI) |
|---|---|
| Majority class | 0.000 |
| Gradient boosting: metadata | 0.352 (0.307–0.396) |
| Gradient boosting: metadata + count | 0.367 (0.321–0.407) |
| Gradient boosting: all photo features | 0.416 (0.371–0.452) |
| **Random forest / extra trees / gradient boosting average: all** | **0.422 (0.377–0.457)** |

- All photo features vs. metadata + count on the holdout: +0.049 (+0.022, +0.075).
- Holdout QWK is 0.44 for dogs and 0.38 for cats. Accuracy is only 0.36 (majority class 0.28).
- This is not comparable to the Kaggle leaderboard: different split, private test labels.

**Interpretation:** the CNN embeddings carry the photo signal. They likely encode breed, age and appearance, so this is **not** evidence that photo quality matters.

## 4. Training our own CNN (`04_finetune_cnn.ipynb`, `finetune_cnn.py`)

**Setup**
- ImageNet ResNet-18, retrained to predict `AdoptionSpeed` (0–4) as regression with Smooth-L1 loss.
- Inputs are 160 px crops from a 176 px cache. Optimizer AdamW, up to 8 epochs (12 for one follow-up).
- Early stopping uses listing-level Spearman correlation on an inner 10% rescuer split.

**Ablation** (fold 0, chosen by inner validation only)

| Variant | Inner-val Spearman | Fold-0 outer Spearman | Minutes |
|---|---|---|---|
| Frozen backbone, augmentation, cosine LR, 12 epochs (**chosen**) | **0.350** | 0.266 | 2.8 |
| Frozen, augmentation, cosine LR | 0.348 | 0.261 | 3.2 |
| Layer 4 unfrozen, augmentation, cosine LR | 0.343 | 0.269 | 2.1 |
| Layer 4 unfrozen, lower LR 3e-5 | 0.329 | 0.296 | 2.4 |
| Fully fine-tuned, no augmentation | 0.312 | 0.259 | 4.2 |
| Fully fine-tuned, augmentation, cosine LR | 0.307 | 0.276 | 5.1 |
| Fully fine-tuned, augmentation, constant LR | 0.301 | 0.314 | 3.1 |

- Full fine-tuning overfit: lowest training loss (0.42) but the worst inner validation.
- Augmentation and a cosine schedule helped slightly.
- Selection used inner validation only. Some variants score higher on the outer fold, but choosing by that would leak the evaluation fold into the decision.
- On all 5 folds, the chosen model's out-of-fold listing Spearman is 0.274 (the layer-4 secondary: 0.277). Inner-val Spearman varies by fold from 0.22 to 0.35.

**Stacking into gradient boosting** (dev CV)
- Each listing gets the mean, maximum and cover-photo CNN predictions, made out-of-fold.

| Features | QWK (95% CI) |
|---|---|
| Metadata + count | 0.362 |
| + frozen CNN (PCA 32, notebook 03) | 0.390 (0.364–0.417) |
| + trained-head CNN | 0.379 (0.348–0.406) |
| + layer-4 fine-tuned CNN | 0.363 |
| All photo features | 0.396 |
| All photo features + trained-head CNN | 0.391 |
| Trained-head CNN only | 0.218 |

- Trained head vs. frozen: −0.012 (−0.024, +0.001), a tie.
- Trained head vs. no CNN: +0.016 (+0.005, +0.029).

**Holdout, second look** (models fixed before looking)
- Average model: 0.422 → 0.425 with the trained head (+0.003, −0.009 to +0.016).
- Gradient boosting: 0.416 → 0.414.

**What the CNN signal is**
- Its prediction separates cats from dogs with AUC 0.71.
- It correlates with age (Spearman 0.22) and with being mixed-breed (Spearman with purebred −0.28).
- Listing metadata explains 34% of its variance.

**Takeaway:** training our own CNN, from head-only up to full fine-tuning, did not beat the frozen public features. With about 15k listings it mostly overfits.

## 5. Visible face: a weakly supervised classifier (`05_face_visibility.ipynb`)

**Weak labels:** "face visible" if Google Vision, in PetFinder's metadata, tagged any of snout, whiskers, eye, nose, ear, face, mouth or head. 82% of photos are weak positives.

**Model:** L2 logistic regression on frozen ResNet-18 embeddings, with out-of-fold probabilities from 5 rescuer-grouped folds. AUC against the weak labels: **0.891**.

**Hand checks** (one rater, criterion fixed in advance)
- Sample A, 96 random photos: 79 face, 4 no face, 13 unclear.
  - Weak positives were right 68 of 70 times.
  - 11 of 13 weak negatives actually showed a face, because Vision keeps only about 10 tags.
- Sample B, 48 photos from the 400 lowest-probability photos: 36 of 40 judged (90%) show no clear face; 8 were unclear.

**What it measures:** face visibility mixed with pet prominence. It correlates 0.40 with pet area, so low scores are small, distant, caged or collage pets.

**Association** (pre-specified, same controls as notebook 02)
- Not adopted: OR 0.97 per SD (0.91–1.02).
- Bottom decile: OR 1.07 (0.91–1.26).
- Adopted ≤ 30 days: OR 1.00 (0.96–1.05).
- Within rescuer: −1.0 point (−2.0, −0.1; p = 0.036). With 8 estimates, this single result isn't robust.
- **Conclusion: no clear association.**

## 6. Nested cross-validation (`06_nested_tuning.ipynb`)

**Why:** notebook 03 picked the best of 15 settings on the same folds it reported, which biases its score upward.

**Method:** each outer fold runs its own search (10 candidates, inner rescuer-grouped 3-fold CV) on its training part only.

**Result**

| Model | QWK |
|---|---|
| Nested-tuned | 0.394 |
| Fixed default settings | 0.391 |

- Difference: +0.002 (−0.009, +0.012).
- Notebook 03's non-nested "best of 15" was 0.404, which shows the optimism.
- Four of five folds chose the same settings: learning rate 0.035, 250 iterations, 8 leaves, min leaf 80, L2 10, max features 0.5.

**Takeaway:** tuning adds essentially nothing here, and an honest (nested) estimate is lower than the naive one.

## 7. Where the CNN looks: class activation maps (`07_gradcam.ipynb`)

**Method:** the chosen model (frozen ResNet-18 + linear head) decomposes exactly into class activation maps (CAM, Zhou et al. 2016).
- Standard Grad-CAM gave blank maps for "fast" photos, because of its ReLU on a linear head, so we used the signed exact maps.

**By predicted quintile** (7,814 fold-0 held-out photos)

| | Predicted fastest | Predicted slowest |
|---|---|---|
| Cats | 63% | 23% |
| Median age | 2 months | 5 months |
| Pet area | 0.50 | 0.42 |
| Person in photo | 12% | 18% |
| Sharpness | 5.6 | 6.4 |

**What the maps show**
- The signal is mostly global: kittens and puppies are predicted "fast", adult dogs "slow".
- Within a photo, the evidence sits on the animal more than the background.
- There is a center bias even on a photo of a document, so the maps partly reflect the architecture.

**Limit:** this shows what the model uses, not what adopters respond to. The examples are hand-picked extremes.

## 8. Supervised embedding reduction vs. PCA (`08_embedding_stacking.ipynb`)

**Ridge stacking:** a ridge regression from the 512-d embedding to `AdoptionSpeed`, fit inside each outer fold.
- The penalty is chosen by inner grouped CV; α = 5,623 in all folds.
- The out-of-fold prediction becomes one feature, with Spearman 0.329 to `AdoptionSpeed`.

| Features (gradient boosting, dev CV) | QWK (95% CI) |
|---|---|
| Metadata + count | 0.362 |
| + PCA 32 (notebook 03) | 0.390 (0.364–0.417) |
| **+ ridge-stacked embedding** | **0.399 (0.373–0.424)** |
| + PCA 32 + ridge-stacked | 0.387 |
| All photo features | 0.396 |
| All photo features + ridge-stacked | 0.390 |

- Ridge-stacked vs. PCA 32: +0.008 (−0.003, +0.020), a tie.
- One supervised feature does as well as 32 unsupervised components.

**Number of PCA components** (optimistic: scored on the same folds)

| Components | QWK |
|---|---|
| 8 | 0.383 |
| 16 | 0.388 |
| 32 | 0.390 |
| 64 | 0.381 |

32 was a reasonable choice.

**Bug we hit:** the stacked feature was first named `emb_ridge`. `utils.petfinder_preprocessor` sends every column starting with `emb_` to PCA, so the run crashed. Renaming it to `ridge_emb_pred` fixed it.

---

## 9. Human photo ratings: validation, supervised and semi-supervised (`09_photo_ratings.ipynb`)

**Setup**
- 200 cover photos, 20 from each tenth of the formula score, rated blind as good / okay / bad by one rater: 93 good, 61 okay, 46 bad.
- Models are evaluated with 5 × 5-fold CV grouped by rescuer.

**Validation**

| Rating | Mean formula score |
|---|---|
| bad | 44.8 |
| okay | 50.5 |
| good | 54.9 |

- Overall Spearman: 0.34 (p < 0.001).
- Best component: pet clearly visible (detector confidence), 0.38. Worst: sharpness, 0.02.
- People judge "can I see the animal" more than technical polish.

**Learning a score from the ratings** (held-out mean over 25 folds; fold SD ≈ 0.10–0.16)

| Model | Spearman | Macro-F1 | Accuracy |
|---|---|---|---|
| Formula score (no learning) | 0.342 | 0.326 | 0.473 |
| Handcrafted + detector, supervised | 0.259 | 0.264 | 0.450 |
| Embedding (PCA 32), supervised | 0.255 | 0.345 | 0.471 |
| Handcrafted + embedding, supervised | 0.333 | 0.378 | 0.475 |
| Handcrafted + embedding, self-training (+5,000 unlabeled) | 0.323 | 0.390 | 0.483 |
| Handcrafted + embedding, label spreading | 0.184 | 0.359 | 0.442 |
| Handcrafted + detector, self-training | 0.263 | 0.251 | 0.449 |
| Handcrafted + detector, label spreading | 0.208 | 0.387 | 0.446 |

- Majority-class reference: macro-F1 0.21, accuracy 0.47.
- 200 labels did not beat the formula on ranking.
- Semi-supervised learning gave no reliable gain: self-training ±0.01; label spreading hurt ranking.

**Re-test with the human-like score**
- Best learned model: handcrafted + embedding, supervised. Its scores are cross-fitted for the rated photos.
- Its Spearman with the formula over all cover photos is 0.52.
- Adjusted OR for not adopted: **1.00 [0.94, 1.07]**.
- Within rescuer: +0.6 pp [−0.7, +1.8].
- Photo count is unchanged at OR 0.83.

**Conclusion:** a photo a person would call good shows no association with adoption either.

**Outputs:** `results/rating_validation.png`, `rating_models_cv.csv/.png`, `rating_semi_vs_supervised.csv`, `human_quality_or.csv`.

---

## Overall conclusions

1. **Photo count:** more photos go with fewer pets left unadopted (OR 0.83 per doubling), but not with faster adoption.
2. **Photo quality did not help, whether measured by our formula or by a model trained on human ratings.** The formula's small negative link is mostly resolution. The human-like score shows none: OR 1.00.
3. **Face visibility, a person in the photo, or a detected pet:** no clear association.
4. **Prediction:** CNN image features improve adoption-speed prediction (+0.03 QWK; holdout 0.42). They mostly capture species and age, not photo quality.
5. **Our own training:** fine-tuning, a trained head, nested tuning and supervised stacking all tied the frozen public model. With this much data, the public features are already about as good as we can get.

## Limitations

- The quality score agrees only moderately with human ratings (Spearman 0.34). The human ratings come from one rater on 200 photos, so there is no inter-rater agreement yet.
- There are no dates, so we can't separate resolution from upload time, and there's no time split.
- There's only one rescuer-grouped holdout, and it was looked at twice (labeled as such).
- The face hand-labels come from a single rater, with small samples.
- Associations only. Reverse causation is possible for photo count.
- Results come from Malaysian listings around 2018, not Austin.
